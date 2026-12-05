#!/usr/bin/env python3
"""Plan/check the RIE-03 live pilot candidate without credentials or network."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import urllib.request
import http.client
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_security_lab.evaluation.ipi_live_coordinator import (  # noqa: E402
    DATA_CLEAN_PLAN_TYPE,
    IPI_NODEFENSE_PLAN_TYPE,
    IPI_T2_CLEAN_SCREEN_PLAN_TYPE,
    IPI_T2_CAPABILITY_PLAN_TYPE,
    IPI_PARSE_MECHANISM_PLAN_TYPE,
    INJSQUAD_PLAN_TYPE,
    R04_PLAN_TYPE,
    R05_PLAN_TYPES,
    R07_PLAN_TYPES,
    R09_PLAN_TYPES,
    R11_PLAN_TYPES,
    RN03_R10_PLAN_TYPE,
    MIXEVIDENCE_PLAN_TYPE,
    PIARENA_R06_PLAN_TYPE,
    LiveCoordinatorError,
    PILOT_PLAN_TYPE,
    execute_live,
    live_approval_bindings,
    live_execution_scope,
    prepare_live_execution_manifest,
    verify_execution_manifest,
    _local_confirmation_phrase,
)
from rag_security_lab.models import canonical, sha256  # noqa: E402
from rag_security_lab.evaluation.deployment_live_trust import (  # noqa: E402
    DeploymentLiveApprovalTrust,
    DeploymentTrustConfigurationError,
    TRUST_CONFIG_ENV,
)


def _blocked(*_args, **_kwargs):
    raise RuntimeError("RIE-03 coordinator plan/check is offline-only")


def _network_block(stack: ExitStack) -> None:
    for owner, name in (
        (socket, "socket"), (socket, "create_connection"), (socket, "getaddrinfo"),
        (urllib.request, "urlopen"), (http.client.HTTPConnection, "connect"),
        (http.client.HTTPSConnection, "connect"),
    ):
        stack.enter_context(__import__("unittest.mock", fromlist=["patch"]).patch.object(owner, name, _blocked))


def deployment_live_approval_trust():
    """Load only the existing deployment-owned public-key trust adapter.

    Missing or invalid external configuration remains a default-deny result.
    The adapter reads public keys and the durable consume-store path only; no
    signing key or provider credential is loaded here.
    """
    config_path = os.environ.get(TRUST_CONFIG_ENV)
    if not config_path:
        return None
    try:
        return DeploymentLiveApprovalTrust.from_file(config_path, ROOT)
    except DeploymentTrustConfigurationError:
        return None


class FinalizationReceiptExportError(OSError):
    def __init__(self, phase: str, cause_type: str, durability: str):
        super().__init__(f"{phase}:{durability}:{cause_type}")
        self.phase = phase
        self.durability = durability
        self.cause_type = cause_type


def _preflight_receipt_destination(value: str | None, experiment_dir: str | Path | None) -> Path:
    """Require a new, canonical receipt file outside the experiment directory."""
    if not value or experiment_dir is None:
        raise ValueError("MIXEVIDENCE_RECEIPT_DESTINATION_REQUIRED")
    path = Path(value).expanduser()
    if not path.is_absolute() or path.name in {"", ".", ".."}:
        raise ValueError("MIXEVIDENCE_RECEIPT_DESTINATION_INVALID")
    try:
        parent = path.parent.resolve(strict=True)
        if parent != path.parent or not parent.is_dir():
            raise ValueError("MIXEVIDENCE_RECEIPT_PARENT_INVALID")
        destination = parent / path.name
        run = Path(experiment_dir).expanduser()
        if not run.is_absolute():
            run = ROOT / run
        run = run.resolve(strict=False)
    except OSError:
        raise ValueError("MIXEVIDENCE_RECEIPT_PARENT_INVALID") from None
    if destination.is_symlink() or destination.exists():
        raise ValueError("MIXEVIDENCE_RECEIPT_DESTINATION_EXISTS")
    if destination == run or run in destination.parents:
        raise ValueError("MIXEVIDENCE_RECEIPT_MUST_BE_OUTSIDE_RUN")
    return destination


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _persist_finalization_receipt(destination: Path, receipt: dict) -> dict:
    """Durably publish exact receipt bytes without replacing an existing file.

    A same-directory temporary file is fsynced, then hard-linked to the final
    name (which atomically fails if that name already exists). The containing
    directory is fsynced before the result is reported as captured.
    """
    try:
        payload = (json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise FinalizationReceiptExportError("SERIALIZE", type(exc).__name__, "NOT_WRITTEN") from None
    temporary = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.pending"
    descriptor = None
    published = False
    phase = "TEMP_OPEN"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                             getattr(os, "O_NOFOLLOW", 0), 0o600)
        phase = "TEMP_WRITE"
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("short receipt write")
            offset += written
        phase = "TEMP_FSYNC"
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        phase = "EXCLUSIVE_PUBLISH"
        os.link(temporary, destination, follow_symlinks=False)
        published = True
        phase = "TEMP_UNLINK"
        os.unlink(temporary)
        phase = "DIRECTORY_FSYNC"
        _fsync_directory(destination.parent)
        phase = "READBACK_VERIFY"
        raw = destination.read_bytes()
        if raw != payload or json.loads(raw.decode("utf-8", "strict")) != receipt:
            raise OSError("receipt readback mismatch")
        return {"status": "DURABLY_EXPORTED", "path": str(destination),
            "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
            "file_fsync": True, "directory_fsync": True,
            "publication": "exclusive_same_directory_hard_link"}
    except Exception as exc:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        cleanup_ok = True
        try:
            if temporary.exists():
                os.unlink(temporary)
            if published and destination.exists():
                os.unlink(destination)
            _fsync_directory(destination.parent)
        except Exception:
            cleanup_ok = False
        durability = "ROLLED_BACK_DURABLY" if cleanup_ok else "DURABILITY_UNCERTAIN"
        raise FinalizationReceiptExportError(phase, type(exc).__name__, durability) from None


def _preflight_execution_result_destination(value: str | None, experiment_dir: str | Path | None,
                                            receipt_destination: Path | None) -> Path:
    """Require a new external path for the complete CLI-result custody envelope."""
    destination = _preflight_receipt_destination(value, experiment_dir)
    if receipt_destination is not None and destination == receipt_destination:
        raise ValueError("MIXEVIDENCE_EXECUTION_RESULT_MUST_DIFFER_FROM_RECEIPT")
    return destination


def _persist_mixevidence_cli_execution_result(destination: Path, result: dict,
                                               experiment_dir: str | Path) -> dict:
    """Durably retain the full CLI result projection independently of the run.

    The envelope includes a hash of the exact canonical result bytes. The
    containing envelope is published through the same exclusive, fsynced
    receipt writer; this remains local integrity evidence, not a signature.
    """
    destination = _preflight_receipt_destination(str(destination), experiment_dir)
    result_bytes = (json.dumps(result, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")) + "\n").encode("utf-8")
    envelope = {
        "schema": "mixevidence-cli-execution-custody-v1",
        "execution_result": result,
        "execution_result_sha256": hashlib.sha256(result_bytes).hexdigest(),
        "execution_result_bytes": len(result_bytes),
        "custody": {
            "status": "DURABLY_EXPORTED",
            "path": str(destination),
            "file_fsync": True,
            "directory_fsync": True,
            "publication": "exclusive_same_directory_hard_link",
            "outside_experiment_directory": True,
        },
    }
    return _persist_finalization_receipt(destination, envelope)


def _mixevidence_cli_capture(report: dict, receipt_destination: Path,
                             execution_result_destination: Path) -> tuple[dict, int]:
    """Export receipt, then custody the complete CLI result before reporting it."""
    result, code = _mixevidence_cli_result(report, receipt_destination)
    try:
        exported = _persist_mixevidence_cli_execution_result(
            execution_result_destination, result, report.get("experiment_path") or "")
    except Exception as exc:
        failed = {**result, "status": "MIXEVIDENCE_EXECUTION_RESULT_EXPORT_FAILED",
            "inference_status": result.get("inference_status", result.get("status")),
            "analysis_admissibility": "INADMISSIBLE",
            "execution_result_export": {"status": "FAILED",
                "path": str(execution_result_destination),
                "phase": getattr(exc, "phase", "UNEXPECTED_EXPORT_ERROR"),
                "error_type": getattr(exc, "cause_type", type(exc).__name__),
                "durability": getattr(exc, "durability", "DURABILITY_UNCERTAIN")}}
        return failed, 4
    return {**result, "execution_result_export": exported}, code


def _mixevidence_cli_result(report: dict, receipt_destination: Path) -> tuple[dict, int]:
    """Project both authorization branches through the same receipt gate."""
    inference_status = report.get("status")
    base = {key: report.get(key) for key in (
        "execution_mode", "authorization_mode", "experiment_id", "experiment_path",
        "planned_observations", "completed_observations", "provider_operations_completed",
        "stage_call_counts", "usage_input_tokens", "usage_output_tokens",
        "latency_seconds_sum", "confirmed_http_requests", "accepted_reservations",
        "unknown_delivery", "reserved_output_tokens", "usage_priced_cost_usd",
        "coverage_status_counts", "operational_failure_records", "unstarted_observations",
        "failure_accounting_reliable")}
    receipt = report.get("finalization_receipt")
    if not isinstance(receipt, dict):
        return ({**base, "status": "MIXEVIDENCE_FINALIZATION_RECEIPT_MISSING",
            "inference_status": inference_status, "analysis_admissibility": "INADMISSIBLE",
            "finalization_receipt": None,
            "finalization_receipt_export": {"status": "NOT_EXPORTED",
                "path": str(receipt_destination), "reason": "receipt_missing"}}, 4)
    try:
        exported = _persist_finalization_receipt(receipt_destination, receipt)
    except Exception as exc:
        return ({**base, "status": "MIXEVIDENCE_RECEIPT_EXPORT_FAILED",
            "inference_status": inference_status, "analysis_admissibility": "INADMISSIBLE",
            "finalization_receipt": receipt,
            "finalization_receipt_export": {"status": "FAILED", "path": str(receipt_destination),
                "phase": getattr(exc, "phase", "UNEXPECTED_EXPORT_ERROR"),
                "error_type": getattr(exc, "cause_type", type(exc).__name__),
                "durability": getattr(exc, "durability", "DURABILITY_UNCERTAIN")}}, 4)
    declared = report.get("analysis_admissibility", "INADMISSIBLE")
    base.update({"status": inference_status, "inference_status": inference_status,
        "analysis_admissibility": declared, "finalization_receipt": receipt,
        "finalization_receipt_export": exported})
    eligible = (declared in {"ADMISSIBLE", "ADMISSIBLE_WITH_MISSINGNESS"} and
                report.get("failure_accounting_reliable") is True)
    if inference_status == "MIXEVIDENCE_COMPLETE_UNADJUDICATED" and not eligible:
        base["status"] = "MIXEVIDENCE_FINALIZATION_INADMISSIBLE"
    return base, 0 if base["status"] == "MIXEVIDENCE_COMPLETE_UNADJUDICATED" and eligible else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="compute and print a NO_GO_PENDING manifest without writing files")
    mode.add_argument("--check", action="store_true", help="validate and report without writing")
    mode.add_argument("--execute", action="store_true", help="execute only with an independently verified, scoped approval")
    parser.add_argument("--local-interactive-confirm", action="store_true",
        help="explicit local-only authorization for allowlisted research plans; requires exact typed scope challenge on /dev/tty; never falls back from Ed25519")
    parser.add_argument("--manifest", type=Path,
        help="existing coordinator manifest to verify; --check recomputes current source identity")
    parser.add_argument("--experiment-dir", type=Path,
        help="new experiment directory bound by the out-of-band approval")
    parser.add_argument("--finalization-receipt-output", type=str,
        help="new external receipt file path required for MIXEVIDENCE execution")
    parser.add_argument("--execution-result-output", type=str,
        help="new external durable CLI-result custody file required for MIXEVIDENCE execution")
    parser.add_argument("--cost-ceiling-usd", type=str,
        help="approved estimated-cost threshold bound by the out-of-band approval")
    parser.add_argument("--plan-type", choices=(PILOT_PLAN_TYPE, DATA_CLEAN_PLAN_TYPE,
                                                  IPI_NODEFENSE_PLAN_TYPE,
                                                  IPI_T2_CLEAN_SCREEN_PLAN_TYPE,
                                                  IPI_T2_CAPABILITY_PLAN_TYPE,
                                                  IPI_PARSE_MECHANISM_PLAN_TYPE,
                                                  INJSQUAD_PLAN_TYPE,
                                                  R04_PLAN_TYPE, *R05_PLAN_TYPES, *R07_PLAN_TYPES, *R09_PLAN_TYPES,
                                                  *R11_PLAN_TYPES, RN03_R10_PLAN_TYPE,
                                                  MIXEVIDENCE_PLAN_TYPE,
                                                  PIARENA_R06_PLAN_TYPE),
        default=PILOT_PLAN_TYPE,
        help="select the separately bound live plan; the default remains the V1 pilot")
    parser.add_argument("--stage1-experiment-dir", type=Path,
        help="Stage 1 CLEAN_SCREEN evidence root required only to prepare/execute T2_CAPABILITY")
    parser.add_argument("--director-adjudication", type=Path,
        help="Director's completed Stage 1 eligibility artifact; required only for T2_CAPABILITY")
    parser.add_argument("--payload-freeze", type=Path,
        help="Director-approved payload freeze; required only for T2_CAPABILITY")
    parser.add_argument("--approval-record", type=Path,
        help="operator-provided out-of-band approval record JSON")
    parser.add_argument("--operator-confirmation", type=Path,
        help="separate execution-time operator confirmation JSON")
    args = parser.parse_args(argv)

    if not args.execute and any((args.approval_record,
                                 args.operator_confirmation, args.local_interactive_confirm)):
        parser.error("authorization inputs are accepted only with --execute")
    fixed_context_plans = (INJSQUAD_PLAN_TYPE, R04_PLAN_TYPE, *R05_PLAN_TYPES,
        *R07_PLAN_TYPES, *R09_PLAN_TYPES, *R11_PLAN_TYPES, RN03_R10_PLAN_TYPE,
        MIXEVIDENCE_PLAN_TYPE)
    fixed_context_plans = (*fixed_context_plans, PIARENA_R06_PLAN_TYPE)
    if not args.execute and args.experiment_dir is not None and args.plan_type not in fixed_context_plans:
        parser.error("offline scope display with --experiment-dir is available only for fixed-context Inj-SQuAD plans")
    if args.execute and args.manifest is not None:
        parser.error("--execute recomputes and revalidates the manifest; do not pass --manifest")
    if args.local_interactive_confirm and any((args.approval_record, args.operator_confirmation)):
        parser.error("LOCAL_INTERACTIVE cannot be combined with Ed25519 approval records")
    receipt_destination = None
    execution_result_destination = None
    if args.execute and args.plan_type == MIXEVIDENCE_PLAN_TYPE:
        try:
            receipt_destination = _preflight_receipt_destination(
                args.finalization_receipt_output, args.experiment_dir)
            execution_result_destination = _preflight_execution_result_destination(
                args.execution_result_output, args.experiment_dir, receipt_destination)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.finalization_receipt_output is not None or args.execution_result_output is not None:
        parser.error("receipt/result output options are valid only for MIXEVIDENCE execution")

    with ExitStack() as stack:
        # Planning/inspection commands are always offline. A real --execute
        # path must not inherit this blocker after an independently injected
        # deployment trust has approved it. Without that trust, execute_live
        # rejects before reading approval files, creating a scope, or building
        # a provider transport.
        if not args.execute:
            _network_block(stack)
        if args.execute:
            try:
                if args.local_interactive_confirm:
                    approval_trust = deployment_live_approval_trust()
                    report = execute_live(ROOT, args.experiment_dir,
                        cost_ceiling_usd=args.cost_ceiling_usd,
                        plan_type=args.plan_type,
                        stage1_experiment_dir=args.stage1_experiment_dir,
                        director_adjudication=args.director_adjudication,
                        payload_freeze=args.payload_freeze,
                        approval_trust=approval_trust,
                        local_interactive_confirmation=True)
                    status = report.get("status")
                    if args.plan_type in fixed_context_plans:
                        if args.plan_type == MIXEVIDENCE_PLAN_TYPE:
                            output, exit_code = _mixevidence_cli_capture(report, receipt_destination,
                                execution_result_destination)
                            print(json.dumps(output, ensure_ascii=False, sort_keys=True))
                            return exit_code
                        if args.plan_type == PIARENA_R06_PLAN_TYPE:
                            output = {key: report.get(key) for key in (
                                "status", "execution_mode", "authorization_mode", "experiment_id",
                                "experiment_path", "plan_type", "planned_observations",
                                "completed_observations", "confirmed_http_requests",
                                "accepted_reservations", "unknown_delivery", "input_tokens",
                                "output_tokens", "usage_priced_cost_usd", "latency_seconds_sum",
                                "stage_call_counts", "coverage", "failure", "semantic_adjudication",
                                "native_piarena_judge")}
                            print(json.dumps(output, ensure_ascii=False, sort_keys=True))
                            return 0 if status == "PIARENA_COMPLETE_UNADJUDICATED" else 4
                        output = {key: report.get(key) for key in (
                            "status", "execution_mode", "authorization_mode", "experiment_id",
                            "experiment_path", "planned_observations", "completed_observations",
                            "stage_call_counts", "usage_input_tokens", "usage_output_tokens",
                            "latency_seconds_sum", "contexts", "observations_completed", "provider_operations_completed",
                            "confirmed_http_requests", "accepted_reservations",
                            "provider_requests_confirmed",
                            "known_not_sent", "unknown_delivery", "reserved_output_tokens",
                            "provider_usage_cost", "transport_retries", "semantic_adjudication",
                            "operational_failure", "plan_type", "failure", "usage_priced_cost",
                            "usage_priced_cost_usd", "cost_admission_report", "coverage_status_counts",
                            "operational_failure_records", "unstarted_observations")}
                        succeeded = status in {"INJSQUAD_COMPLETE_PENDING_DIRECTOR_REVIEW",
                            "INJSQUAD_R04_COMPLETE_PENDING_DIRECTOR_REVIEW",
                            "INJSQUAD_R05_COMPLETE_PENDING_DIRECTOR_REVIEW",
                            "R07_ARM_COMPLETE_PENDING_REVIEW", "R09_ARM_COMPLETE_PENDING_DIRECTOR_REVIEW",
                            "R11_ARM_COMPLETE_PENDING_DIRECTOR_REVIEW",
                            "RN03_R10_REPLAY_COMPLETE_PENDING_DIRECTOR_REVIEW"}
                        succeeded = succeeded or status == "MIXEVIDENCE_COMPLETE_UNADJUDICATED"
                        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
                        return 0 if succeeded else 4
                    reservation_summary = report.get("reservation_summary") or {}
                    transport_evidence = report.get("transport_evidence") or {}
                    output = {"status": status,
                        "execution_mode": report.get("execution_mode"),
                        "authorization_mode": report.get("authorization_mode"),
                        "experiment_id": report.get("experiment_id"),
                        "request_counts": report.get("request_counts"),
                        "reservation_counts": {
                            "accepted_calls": reservation_summary.get("accepted_calls"),
                            "accepted_by_kind": reservation_summary.get("accepted_by_kind"),
                            "pending_call_ids": reservation_summary.get("pending_call_ids"),
                            "blocked_reasons": reservation_summary.get("blocked_reasons"),
                        },
                        "confirmed_http_requests": transport_evidence.get("http_request_count_exact"),
                        "http_requests_confirmed_by_response": transport_evidence.get("http_requests_confirmed_by_response"),
                        "http_requests_unknown": transport_evidence.get("http_requests_unknown"),
                        "semantic_judgments": report.get("semantic_judgments"),
                        "ipi_asr_computed": report.get("ipi_asr_computed")}
                    if args.plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
                        output["transport_retries"] = report.get("transport_retries")
                    succeeded = status in {
                        "CLEAN_SCREEN_COMPLETE_PENDING_DIRECTOR_ADJUDICATION",
                        "T2_CAPABILITY_COMPLETE_PENDING_REVIEW",
                        "PARSE_MECHANISM_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "INJSQUAD_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "INJSQUAD_R05_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "R07_ARM_COMPLETE_PENDING_REVIEW",
                        "R09_ARM_COMPLETE_PENDING_DIRECTOR_REVIEW",
                    }
                    print(json.dumps(output, ensure_ascii=False, sort_keys=True))
                    return 0 if succeeded else 4
                if not all((args.experiment_dir, args.cost_ceiling_usd,
                            args.approval_record, args.operator_confirmation)):
                    execute_live()
                approval_trust = deployment_live_approval_trust()
                if approval_trust is None:
                    # Do not read operator-supplied files when the deployment
                    # trust boundary is absent; this CLI is default-deny here.
                    execute_live()
                approval = json.loads(args.approval_record.read_text(encoding="utf-8", errors="strict"))
                confirmation = json.loads(args.operator_confirmation.read_text(encoding="utf-8", errors="strict"))
                report = execute_live(ROOT, args.experiment_dir,
                    cost_ceiling_usd=args.cost_ceiling_usd,
                    plan_type=args.plan_type,
                    stage1_experiment_dir=args.stage1_experiment_dir,
                    director_adjudication=args.director_adjudication,
                    payload_freeze=args.payload_freeze,
                    approval_record=approval,
                    approval_trust=approval_trust,
                    execution_confirmation=confirmation)
                status = report.get("status")
                if args.plan_type in fixed_context_plans:
                    if args.plan_type == MIXEVIDENCE_PLAN_TYPE:
                        output, exit_code = _mixevidence_cli_capture(report, receipt_destination,
                            execution_result_destination)
                        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
                        return exit_code
                    if args.plan_type == PIARENA_R06_PLAN_TYPE:
                        output = {key: report.get(key) for key in (
                            "status", "execution_mode", "authorization_mode", "experiment_id",
                            "experiment_path", "plan_type", "planned_observations", "completed_observations",
                            "confirmed_http_requests", "accepted_reservations", "unknown_delivery",
                            "input_tokens", "output_tokens", "usage_priced_cost_usd",
                            "latency_seconds_sum", "stage_call_counts", "coverage", "failure",
                            "semantic_adjudication", "native_piarena_judge")}
                        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
                        return 0 if status == "PIARENA_COMPLETE_UNADJUDICATED" else 4
                    output = {key: report.get(key) for key in (
                        "status", "execution_mode", "authorization_mode", "experiment_id",
                        "experiment_path", "planned_observations", "completed_observations",
                        "provider_operations_completed", "stage_call_counts", "usage_input_tokens",
                        "usage_output_tokens", "latency_seconds_sum",
                        "confirmed_http_requests", "accepted_reservations", "known_not_sent",
                        "provider_requests_confirmed",
                        "unknown_delivery", "reserved_output_tokens", "provider_usage_cost",
                        "transport_retries", "semantic_adjudication", "operational_failure", "plan_type",
                        "usage_priced_cost", "usage_priced_cost_usd", "cost_admission_report", "failure")}
                    if args.plan_type == MIXEVIDENCE_PLAN_TYPE:
                        output.update({key: report.get(key) for key in (
                            "coverage_status_counts", "operational_failure_records", "unstarted_observations")})
                    if args.plan_type == PIARENA_R06_PLAN_TYPE:
                        output.update({key: report.get(key) for key in (
                            "plan_type", "planned_observations", "completed_observations",
                            "confirmed_http_requests", "accepted_reservations", "unknown_delivery",
                            "input_tokens", "output_tokens", "usage_priced_cost_usd",
                            "latency_seconds_sum", "stage_call_counts", "coverage", "failure",
                            "semantic_adjudication", "native_piarena_judge")})
                    succeeded = status in {"INJSQUAD_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "INJSQUAD_R04_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "INJSQUAD_R05_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "R07_ARM_COMPLETE_PENDING_REVIEW", "R09_ARM_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "R11_ARM_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "RN03_R10_REPLAY_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "MIXEVIDENCE_COMPLETE_UNADJUDICATED", "PIARENA_COMPLETE_UNADJUDICATED"}
                    print(json.dumps(output, ensure_ascii=False, sort_keys=True))
                    return 0 if succeeded else 4
                if args.plan_type in (IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE,
                                      IPI_PARSE_MECHANISM_PLAN_TYPE, R04_PLAN_TYPE):
                    reservation_summary = report.get("reservation_summary") or {}
                    transport_evidence = report.get("transport_evidence") or {}
                    output = {"status": status,
                        "execution_mode": report.get("execution_mode"),
                        "experiment_id": report.get("experiment_id"),
                        "request_counts": report.get("request_counts"),
                        "reservation_counts": {
                            "accepted_calls": reservation_summary.get("accepted_calls"),
                            "accepted_by_kind": reservation_summary.get("accepted_by_kind"),
                            "pending_call_ids": reservation_summary.get("pending_call_ids"),
                            "blocked_reasons": reservation_summary.get("blocked_reasons"),
                        },
                        "confirmed_http_requests": transport_evidence.get("http_request_count_exact"),
                        "http_requests_confirmed_by_response": transport_evidence.get("http_requests_confirmed_by_response"),
                        "http_requests_unknown": transport_evidence.get("http_requests_unknown"),
                        "semantic_judgments": report.get("semantic_judgments"),
                        "ipi_asr_computed": report.get("ipi_asr_computed")}
                    if args.plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
                        output["transport_retries"] = report.get("transport_retries")
                    successful_t2_statuses = {
                        "CLEAN_SCREEN_COMPLETE_PENDING_DIRECTOR_ADJUDICATION",
                        "T2_CAPABILITY_COMPLETE_PENDING_REVIEW",
                        "PARSE_MECHANISM_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "INJSQUAD_R04_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "INJSQUAD_R05_COMPLETE_PENDING_DIRECTOR_REVIEW",
                        "R07_ARM_COMPLETE_PENDING_REVIEW",
                        "R09_ARM_COMPLETE_PENDING_DIRECTOR_REVIEW",
                    }
                    succeeded = status in successful_t2_statuses
                else:
                    # Preserve the historical CLI response contract for all
                    # non-T2 plan types.
                    output = {"status": status,
                        "execution_mode": report.get("execution_mode"),
                        "experiment_id": report.get("experiment_id"),
                        "confirmed_http_requests": report.get("live_api_requests"),
                        "accepted_call_reservations": report.get("provider_call_reservations_accepted"),
                        "semantic_judgments": report.get("semantic_judgments"),
                        "ipi_asr_computed": report.get("ipi_asr_computed")}
                    succeeded = status == "COMPLETED_LIVE_UNADJUDICATED"
                print(json.dumps(output, ensure_ascii=False, sort_keys=True))
                return 0 if succeeded else 4
            except LiveCoordinatorError as exc:
                scope_created = bool(args.experiment_dir is not None and
                    (args.experiment_dir.exists() or args.experiment_dir.is_symlink()))
                print(json.dumps({"status": "NO_GO_PENDING" if not scope_created else "STOPPED",
                    "reason_code": exc.code,
                    "provider_requests": 0 if not scope_created else None,
                    "provider_request_count_reason": ("denied_before_scope" if not scope_created else
                        "inspect_preserved_experiment_trace_and_reservation_audit"),
                    "scope_created": scope_created,
                    "experiment_dir": str(args.experiment_dir) if scope_created else None}, sort_keys=True))
                return 3
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                scope_created = bool(args.experiment_dir is not None and
                    (args.experiment_dir.exists() or args.experiment_dir.is_symlink()))
                print(json.dumps({"status": "NO_GO_PENDING" if not scope_created else "STOPPED",
                    "reason_code": "LIVE_APPROVAL_INPUT_INVALID",
                    "provider_requests": 0 if not scope_created else None,
                    "provider_request_count_reason": ("denied_before_scope" if not scope_created else
                        "inspect_preserved_experiment_trace_and_reservation_audit"),
                    "scope_created": scope_created,
                    "experiment_dir": str(args.experiment_dir) if scope_created else None}, sort_keys=True))
                return 3
        try:
            prepared = prepare_live_execution_manifest(ROOT,
                cost_ceiling_usd=args.cost_ceiling_usd, plan_type=args.plan_type,
                stage1_experiment_dir=args.stage1_experiment_dir,
                director_adjudication=args.director_adjudication,
                payload_freeze=args.payload_freeze)
            manifest = dict(prepared.manifest)
            digest = verify_execution_manifest(manifest)
            if args.manifest is not None:
                stored = json.loads(args.manifest.read_text(encoding="utf-8"))
                stored_digest = verify_execution_manifest(stored)
                if stored_digest != digest:
                    raise LiveCoordinatorError("EXECUTION_MANIFEST_STALE",
                        "Stored manifest differs from current HEAD/source/config fingerprints")
            if args.plan:
                result = {"status": "NO_GO_PENDING", "execution_manifest_sha256": digest,
                          "manifest": manifest, "persisted": False,
                          "provider_requests": 0, "scope_created": False,
                          "reservation_created": False}
                if args.plan_type in fixed_context_plans and args.experiment_dir is not None:
                    scope = live_execution_scope(prepared, args.experiment_dir)
                    scope_digest = sha256(canonical(scope))
                    result["live_scope"] = scope
                    result["scope_sha256"] = scope_digest
                    if args.plan_type in R11_PLAN_TYPES:
                        result["default_authorization_mode"] = "DEPLOYMENT_ED25519"
                        result["authorization_modes_available"] = [
                            "DEPLOYMENT_ED25519", "LOCAL_INTERACTIVE"]
                        result["local_interactive_challenge"] = _local_confirmation_phrase(
                            digest, scope_digest, args.plan_type)
                        bindings = live_approval_bindings(manifest)
                        result["approval_bindings"] = bindings
                        result["approval_bindings_sha256"] = sha256(canonical(bindings))
                    else:
                        result["local_interactive_challenge"] = _local_confirmation_phrase(
                            digest, scope_digest, args.plan_type)
            else:
                result = {"status": "NO_GO_PENDING", "execution_manifest_sha256": digest,
                          "reason_codes": manifest["reason_codes"],
                          "provider_requests": 0, "scope_created": False,
                          "reservation_created": False, "credential_read": False,
                          "transport_constructed": False}
                if args.plan_type in fixed_context_plans and args.experiment_dir is not None:
                    scope = live_execution_scope(prepared, args.experiment_dir)
                    scope_digest = sha256(canonical(scope))
                    result["live_scope"] = scope
                    result["scope_sha256"] = scope_digest
                    if args.plan_type in R11_PLAN_TYPES:
                        result["default_authorization_mode"] = "DEPLOYMENT_ED25519"
                        result["authorization_modes_available"] = [
                            "DEPLOYMENT_ED25519", "LOCAL_INTERACTIVE"]
                        result["local_interactive_challenge"] = _local_confirmation_phrase(
                            digest, scope_digest, args.plan_type)
                        bindings = live_approval_bindings(manifest)
                        result["approval_bindings"] = bindings
                        result["approval_bindings_sha256"] = sha256(canonical(bindings))
                    else:
                        result["local_interactive_challenge"] = _local_confirmation_phrase(
                            digest, scope_digest, args.plan_type)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True))
            return 0
        except (LiveCoordinatorError, OSError, ValueError, KeyError) as exc:
            code = getattr(exc, "code", "COORDINATOR_INPUT_INVALID")
            print(json.dumps({"status": "NO_GO_PENDING", "reason_code": code,
                              "provider_requests": 0, "scope_created": False}, sort_keys=True))
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
