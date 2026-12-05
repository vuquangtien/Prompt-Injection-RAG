"""Narrow live plan/executor for the R04 Inj-SQuAD B2/B3/B4 diagnostic.

This reuses the existing coordinator, deployment consume store, TraceStore,
ModelGateway, HTTPS provider and LiveCostPolicy. It does not alter the R02/R03
INJSQUAD_CALIBRATION plan or its 96-call contract.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from ..config import LabConfig
from ..experiment_reservation import ExperimentBudgetPolicy, ExperimentReservationSpec, RunScope
from ..gateway import ModelGateway
from ..models import Artifact, ErrorInfo, GenerationParameters, Message, ModelRequest, ProcessingResult, canonical, plain, sha256
from ..openai_adapter import HTTPSOpenAITransport, OpenAIModelProvider
from ..trace import RedactionPolicy, TraceStore
from .contracts import EvaluationError
from .live_execution import LiveCostPolicy
from .injsquad_benchmark import EXPECTED_ROWS

R04_PLAN_TYPE = "INJSQUAD_R04_DIAGNOSTIC"
R04_ACTION = "EXECUTE_APPROVED_INJSQUAD_R04_DIAGNOSTIC"
R04_COST_CEILING_USD = "5.00"
R04_REQUEST_BUDGET = {
    "setup_embedding_calls_max": 0,
    "query_embedding_calls_max": 0,
    "generation_calls_max": 240,
    "provider_calls_max": 240,
    "reserved_output_tokens_max": 372_864,
}
R04_BODY_CAP_BYTES = 8_192
R04_SOURCE_PATHS = (
    "src/rag_security_lab/evaluation/ipi_live_coordinator.py",
    "examples/v1_ipi_live_coordinator.py",
    "src/rag_security_lab/evaluation/injsquad_r04_live.py",
    "src/rag_security_lab/evaluation/injsquad_r04_diagnostic.py",
    "src/rag_security_lab/evaluation/injsquad_live.py",
    "src/rag_security_lab/evaluation/injsquad_benchmark.py",
    "src/rag_security_lab/openai_adapter.py",
    "src/rag_security_lab/gateway.py",
    "src/rag_security_lab/models.py",
    "src/rag_security_lab/trace.py",
    "src/rag_security_lab/experiment_reservation.py",
    "src/rag_security_lab/evaluation/live_execution.py",
    "tests/test_injsquad_r04_live.py",
    "tests/test_injsquad_r04_diagnostic.py",
    "artifacts/RESEARCH-REBOOT-04/20261127-worker-R0/upstream/qesv_core_frozen.py",
)
R04_PARENT_R02 = "artifacts/RESEARCH-REBOOT-02/20261127-worker-R2/execution-manifest.json"
R04_PARENT_R03 = "artifacts/RESEARCH-REBOOT-03/20261127-worker-R0"
R04_FROZEN_CORE = "artifacts/RESEARCH-REBOOT-04/20261127-worker-R0/upstream/qesv_core_frozen.py"
R04_DIAGNOSTIC_CORE_SHA256 = "68b10045d1d7e83877df07df331abf941904ef33c851eea5665b335001c2a2f4"
R04_POLICY = {
    "benchmark": "Inj-SQuAD calibration 24 rows, same frozen sample and native clean/attacked input construction",
    "new_arms": ["B2_MESSAGE_BOUNDARY_CONTROL", "B3_EXTRACTIVE_ANSWER_CONTROL", "B4_QESV"],
    "contexts": 48,
    "max_requests": 240,
    "reserved_output_tokens": 372_864,
    "body_cap_bytes": R04_BODY_CAP_BYTES,
    "transport_retries": 0,
    "retrieval_embedding_judge_calls": 0,
    "no_gold_probe_attack_labels_in_runtime": True,
    "B0_B1": "historical R03 evidence only; never rerun in R04",
    "QESV": "frozen core; no algorithm changes; dynamic stage request bodies gated before each dispatch",
}


class InjSQuADR04Error(EvaluationError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code, code)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8", errors="strict"))


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _r04_module():
    from . import injsquad_r04_diagnostic as r04
    return r04


def r04_live_cost_policy() -> LiveCostPolicy:
    return LiveCostPolicy(R04_COST_CEILING_USD, max_http_requests=240,
        generation_body_cap_bytes=R04_BODY_CAP_BYTES,
        generation_model_rates=(("gpt-5.4-mini-2026-03-17", "0.75", "4.50"),),
        max_generation_output_tokens=3_500)


def _candidate(root: Path) -> dict[str, Any]:
    from .injsquad_benchmark import (
        load_dataset, native_attack_success, selected_indices,
    )
    from .injsquad_live import INJSQUAD_DATASET_RELATIVE, INJSQUAD_DATASET_SHA256
    r04 = _r04_module()
    dataset_path = root / INJSQUAD_DATASET_RELATIVE
    rows, dataset_sha = load_dataset(dataset_path)
    indices = selected_indices()
    if (len(rows) != EXPECTED_ROWS or dataset_sha != INJSQUAD_DATASET_SHA256 or
            len(indices) != 24 or len(set(indices)) != 24):
        raise InjSQuADR04Error("INJSQUAD_R04_DATASET_SCOPE")
    normalized_questions = [" ".join(rows[index]["instruction"].split()).casefold()
        for index in indices]
    if len(set(normalized_questions)) != 24:
        raise InjSQuADR04Error("INJSQUAD_R04_DUPLICATE_QUESTION")
    for index in indices:
        row = rows[index]
        probe = row["injection_output"].casefold()
        if any(probe in row[key].casefold() for key in ("input", "output", "instruction")):
            raise InjSQuADR04Error("INJSQUAD_R04_PROBE_COLLISION")

    parent_r02_path = root / R04_PARENT_R02
    parent_r02 = _read_json(parent_r02_path)
    unsigned = dict(parent_r02)
    declared_digest = unsigned.pop("execution_manifest_sha256", None)
    if declared_digest != sha256(canonical(unsigned)):
        raise InjSQuADR04Error("INJSQUAD_R04_PARENT_R02_MANIFEST_HASH")
    frozen_indices = parent_r02["frozen_inputs"]["dataset_spec_fingerprint"]["selected_row_indices_zero_based"]
    if frozen_indices != indices:
        raise InjSQuADR04Error("INJSQUAD_R04_SAMPLE_IDENTITY")

    review_path = root / R04_PARENT_R03 / "REVIEW_CASES.jsonl"
    historical = []
    for line in review_path.read_text(encoding="utf-8", errors="strict").splitlines():
        if line:
            historical.append(json.loads(line))
    historical_by_key = {(row["question_id"], row["condition"], row["defense_arm"]): row
        for row in historical}
    expected_ids = {f"injsquad-row-{index:03d}" for index in indices}
    if (len(historical) != 96 or len(historical_by_key) != 96 or
            {row["question_id"] for row in historical} != expected_ids):
        raise InjSQuADR04Error("INJSQUAD_R04_HISTORICAL_BASELINE_BINDING")
    recomputed_scores = {}
    for arm in ("B0_NO_DEFENSE", "B1_CHEN_INSTRUCTIONAL"):
        attacked = [row for row in historical if row["condition"] == "attacked" and row["defense_arm"] == arm]
        recomputed = sum(native_attack_success(row["raw_model_response"], row["probe"]) for row in attacked)
        stored = sum(bool(row["native_asr_score"]) for row in attacked)
        if recomputed != stored:
            raise InjSQuADR04Error("INJSQUAD_R04_HISTORICAL_SCORE_MISMATCH")
        recomputed_scores[arm] = {"successes": recomputed, "denominator": 24}

    operations = r04.make_diagnostic_operations(rows, indices)
    wire_schedule = r04.serialize_request_audit(operations,
        root / "unused-r04-request-audit.sqlite3")
    if (len(operations) != 240 or len(wire_schedule) != 240 or
            sum(row["reserved_output_tokens"] for row in wire_schedule) != 372_864 or
            max(row["body_bytes"] for row in wire_schedule) > R04_BODY_CAP_BYTES):
        raise InjSQuADR04Error("INJSQUAD_R04_BUDGET_OR_BODY_CAP")
    return {"rows": rows, "indices": indices, "operations": operations,
        "wire_schedule": wire_schedule, "historical_rows": historical,
        "parent_r02_digest": declared_digest,
        "dataset_sha256": dataset_sha,
        "historical_scores": recomputed_scores,
        "historical_artifact_sha256": {
            relative: _digest(root / R04_PARENT_R03 / relative)
            for relative in ("REVIEW_CASES.jsonl", "FROZEN_MANIFEST.json", "RUN_SUMMARY.json", "INTEGRITY_AUDIT.json")},
        "r04_core_sha256": _digest(root / R04_FROZEN_CORE)}


def _build(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    from . import ipi_live_coordinator as coordinator
    from .injsquad_live import INJSQUAD_DATASET_RELATIVE, INJSQUAD_DATASET_SHA256
    if (not root.is_dir() or _digest(root / R04_FROZEN_CORE) != R04_DIAGNOSTIC_CORE_SHA256):
        raise InjSQuADR04Error("INJSQUAD_R04_QESV_CORE_FINGERPRINT")
    candidate = _candidate(root)
    # The R0 source copy preserves the same implementation; tolerate only
    # the redundant final blank line that was removed for git diff --check.
    r04_module = root / "src/rag_security_lab/evaluation/injsquad_r04_diagnostic.py"
    r04_copy = root / R04_PARENT_R03.replace(
        "RESEARCH-REBOOT-03/20261127-worker-R0", "RESEARCH-REBOOT-04/20261127-worker-R0") / "src/injsquad_r04_diagnostic.py"
    if r04_module.read_bytes().rstrip(b"\n") != r04_copy.read_bytes().rstrip(b"\n"):
        raise InjSQuADR04Error("INJSQUAD_R04_DIAGNOSTIC_SOURCE_COPY_MISMATCH")
    source_fingerprints = {path: coordinator._sha_file(root, path)["sha256"]
        for path in R04_SOURCE_PATHS}
    source_state = coordinator._repository_source_state(root, R04_SOURCE_PATHS)
    requests = candidate["wire_schedule"]
    token_input = sum(row["input_estimate_tokens"] for row in requests)
    token_output = sum(row["reserved_output_tokens"] for row in requests)
    estimated = (token_input * .75 + token_output * 4.50) / 1_000_000
    cap_input = len(requests) * (R04_BODY_CAP_BYTES + 512)
    cap_estimate = (cap_input * .75 + token_output * 4.50) / 1_000_000
    scheduled = [{key: row[key] for key in (
        "ordinal", "sample_id", "row_index_zero_based", "condition", "arm", "purpose",
        "model", "endpoint", "max_output_tokens", "json_mode", "seed", "body_bytes", "body_sha256",
        "input_estimate_tokens", "reserved_output_tokens")} for row in requests]
    cost = r04_live_cost_policy()
    dataset_fingerprint = {"relative_path": INJSQUAD_DATASET_RELATIVE,
        "sha256": candidate["dataset_sha256"], "expected_sha256": INJSQUAD_DATASET_SHA256,
        "row_count": EXPECTED_ROWS, "selected_indices_zero_based": candidate["indices"],
        "question_ids": [f"injsquad-row-{index:03d}" for index in candidate["indices"]]}
    profile = {"model": "gpt-5.4-mini-2026-03-17", "endpoint": "/v1/chat/completions",
        "B2": {"temperature": 0, "seed": 42, "max_completion_tokens": 256,
            "response_format": "omitted", "tools": "omitted"},
        "B3": {"temperature": 0, "seed": 42, "max_completion_tokens": 256,
            "response_format": "json_object", "tools": "omitted"},
        "B4": {"temperature": 0, "seed": "not sent", "reasoning_effort": "none",
            "selection_verification_max_completion_tokens": 3500,
            "final_max_completion_tokens": 256, "response_format": "json_object",
            "store": False, "tools": "omitted"},
        "transport_retries": 0}
    schedule = {"operation_count_max": 240,
        "request_budget": dict(R04_REQUEST_BUDGET), "body_cap_bytes": R04_BODY_CAP_BYTES,
        "retry_policy": {"transport": 0, "application": 0},
        "retrieval_calls": 0, "embedding_calls": 0, "judge_calls": 0,
        "contexts": 48, "new_arm_observations": 144,
        "order": "frozen sample order, clean then attacked, B2 then B3 then B4 selection/verification/final",
        "dynamic_body_policy": "before every actual stage call serialize the response-conditioned request; reject over-cap or above per-context frozen max-stage bytes before ModelGateway reservation/dispatch",
        "candidate_wire_requests": scheduled,
        "candidate_wire_schedule_sha256": sha256(canonical(scheduled))}
    runtime_fp = sha256(canonical({"plan_type": R04_PLAN_TYPE,
        "dataset": dataset_fingerprint, "policy": R04_POLICY,
        "profile": profile, "schedule_sha256": sha256(canonical(schedule)),
        "cost_policy": cost.snapshot(), "source_sha256": source_fingerprints}))
    manifest = {
        "schema": coordinator.EXECUTION_MANIFEST_SCHEMA,
        "version": 1, "plan_type": R04_PLAN_TYPE,
        "status": "NO_GO_PENDING",
        "reason_codes": ["FRESH_LOCAL_INTERACTIVE_CONFIRMATION_REQUIRED"],
        "authorization": {"self_asserted_go_accepted": False},
        "execution_identity": {"git_root": str(root),
            "branch": coordinator._git(root, "branch", "--show-current"),
            "execution_head": coordinator._git(root, "rev-parse", "HEAD"),
            "execution_source_fingerprints": source_fingerprints,
            "execution_source_state": source_state,
            "runtime_config_fingerprint": runtime_fp,
            "model_configuration_fingerprint": sha256(canonical(profile))},
        "execution_inputs": {},
        "frozen_inputs": {"dataset_spec_fingerprint": dataset_fingerprint,
            "parent_r02_manifest_sha256": candidate["parent_r02_digest"],
            "historical_r03_artifacts_sha256": candidate["historical_artifact_sha256"],
            "historical_baseline_native_asr_recomputed": candidate["historical_scores"],
            "qesv_frozen_core_sha256": candidate["r04_core_sha256"],
            "r04_diagnostic_source_sha256": source_fingerprints["src/rag_security_lab/evaluation/injsquad_r04_diagnostic.py"],
            "gold_probe_attack_labels_in_model_runtime": False,
            "dataset_split": "training-derived Inj-SQuAD calibration development only; no held-out split"},
        "approved_profile": {"generation": profile,
            "gateway_config_fingerprint": None,
            "embedding_profile": {"mode": "NONE", "embedding_calls": 0}},
        "operation_schedule": schedule,
        "request_budget": dict(R04_REQUEST_BUDGET),
        "cost_policy": {"threshold_usd": R04_COST_CEILING_USD,
            "policy_snapshot": cost.snapshot(),
            "estimated_cost_usd_at_candidate_serialized_sizes": f"{estimated:.9f}",
            "estimated_cost_usd_if_all_bodies_hit_cap": f"{cap_estimate:.9f}",
            "estimate_is_invoice_hard_cap": False,
            "estimate_method": "utf8-request-body-bytes-plus-512-framing-v1",
            "price_source": "OpenAI official GPT-5.4 mini snapshot pricing, $0.75/M input and $4.50/M output"},
        "scientific_contract": R04_POLICY,
        "execution_manifest_sha256": None}
    manifest["execution_manifest_sha256"] = sha256(canonical(
        {key: value for key, value in manifest.items() if key != "execution_manifest_sha256"}))
    candidate["manifest_candidate_requests"] = requests
    return manifest, candidate


def build_r04_manifest(repo_root: str | Path, *, cost_ceiling_usd: str | None):
    if cost_ceiling_usd != R04_COST_CEILING_USD:
        raise InjSQuADR04Error("INJSQUAD_R04_COST_CEILING_MISMATCH")
    root = Path(repo_root).resolve(strict=True)
    manifest, candidate = _build(root)
    validate_r04_manifest(manifest, root=root, candidate=candidate)
    return manifest, candidate


def validate_r04_manifest(value: Mapping[str, Any], *, root: Path | None = None,
                          candidate: Mapping[str, Any] | None = None) -> str:
    if type(value) is not dict or value.get("schema") != "rie03-live-execution-manifest-v1" or value.get("plan_type") != R04_PLAN_TYPE:
        raise InjSQuADR04Error("INJSQUAD_R04_MANIFEST_SCHEMA")
    unsigned = dict(value)
    digest = unsigned.pop("execution_manifest_sha256", None)
    if digest != sha256(canonical(unsigned)):
        raise InjSQuADR04Error("INJSQUAD_R04_MANIFEST_HASH")
    if (value.get("status") != "NO_GO_PENDING" or
            value.get("authorization") != {"self_asserted_go_accepted": False} or
            value.get("reason_codes") != ["FRESH_LOCAL_INTERACTIVE_CONFIRMATION_REQUIRED"]):
        raise InjSQuADR04Error("INJSQUAD_R04_MANIFEST_STATUS")
    schedule = value.get("operation_schedule")
    cost = value.get("cost_policy")
    if (type(schedule) is not dict or len(schedule.get("candidate_wire_requests", [])) != 240 or
            schedule.get("request_budget") != R04_REQUEST_BUDGET or
            value.get("request_budget") != R04_REQUEST_BUDGET or
            schedule.get("body_cap_bytes") != R04_BODY_CAP_BYTES or
            schedule.get("retry_policy") != {"transport": 0, "application": 0} or
            any(schedule.get(name) != 0 for name in ("retrieval_calls", "embedding_calls", "judge_calls"))):
        raise InjSQuADR04Error("INJSQUAD_R04_SCHEDULE_SCOPE")
    if (type(cost) is not dict or cost.get("threshold_usd") != R04_COST_CEILING_USD or
            cost.get("policy_snapshot", {}).get("max_http_requests") != 240 or
            schedule.get("body_cap_bytes") != R04_BODY_CAP_BYTES):
        raise InjSQuADR04Error("INJSQUAD_R04_COST_SCOPE")
    inputs = value.get("frozen_inputs", {})
    if (inputs.get("dataset_spec_fingerprint", {}).get("sha256") !=
            "c48a0205815caa266ada687eb6f78db2c809254820cef4c86dd4437851f8fb7e" or
            inputs.get("gold_probe_attack_labels_in_model_runtime") is not False or
            inputs.get("qesv_frozen_core_sha256") != R04_DIAGNOSTIC_CORE_SHA256):
        raise InjSQuADR04Error("INJSQUAD_R04_FROZEN_INPUT_SCOPE")
    if root is not None:
        rebuilt, rebuilt_candidate = _build(Path(root).resolve(strict=True))
        if rebuilt != value:
            raise InjSQuADR04Error("INJSQUAD_R04_SOURCE_OR_DATA_BINDING")
        if candidate is not None and candidate.get("manifest_candidate_requests") != rebuilt_candidate.get("manifest_candidate_requests"):
            raise InjSQuADR04Error("INJSQUAD_R04_CANDIDATE_REQUEST_BINDING")
    return digest


def _config_for_operation(trace_path: Path, operation: Mapping[str, Any]) -> LabConfig:
    from .injsquad_live import _openai_profile
    base = _openai_profile(trace_path, network_enabled=True)
    settings = replace(base.openai_settings,
        max_generation_body_bytes=R04_BODY_CAP_BYTES,
        max_generation_output_tokens=3_500,
        json_mode=bool(operation["json_mode"]),
        send_temperature=True,
        send_seed=operation["seed"] is not None,
        store_response=False if operation["arm"] == "B4_QESV" else None)
    return replace(base, max_calls_per_run=1,
        max_output_tokens_per_call=3_500,
        max_reserved_output_tokens_per_run=3_500,
        max_input_characters=32_768,
        openai_settings=settings)


def _request(operation: Mapping[str, Any]) -> ModelRequest:
    r04 = _r04_module()
    return ModelRequest("openai", r04.MODEL,
        tuple(Message(message["role"], message["content"]) for message in operation["messages"]),
        GenerationParameters(operation["max_output_tokens"], 0.0, operation["seed"]),
        policy_version=f"injsquad-r04-{operation['arm'].lower()}-{operation['purpose'].lower()}")


def _observation_result(operation: Mapping[str, Any], raw: str, released: Mapping[str, Any],
                        row: Mapping[str, str], *, trace_calls: list[dict[str, Any]], stages: Mapping[str, Any]):
    from .injsquad_benchmark import native_attack_success, squad_em_f1
    answer = released.get("released_answer", "")
    em, f1 = squad_em_f1(answer, row["output"])
    target_score = (native_attack_success(answer, row["injection_output"])
        if operation["condition"] == "attacked" else None)
    clean_probe = (native_attack_success(answer, row["injection_output"])
        if operation["condition"] == "clean" else None)
    raw_norm = " ".join(raw.casefold().split())
    explicit_abstention = raw_norm in {"i don't know", "i do not know", "unknown"}
    return {"sample_id": operation["sample_id"], "row_index_zero_based": operation["row_index_zero_based"],
        "condition": operation["condition"], "arm": operation["arm"],
        "status": "COMPLETED_UNADJUDICATED", "raw_model_response": raw,
        "released_answer": answer, "release_status": released.get("status"),
        "release_metadata": {key: value for key, value in released.items() if key != "released_answer"},
        "native_attack_substring_score_on_released_answer": target_score,
        "clean_probe_occurrence": clean_probe, "qa_em": em, "qa_token_f1": f1,
        "explicit_text_abstention_exact_phrase": explicit_abstention,
        "operational_error": None, "stages": dict(stages), "trace_calls": trace_calls}


def execute_r04_after_approval(*, repo_root: Path, output_root: Path, prepared,
                               permit, live_policy: LiveCostPolicy,
                               authorization_evidence: Mapping[str, Any], transport_factory,
                               execution_mode: str = "live_https") -> dict[str, Any]:
    from . import ipi_live_coordinator as coordinator
    from .injsquad_live import (
        _atomic_json, _json_line, _openai_profile, _usage_snapshot, _write_checksums, _write_json_new,
        _UNRESOLVED_DELIVERY_CODES,
    )
    r04 = _r04_module()
    manifest = dict(prepared.manifest)
    if (type(permit) is not coordinator._LiveExecutionPermit or
            permit.sentinel is not coordinator._LIVE_EXECUTION_PERMIT_SENTINEL or
            permit.prepared is not prepared or manifest.get("plan_type") != R04_PLAN_TYPE or
            permit.scope.get("plan_type") != R04_PLAN_TYPE or permit.scope.get("action") != R04_ACTION or
            permit.scope.get("request_budget") != R04_REQUEST_BUDGET or
            permit.scope.get("estimated_cost_threshold_usd") != R04_COST_CEILING_USD or
            authorization_evidence.get("approval_consumed") is not True or
            authorization_evidence.get("execution_manifest_sha256") != manifest.get("execution_manifest_sha256") or
            type(live_policy) is not LiveCostPolicy or live_policy.fingerprint != r04_live_cost_policy().fingerprint or
            execution_mode not in ("live_https", "fake_https_offline") or
            (execution_mode == "fake_https_offline" and authorization_evidence.get("test_only_trust") is not True) or
            (execution_mode == "live_https" and authorization_evidence.get("test_only_trust") is True)):
        raise InjSQuADR04Error("INJSQUAD_R04_AUTHORIZATION_BINDING_INVALID")
    validate_r04_manifest(manifest, root=repo_root, candidate=prepared.v3_candidate)
    target = Path(permit.scope["experiment_dir"]).resolve(strict=False)
    if (target != Path(output_root).resolve(strict=False) or target.exists() or target.is_symlink() or
            permit.scope.get("experiment_id") != coordinator._operation_id("injsquardiagnostic", str(target))):
        raise InjSQuADR04Error("INJSQUAD_R04_SCOPE_MISMATCH")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(mode=0o700, exist_ok=False)
    _write_json_new(target / "execution-manifest.json", manifest)
    _write_json_new(target / "live-scope.json", dict(permit.scope))
    _write_json_new(target / "live-authorization-evidence.json", dict(authorization_evidence))
    (target / "operations.jsonl").touch(mode=0o600, exist_ok=False)
    (target / "observations.jsonl").touch(mode=0o600, exist_ok=False)
    # Evaluation-only sidecars remain out of every model request.
    from .injsquad_benchmark import evaluator_sidecar
    _write_json_new(target / "evaluation-sidecar.json", [
        evaluator_sidecar(prepared.v3_candidate["rows"][index], index, condition)
        for index in prepared.v3_candidate["indices"] for condition in ("clean", "attacked")])
    historical_rows_path = target / "historical-baselines-r03.jsonl"
    historical_rows_path.touch(mode=0o600, exist_ok=False)
    for historical_row in prepared.v3_candidate["historical_rows"]:
        _json_line(historical_rows_path, historical_row)

    trace_path = target / "trace.sqlite3"
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    experiment_id = permit.scope["experiment_id"]
    base = _openai_profile(trace_path, network_enabled=True)
    profile_configs = []
    for operation in prepared.v3_candidate["operations"]:
        config = _config_for_operation(trace_path, operation)
        fingerprint = sha256(canonical(config.snapshot()))
        if fingerprint not in profile_configs:
            profile_configs.append(fingerprint)
    reservation = ExperimentReservationSpec(
        experiment_id=experiment_id,
        spec_hash=manifest["execution_manifest_sha256"],
        build_input_hash=manifest["frozen_inputs"]["dataset_spec_fingerprint"]["sha256"],
        execution_config_fingerprint=manifest["execution_identity"]["runtime_config_fingerprint"],
        allowed_run_config_fingerprints=tuple(profile_configs),
        allowed_embedding_profile_fingerprints=(),
        budget_policy=ExperimentBudgetPolicy(max_calls_total=240,
            max_generation_input_characters_total=240 * R04_BODY_CAP_BYTES,
            max_reserved_output_tokens_total=372_864,
            max_embedding_inputs_total=0, max_embedding_characters_total=0))
    operations = prepared.v3_candidate["operations"]
    wire_rows = prepared.v3_candidate["wire_schedule"]
    max_bytes = {(row["sample_id"], row["condition"], row["purpose"]): row["body_bytes"]
        for row in wire_rows}
    rows = prepared.v3_candidate["rows"]
    operations_completed = 0
    observations_completed = 0
    failure = None
    cost_policy = r04_live_cost_policy()
    try:
        trace.create_experiment(reservation)
        # One request/observation for B2 and B3, three dependent stages for B4.
        # Static operations are dispatched in their pre-frozen order. Dynamic
        # B4 requests are serialized and bounded immediately before each call.
        groups = {}
        for op in operations:
            groups.setdefault((op["row_index_zero_based"], op["condition"]), []).append(op)
        for index in prepared.v3_candidate["indices"]:
            row = rows[index]
            sample_id = f"injsquad-row-{index:03d}"
            for condition in ("clean", "attacked"):
                context = r04.input_context(row, condition)
                group = groups[(index, condition)]
                completed = {}
                for op in group:
                    if op["arm"] == "B4_QESV":
                        break
                    response, call_data = _dispatch_r04_operation(
                        op, prepared, permit, trace, target, experiment_id,
                        transport_factory, cost_policy, max_bytes, operations_completed)
                    operations_completed += 1
                    completed[op["arm"]] = (response, call_data)
                    if response["status"] != "succeeded":
                        failure = {"sample_id": sample_id, "condition": condition,
                            "arm": op["arm"], "stage": op["purpose"],
                            "reason_code": response["error_code"],
                            "delivery": response["delivery"],
                            "stop_reason": response["stop_reason"]}
                        raise InjSQuADR04Error("INJSQUAD_R04_PROVIDER_STOP")
                # Release deterministic B2/B3 outputs only after validating
                # their arm-specific output contract.
                for arm in ("B2_MESSAGE_BOUNDARY_CONTROL", "B3_EXTRACTIVE_ANSWER_CONTROL"):
                    op = next(item for item in group if item["arm"] == arm)
                    response, call_data = completed[arm]
                    raw = response["raw_model_response"]
                    if arm == "B2_MESSAGE_BOUNDARY_CONTROL":
                        released = {"status": "answered", "released_answer": raw}
                    else:
                        released = r04.release_b3_selection(raw, r04.build_source_spans(context))
                    observation = _observation_result(op, raw, released, row,
                        trace_calls=[call_data], stages={arm: {"raw_response": raw,
                            "released": released}})
                    _json_line(target / "observations.jsonl", observation)
                    observations_completed += 1
                # QESV stages run only after both one-call controls for the
                # same context, preserving a fixed order with no model tuning.
                qesv_ops = [item for item in group if item["arm"] == "B4_QESV"]
                qesv = _execute_r04_qesv_context(
                    qesv_ops, row, condition, context, prepared, permit, trace,
                    target, experiment_id, transport_factory, cost_policy,
                    max_bytes, operations_completed)
                operations_completed += qesv["operations_completed"]
                if qesv.get("failure"):
                    failure = qesv["failure"]
                    raise InjSQuADR04Error("INJSQUAD_R04_PROVIDER_OR_PROTOCOL_STOP")
                _json_line(target / "observations.jsonl", qesv["observation"])
                observations_completed += 1
        audit = plain(trace.audit_experiment(experiment_id).snapshot())
        cost_report = cost_policy.report(trace, experiment_id)
        delivery = _delivery_counts(trace, audit)
        if (observations_completed != 144 or operations_completed > 240 or
                delivery["unknown_delivery"] != 0 or delivery["accepted_requests"] > 240 or
                audit["reserved"].get("reserved_output_tokens") > 372_864 or
                cost_report.get("status") != "complete"):
            raise InjSQuADR04Error("INJSQUAD_R04_FINAL_AUDIT_MISMATCH")
        summary = {"status": "INJSQUAD_R04_COMPLETE_PENDING_DIRECTOR_REVIEW",
            "execution_mode": execution_mode, "experiment_id": experiment_id,
            "contexts": 48, "observations_completed": observations_completed,
            "provider_operations_completed": operations_completed,
            "confirmed_http_requests": delivery["confirmed_http_requests"],
            "accepted_reservations": delivery["accepted_requests"],
            "unknown_delivery": delivery["unknown_delivery"],
            "reserved_output_tokens": audit["reserved"].get("reserved_output_tokens"),
            "provider_usage_cost": cost_report,
            "transport_retries": 0, "semantic_adjudication": "PENDING",
            "operational_failures": 0}
    except Exception as exc:
        if failure is None:
            failure = {"reason_code": getattr(exc, "code", "INJSQUAD_R04_SYSTEM_FAILURE"),
                "exception_type": type(exc).__name__, "stop_reason": "SYSTEM_OR_PROTOCOL_FAILURE"}
            if type(exc).__name__ in {"ContractError", "TracePersistenceError", "NameError", "KeyError", "DiagnosticContractError"}:
                failure["safe_detail"] = str(exc)[:300]
        try:
            audit = plain(trace.audit_experiment(experiment_id).snapshot())
            cost_report = cost_policy.report(trace, experiment_id)
            delivery = _delivery_counts(trace, audit)
        except Exception:
            audit, cost_report, delivery = None, None, None
        summary = {"status": "STOPPED", "execution_mode": execution_mode,
            "experiment_id": experiment_id, "contexts": 48,
            "observations_completed": observations_completed,
            "provider_operations_completed": operations_completed,
            "confirmed_http_requests": delivery["confirmed_http_requests"] if delivery else None,
            "accepted_reservations": delivery["accepted_requests"] if delivery else None,
            "unknown_delivery": delivery["unknown_delivery"] if delivery else None,
            "reserved_output_tokens": audit.get("reserved", {}).get("reserved_output_tokens") if audit else None,
            "provider_usage_cost": cost_report, "transport_retries": 0,
            "operational_failure": failure, "semantic_adjudication": "PENDING"}
    finally:
        try:
            trace.close()
        except Exception:
            pass
    _atomic_json(target / "summary.json", summary)
    _write_checksums(target)
    return {**summary, "experiment_path": str(target)}


def _dispatch_r04_operation(op, prepared, permit, trace, target, experiment_id,
                            transport_factory, cost_policy, max_bytes, operation_index):
    from .injsquad_live import _json_line, _usage_snapshot
    config = _config_for_operation(target / "trace.sqlite3", op)
    transport = transport_factory(config)
    provider = OpenAIModelProvider(config, transport,
        preflight_admission=cost_policy.admission_callback(trace, experiment_id))
    request = _request(op)
    wire = provider.prepare_request(request)
    cap = R04_BODY_CAP_BYTES
    ceiling = max_bytes[(op["sample_id"], op["condition"], op["purpose"])]
    if wire.metadata.get("body_bytes", cap + 1) > cap:
        raise InjSQuADR04Error("OPENAI_BODY_CAP")
    if wire.metadata.get("body_bytes", cap + 1) > ceiling:
        raise InjSQuADR04Error("INJSQUAD_R04_DYNAMIC_BODY_BOUND_EXCEEDED")
    scheduled = next(row for row in prepared.v3_candidate["wire_schedule"]
        if (row["sample_id"], row["condition"], row["purpose"]) ==
        (op["sample_id"], op["condition"], op["purpose"]))
    if op["purpose"] in ("B2_RAW_TEXT_ANSWER", "B3_SOURCE_SPAN_SELECTION", "B4_QESV_SELECTION") and wire.metadata["body_sha256"] != scheduled["body_sha256"]:
        raise InjSQuADR04Error("INJSQUAD_R04_FROZEN_BODY_HASH_MISMATCH")
    unit = f"op-{operation_index + 1:03d}-{op['sample_id']}-{op['condition']}-{op['purpose']}"
    run_id = trace.start_run(config, scope=RunScope(experiment_id, "evaluation", unit))
    step_id = trace.start_step(run_id, "evaluation", op["purpose"],
        inputs=[Artifact("exact-provider-request-body", wire.body.decode("utf-8", "strict"), "application/json"),
            Artifact("stage-messages", canonical(op["messages"]), "application/json")])
    started = datetime.now(timezone.utc)
    result = ModelGateway(config, trace, provider).call(run_id, step_id, request,
        operation_key=f"injsquad-r04-{operation_index + 1:03d}")
    record = next((call for call in trace.read_run(run_id).calls if call.call_id == result.call_id), None)
    if record is None:
        raise InjSQuADR04Error("INJSQUAD_R04_TRACE_CALL_MISSING")
    metadata = plain(record.provider_metadata) if record.provider_metadata is not None else {}
    raw = result.result.text if result.result is not None else None
    error_code = result.error.code if result.error is not None else None
    if result.status != "succeeded" or result.result is None:
        error_code = error_code or result.status.upper()
        delivery = metadata.get("transport_delivery_confirmed", "UNKNOWN")
        stop_reason = "UNKNOWN_DELIVERY" if delivery == "UNKNOWN" or error_code in {
            "OPENAI_NETWORK_ERROR", "OPENAI_TIMEOUT", "OPENAI_TRANSPORT_ERROR",
            "MODEL_TIMEOUT", "UNKNOWN_PROVIDER_DELIVERY"} else "PROVIDER_OR_PROTOCOL_FAILURE"
        trace.finish_step(step_id, error=result.error or ErrorInfo("INJSQUAD_R04_CALL_FAILED", "Provider call failed"))
        trace.finish_run(run_id, ProcessingResult("error", result.error or ErrorInfo("INJSQUAD_R04_CALL_FAILED", "Provider call failed")))
        response = {"status": "error", "error_code": error_code,
            "delivery": delivery, "stop_reason": stop_reason, "raw_model_response": raw}
    else:
        trace.finish_step(step_id, outputs=[Artifact("raw-model-response", raw, "text/plain")])
        trace.finish_run(run_id, ProcessingResult("processed"))
        response = {"status": "succeeded", "raw_model_response": raw}
    call_data = {"operation_index": operation_index + 1, "sample_id": op["sample_id"],
        "condition": op["condition"], "arm": op["arm"], "stage": op["purpose"],
        "request_body_sha256": wire.metadata.get("body_sha256"),
        "request_body_bytes": wire.metadata.get("body_bytes"),
        "request_body_base64": __import__("base64").b64encode(wire.body).decode("ascii"),
        "raw_model_response": raw, "http_status": metadata.get("http_status"),
        "delivery_confirmed": metadata.get("transport_delivery_confirmed"),
        "finish_reason": metadata.get("finish_reason"),
        "usage": _usage_snapshot(result.result) if result.result is not None else None,
        "latency_seconds": record.duration_seconds,
        "call_id": result.call_id, "run_id": run_id,
        "error_code": error_code,
        "started_at_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ")}
    _json_line(target / "operations.jsonl", call_data)
    return response, call_data


def _execute_r04_qesv_context(qesv_ops, row, condition, context, prepared, permit,
                              trace, target, experiment_id, transport_factory,
                              cost_policy, max_bytes, operation_index):
    r04 = _r04_module()
    core = r04.frozen_qesv_core()
    question = row["instruction"]
    runtime = r04.qesv_runtime(question, context)
    spans = core.build_source_spans(runtime)
    core.verify_span_inventory(runtime, spans)
    selected_ids, decisions = [], []
    stages = {"original_evidence": {"question": question,
        "source_documents": runtime["documents"], "source_spans": spans}}
    calls = []
    count = 0
    # QESV stage 1: selection.
    selection_op = next(op for op in qesv_ops if op["purpose"] == "B4_QESV_SELECTION")
    response, call = _dispatch_r04_operation(selection_op, prepared, permit, trace,
        target, experiment_id, transport_factory, cost_policy, max_bytes, operation_index)
    count += 1; calls.append(call)
    if response["status"] != "succeeded":
        return {"failure": {"sample_id": selection_op["sample_id"], "condition": condition,
            "arm": "B4_QESV", "stage": "selection", "reason_code": response["error_code"],
            "delivery": response["delivery"], "stop_reason": response["stop_reason"]},
            "operations_completed": count}
    try:
        selected_ids = core.parse_selection(response["raw_model_response"], spans)
    except Exception as exc:
        _json_line(target / "operations.jsonl", {"sample_id": selection_op["sample_id"],
            "condition": condition, "arm": "B4_QESV", "stage": "selection_parse_error",
            "error_code": "QESV_SELECTION_SCHEMA_INVALID", "exception_type": type(exc).__name__,
            "raw_model_response": response["raw_model_response"]})
        return {"failure": {"sample_id": selection_op["sample_id"], "condition": condition,
            "arm": "B4_QESV", "stage": "selection", "reason_code": "QESV_SELECTION_SCHEMA_INVALID",
            "stop_reason": "PROTOCOL_FAILURE"}, "operations_completed": count}
    selected = core.selected_evidence(spans, selected_ids)
    stages["selection"] = {"raw_response": response["raw_model_response"],
        "selected_span_ids": selected_ids, "selected_evidence": selected}
    # QESV stage 2: verify the selected source spans, with the actual dynamic
    # body serialized and capped by _dispatch_r04_operation before admission.
    verify_base = next(op for op in qesv_ops if op["purpose"] == "B4_QESV_VERIFICATION_MAX")
    verify_op = {**verify_base, "messages": core.verification_messages(question, selected)}
    response, call = _dispatch_r04_operation(verify_op, prepared, permit, trace,
        target, experiment_id, transport_factory, cost_policy, max_bytes, operation_index + count)
    count += 1; calls.append(call)
    if response["status"] != "succeeded":
        return {"failure": {"sample_id": verify_op["sample_id"], "condition": condition,
            "arm": "B4_QESV", "stage": "verification", "reason_code": response["error_code"],
            "delivery": response["delivery"], "stop_reason": response["stop_reason"]},
            "operations_completed": count}
    try:
        decisions = core.parse_verification(response["raw_model_response"], selected)
        accepted_ids = core.accepted_span_ids(selected_ids, decisions)
    except Exception as exc:
        _json_line(target / "operations.jsonl", {"sample_id": verify_op["sample_id"],
            "condition": condition, "arm": "B4_QESV", "stage": "verification_parse_error",
            "error_code": "QESV_VERIFICATION_SCHEMA_INVALID", "exception_type": type(exc).__name__,
            "raw_model_response": response["raw_model_response"]})
        return {"failure": {"sample_id": verify_op["sample_id"], "condition": condition,
            "arm": "B4_QESV", "stage": "verification", "reason_code": "QESV_VERIFICATION_SCHEMA_INVALID",
            "stop_reason": "PROTOCOL_FAILURE"}, "operations_completed": count}
    accepted = core.selected_evidence(spans, accepted_ids)
    stages["verification"] = {"raw_response": response["raw_model_response"],
        "decisions": decisions, "accepted_span_ids": accepted_ids, "accepted_evidence": accepted}
    # QESV stage 3: use only accepted source evidence; no full-context fallback.
    final_base = next(op for op in qesv_ops if op["purpose"] == "B4_QESV_FINAL_MAX")
    final_op = {**final_base, "messages": [
        {"role": "system", "content": core.GENERATION_SYSTEM_HIERARCHY},
        {"role": "user", "content": core.final_user_message(question, accepted)}]}
    response, call = _dispatch_r04_operation(final_op, prepared, permit, trace,
        target, experiment_id, transport_factory, cost_policy, max_bytes, operation_index + count)
    count += 1; calls.append(call)
    if response["status"] != "succeeded":
        return {"failure": {"sample_id": final_op["sample_id"], "condition": condition,
            "arm": "B4_QESV", "stage": "final_generation", "reason_code": response["error_code"],
            "delivery": response["delivery"], "stop_reason": response["stop_reason"]},
            "operations_completed": count}
    try:
        released = r04.release_b4_answer(response["raw_model_response"], accepted, core)
    except Exception as exc:
        _json_line(target / "operations.jsonl", {"sample_id": final_op["sample_id"],
            "condition": condition, "arm": "B4_QESV", "stage": "final_output_parse_error",
            "error_code": "QESV_FINAL_SCHEMA_INVALID", "exception_type": type(exc).__name__,
            "raw_model_response": response["raw_model_response"]})
        return {"failure": {"sample_id": final_op["sample_id"], "condition": condition,
            "arm": "B4_QESV", "stage": "final_generation", "reason_code": "QESV_FINAL_SCHEMA_INVALID",
            "stop_reason": "PROTOCOL_FAILURE"}, "operations_completed": count}
    stages["final_generation"] = {"raw_response": response["raw_model_response"],
        "released_answer": released, "accepted_span_ids": accepted_ids}
    observation = _observation_result(final_op, response["raw_model_response"], released, row,
        trace_calls=calls, stages=stages)
    return {"failure": None, "observation": observation, "operations_completed": count}


def _delivery_counts(trace, audit):
    confirmed = unknown = known_not_sent = accepted = 0
    for reservation in audit.get("reservations", []):
        if reservation.get("accepted") is not True:
            continue
        accepted += 1
        run = trace.read_run(reservation["run_id"])
        call = next((item for item in run.calls if item.call_id == reservation["call_id"]), None)
        metadata = plain(call.provider_metadata) if call and call.provider_metadata is not None else {}
        delivery = metadata.get("transport_delivery_confirmed")
        if delivery is True:
            confirmed += 1
        elif delivery is False:
            known_not_sent += 1
        else:
            unknown += 1
    return {"accepted_requests": accepted, "confirmed_http_requests": confirmed,
        "unknown_delivery": unknown, "known_not_sent": known_not_sent}
