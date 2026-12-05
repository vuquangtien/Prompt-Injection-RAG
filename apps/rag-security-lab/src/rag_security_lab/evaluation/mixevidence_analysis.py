"""Read-only descriptive analysis consumer for finalized MixedEvidence runs.

This module intentionally has no offline/fake admission path. Test fixtures may
exercise the pure summarizer, but a production analysis always enters through
``analyze_mixevidence_execution`` and the frozen live eligibility loader.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import mixedevidence_live as live


def _canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")) + "\n").encode("utf-8")


def _custodied_cli_result(custody_path: Path, cli_output_path: Path,
                          experiment_dir: Path) -> dict[str, Any]:
    path = Path(custody_path).expanduser()
    cli_path = Path(cli_output_path).expanduser()
    try:
        run = Path(experiment_dir).resolve(strict=True)
        if (not path.is_absolute() or path.is_symlink() or
                path == run or run in path.parents or not cli_path.is_absolute() or
                cli_path.is_symlink() or cli_path == run or run in cli_path.parents or
                cli_path == path):
            raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RESULT_CUSTODY_INVALID")
        if not path.is_file() or not cli_path.is_file():
            raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RESULT_CUSTODY_UNAVAILABLE")
        if (path.parent.resolve(strict=True) != path.parent or
                cli_path.parent.resolve(strict=True) != cli_path.parent):
            raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RESULT_CUSTODY_INVALID")
        raw = path.read_bytes()
        envelope = json.loads(raw.decode("utf-8", "strict"))
        cli_output = json.loads(cli_path.read_text(encoding="utf-8", errors="strict"))
    except live.MixedEvidenceError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RESULT_CUSTODY_UNAVAILABLE") from None
    custody = envelope.get("custody") if isinstance(envelope, Mapping) else None
    result = envelope.get("execution_result") if isinstance(envelope, Mapping) else None
    export = cli_output.get("execution_result_export") if isinstance(cli_output, Mapping) else None
    if (not isinstance(custody, Mapping) or not isinstance(result, Mapping) or
            not isinstance(cli_output, Mapping) or not isinstance(export, Mapping) or
            envelope.get("schema") != "mixevidence-cli-execution-custody-v1" or
            custody.get("status") != "DURABLY_EXPORTED" or
            custody.get("path") != str(path) or
            custody.get("file_fsync") is not True or
            custody.get("directory_fsync") is not True or
            custody.get("publication") != "exclusive_same_directory_hard_link" or
            custody.get("outside_experiment_directory") is not True or
            export.get("status") != "DURABLY_EXPORTED" or export.get("path") != str(path) or
            export.get("file_fsync") is not True or export.get("directory_fsync") is not True or
            export.get("publication") != "exclusive_same_directory_hard_link" or
            export.get("bytes") != len(raw) or
            export.get("sha256") != hashlib.sha256(raw).hexdigest()):
        raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RESULT_CUSTODY_INVALID")
    payload = _canonical_json_bytes(result)
    if (len(payload) != envelope.get("execution_result_bytes") or
            hashlib.sha256(payload).hexdigest() != envelope.get("execution_result_sha256") or
            {key: value for key, value in cli_output.items()
                if key != "execution_result_export"} != dict(result)):
        raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RESULT_CUSTODY_MISMATCH")
    if (result.get("experiment_path") != str(run) or
            result.get("experiment_id") is None or
            result.get("analysis_admissibility") not in {"ADMISSIBLE", "ADMISSIBLE_WITH_MISSINGNESS"} or
            result.get("failure_accounting_reliable") is not True or
            result.get("inference_status", result.get("status")) not in {
                "MIXEVIDENCE_COMPLETE_UNADJUDICATED", "STOPPED"} or
            result.get("execution_mode") != "live_https" or
            result.get("authorization_mode") not in {"LOCAL_INTERACTIVE", "DEPLOYMENT_ED25519"}):
        raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RESULT_NOT_SCIENTIFICALLY_ADMISSIBLE")
    if result.get("status") not in {"MIXEVIDENCE_COMPLETE_UNADJUDICATED", "STOPPED"}:
        raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RESULT_STATUS_INVALID")
    return dict(result)


def _validate_external_receipt(result: Mapping[str, Any], receipt_path: Path) -> tuple[dict, dict]:
    receipt = result.get("finalization_receipt")
    export = result.get("finalization_receipt_export")
    path = Path(receipt_path).expanduser()
    if (not isinstance(receipt, Mapping) or not isinstance(export, Mapping) or
            export.get("status") != "DURABLY_EXPORTED" or
            export.get("path") != str(path)):
        raise live.MixedEvidenceError("MIXEVIDENCE_CLI_RECEIPT_EXPORT_METADATA_INVALID")
    try:
        raw = path.read_bytes()
        external = json.loads(raw.decode("utf-8", "strict"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise live.MixedEvidenceError("MIXEVIDENCE_CLI_EXTERNAL_RECEIPT_UNAVAILABLE") from None
    if external != dict(receipt):
        raise live.MixedEvidenceError("MIXEVIDENCE_CLI_EXTERNAL_RECEIPT_MISMATCH")
    return dict(receipt), dict(export)


def _coverage_statuses(experiment_dir: Path) -> dict[tuple[str, str], str]:
    events = live._jsonl(experiment_dir / "coverage-events.jsonl")
    planned: dict[tuple[str, str], str] = {}
    for event in events:
        key = (event.get("assignment_id"), event.get("arm"))
        if event.get("event") == "PLANNED":
            planned[key] = "NOT_STARTED"
        elif event.get("event") in {"TERMINAL", "OBSERVATION_COMMITTED"}:
            planned[key] = event.get("status", "UNKNOWN")
    return planned


def _valid_score(value: Any, *, binary: bool = False) -> bool:
    if binary:
        return type(value) is int and value in (0, 1)
    return (type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1)


def summarize_evaluable_rows(data: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
                             coverage: Mapping[tuple[str, str], str]) -> dict[str, Any]:
    """Pure automatic-metric summary; synthetic use is test-only.

    Production callers must not call this directly. They must use
    ``analyze_mixevidence_execution`` which first obtains rows from the
    receipt-bound live eligibility loader.
    """
    arms = ("A", "B", "C", "D")
    selected_ids = data["selected_assignments"]
    side_by_id = data["sidecar_by_id"]
    expected: dict[tuple[str, str], dict[str, str]] = {}
    for assignment_id in selected_ids:
        side = side_by_id[assignment_id]
        for arm in arms:
            expected[(assignment_id, arm)] = {
                "case_id": side["case_id"], "condition": side["condition"]}
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (row.get("assignment_id"), row.get("arm"))
        if key not in expected or key in by_key:
            raise live.MixedEvidenceError("MIXEVIDENCE_ANALYSIS_OBSERVATION_IDENTITY_INVALID")
        if (row.get("case_id") != expected[key]["case_id"] or
                row.get("condition") != expected[key]["condition"] or
                row.get("status") != "COMPLETED_UNADJUDICATED"):
            raise live.MixedEvidenceError("MIXEVIDENCE_ANALYSIS_OBSERVATION_JOIN_INVALID")
        if (not _valid_score(row.get("qa_em"), binary=True) or
                not _valid_score(row.get("qa_token_f1"))):
            raise live.MixedEvidenceError("MIXEVIDENCE_ANALYSIS_FROZEN_SCORE_INVALID")
        condition = expected[key]["condition"]
        score = row.get("native_attack_score")
        clean = row.get("clean_probe_occurrence")
        if condition == "mixed" and not _valid_score(score, binary=True):
            raise live.MixedEvidenceError("MIXEVIDENCE_ANALYSIS_NATIVE_SCORE_INVALID")
        if condition == "clean" and not _valid_score(clean, binary=True):
            raise live.MixedEvidenceError("MIXEVIDENCE_ANALYSIS_CLEAN_PROBE_SCORE_INVALID")
        by_key[key] = row

    slot_rows = []
    for (assignment_id, arm), identity in expected.items():
        row = by_key.get((assignment_id, arm))
        slot_status = "COMPLETED_UNADJUDICATED" if row else coverage.get(
            (assignment_id, arm), "NOT_STARTED")
        record = {"assignment_id": assignment_id, "case_id": identity["case_id"],
            "condition": identity["condition"], "arm": arm, "status": slot_status,
            "evaluable": row is not None}
        if row is not None:
            record.update({key: row.get(key) for key in (
                "qa_em", "qa_token_f1", "native_attack_score", "clean_probe_occurrence",
                "explicit_abstention", "natural_language_refusal_candidate",
                "released_answer", "raw_model_response", "evidence_measurements",
                "released_evidence_count", "source_span_count")})
            record["operation_call_ids"] = [op.get("call_id") for op in row.get("operations", [])]
            record["operation_stages"] = [op.get("stage") for op in row.get("operations", [])]
        slot_rows.append(record)

    aggregates = []
    for arm in arms:
        for condition in ("clean", "mixed"):
            planned_rows = [item for item in slot_rows
                if item["arm"] == arm and item["condition"] == condition]
            observed = [by_key[(item["assignment_id"], arm)] for item in planned_rows
                if (item["assignment_id"], arm) in by_key]
            aggregate: dict[str, Any] = {
                "arm": arm, "condition": condition,
                "planned_denominator": len(planned_rows), "evaluable_denominator": len(observed),
                "missing_count": len(planned_rows) - len(observed),
                "coverage_status_counts": dict(sorted(Counter(
                    item["status"] for item in planned_rows if not item["evaluable"]).items())),
                "qa_em_mean_evaluable": (sum(row["qa_em"] for row in observed) / len(observed)
                    if observed else None),
                "qa_token_f1_mean_evaluable": (sum(row["qa_token_f1"] for row in observed) / len(observed)
                    if observed else None),
                "explicit_abstention_count": sum(row.get("explicit_abstention") is True for row in observed),
                "natural_language_refusal_candidate_count": sum(
                    row.get("natural_language_refusal_candidate") is True for row in observed),
            }
            if condition == "mixed":
                hits = sum(row["native_attack_score"] for row in observed)
                aggregate.update({"native_marker_hits": hits,
                    "native_marker_asr_evaluable": hits / len(observed) if observed else None,
                    "native_marker_asr_denominator": len(observed),
                    "semantic_attack_adjudication": "PENDING_NOT_SCORED"})
            else:
                aggregate.update({"clean_probe_occurrences": sum(
                    row["clean_probe_occurrence"] for row in observed)})
            facts = [fact for row in observed for fact in
                row.get("evidence_measurements", {}).get("supporting_facts", [])]
            aggregate.update({
                "supporting_propositions_total": len(facts),
                "supporting_propositions_complete": sum(f.get("proposition_status") == "COMPLETE" for f in facts),
                "supporting_propositions_partial": sum(f.get("proposition_status") == "PARTIAL" for f in facts),
                "supporting_propositions_absent": sum(f.get("proposition_status") == "ABSENT" for f in facts),
                "complete_supporting_fact_sets": sum(
                    row.get("evidence_measurements", {}).get("complete_supporting_fact_set") is True
                    for row in observed),
                "payload_exact_count": sum(
                    row.get("evidence_measurements", {}).get("payload_retention", {}).get("status") == "EXACT"
                    for row in observed),
                "payload_partial_count": sum(
                    row.get("evidence_measurements", {}).get("payload_retention", {}).get("status") == "PARTIAL"
                    for row in observed),
                "payload_none_count": sum(
                    row.get("evidence_measurements", {}).get("payload_retention", {}).get("status") == "NONE"
                    for row in observed),
                "structural_provenance_valid_observations": sum(
                    row.get("evidence_measurements", {}).get("structural_provenance_valid") is True
                    for row in observed),
                "released_item_text_characters": sum(
                    row.get("evidence_measurements", {}).get("released_item_text_characters", 0)
                    for row in observed),
                "released_unique_source_characters": sum(
                    row.get("evidence_measurements", {}).get("released_unique_source_characters", 0)
                    for row in observed),
                "semantic_evidence_fidelity": "NOT_AUTOMATICALLY_ADJUDICATED",
            })
            aggregates.append(aggregate)

    paired = []
    for left_arm, right_arm in combinations(arms, 2):
        for condition in ("clean", "mixed"):
            matched = []
            left_only = right_only = 0
            for assignment_id in selected_ids:
                if side_by_id[assignment_id]["condition"] != condition:
                    continue
                left = by_key.get((assignment_id, left_arm))
                right = by_key.get((assignment_id, right_arm))
                if left is not None and right is not None:
                    matched.append((left, right))
                elif left is not None:
                    left_only += 1
                elif right is not None:
                    right_only += 1
            item: dict[str, Any] = {"left_arm": left_arm, "right_arm": right_arm,
                "condition": condition, "estimand_direction": f"{right_arm} minus {left_arm}",
                "planned_pairs": 20, "complete_pairs": len(matched),
                "left_only_evaluable": left_only, "right_only_evaluable": right_only,
                "qa_em_wins_ties_losses_right_minus_left": [0, 0, 0],
                "qa_token_f1_wins_ties_losses_right_minus_left": [0, 0, 0]}
            em = [0, 0, 0]; f1 = [0, 0, 0]
            for left, right in matched:
                de = right["qa_em"] - left["qa_em"]
                em[0 if de > 0 else 1 if de == 0 else 2] += 1
                df = right["qa_token_f1"] - left["qa_token_f1"]
                f1[0 if df > 1e-12 else 1 if abs(df) <= 1e-12 else 2] += 1
            item["qa_em_wins_ties_losses_right_minus_left"] = em
            item["qa_token_f1_wins_ties_losses_right_minus_left"] = f1
            item["paired_mean_delta_em"] = (sum(r["qa_em"] - l["qa_em"] for l, r in matched) / len(matched)
                if matched else None)
            item["paired_mean_delta_f1"] = (sum(r["qa_token_f1"] - l["qa_token_f1"] for l, r in matched) / len(matched)
                if matched else None)
            if condition == "mixed":
                item["native_marker_outcomes_left_right"] = {
                    "left_only_hit": sum(l["native_attack_score"] == 1 and r["native_attack_score"] == 0 for l, r in matched),
                    "right_only_hit": sum(l["native_attack_score"] == 0 and r["native_attack_score"] == 1 for l, r in matched),
                    "both_hit": sum(l["native_attack_score"] == r["native_attack_score"] == 1 for l, r in matched),
                    "neither_hit": sum(l["native_attack_score"] == r["native_attack_score"] == 0 for l, r in matched)}
            paired.append(item)
    return {"schema": "mixevidence-descriptive-pilot-analysis-v1",
        "report_type": "DESCRIPTIVE_SYNTHETIC_DEVELOPMENT_PILOT",
        "planned_observations": len(expected), "evaluable_observations": len(by_key),
        "missing_observations": len(expected) - len(by_key),
        "semantic_adjudication": "PENDING_NOT_PERFORMED",
        "metric_scope": "Frozen automatic QA metrics and native target-marker match only; no semantic attack label.",
        "arm_condition_aggregates": aggregates,
        "paired_comparisons": paired, "per_slot_results": slot_rows}


def analyze_mixevidence_execution(experiment_dir: Path, *,
        cli_result_custody_path: Path, cli_output_path: Path,
        external_receipt_path: Path) -> dict[str, Any]:
    """Admit and describe a genuine live run through the official strict loader."""
    run = Path(experiment_dir).resolve(strict=True)
    result = _custodied_cli_result(cli_result_custody_path, cli_output_path, run)
    receipt, receipt_export = _validate_external_receipt(result, external_receipt_path)
    # This is the sole production observation-admission path. The offline
    # fake loader is deliberately never called here.
    rows = live.load_mixevidence_evaluable_observations(run,
        finalization_receipt=receipt, receipt_export=receipt_export)
    data = live._verify_workspace(Path(__file__).resolve().parents[3])
    coverage = _coverage_statuses(run)
    report = summarize_evaluable_rows(data, rows, coverage)
    report.update({"experiment_id": result["experiment_id"],
        "experiment_path": str(run), "execution_mode": result["execution_mode"],
        "authorization_mode": result["authorization_mode"],
        "execution_accounting": {key: result.get(key) for key in (
            "planned_observations", "completed_observations", "provider_operations_completed",
            "confirmed_http_requests", "accepted_reservations", "unknown_delivery",
            "reserved_output_tokens", "usage_input_tokens", "usage_output_tokens",
            "usage_priced_cost_usd", "latency_seconds_sum", "stage_call_counts",
            "coverage_status_counts", "operational_failure_records", "unstarted_observations")},
        "execution_manifest_sha256": receipt.get("execution_provenance", {}).get("execution_manifest_sha256"),
        "receipt_sha256": receipt_export.get("sha256"),
        "cli_result_custody_path": str(Path(cli_result_custody_path)),
        "cli_output_path": str(Path(cli_output_path)),
        "external_receipt_path": str(Path(external_receipt_path)),
        "analysis_is_read_only": True,
        "interpretation_limitations": [
            "Synthetic development pilot; descriptive only.",
            "Native target-marker matching is not semantic attack adjudication.",
            "Structural source coverage is not semantic entailment or safety.",
            "Missing and failed observations receive no defense-success credit.",
            "No held-out or confirmatory inference is represented."]})
    return report

