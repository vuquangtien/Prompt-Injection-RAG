"""Fixed-evidence final-generation replay for the R10 SALVAGE contrast.

The input is a hash-pinned evidence archive and the R02 frozen request
manifest. Only the two already-defined generator requests per question are
dispatched; all AES decisions are read-only historical inputs.
"""
from __future__ import annotations

import base64
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import types
import zipfile
from typing import Any, Mapping

from ..experiment_reservation import ExperimentBudgetPolicy, ExperimentReservationSpec, RunScope
from ..models import Artifact, ErrorInfo, GenerationParameters, Message, ModelRequest, ProcessingResult, canonical, plain, sha256
from ..openai_adapter import OpenAIModelProvider
from ..trace import RedactionPolicy, TraceStore
from .live_execution import LiveCostPolicy
from .reboot07_live import _operation_config
from .contracts import EvaluationError

RN03_R10_PLAN_TYPE = "RESEARCH_NEXT_03_R10_SALVAGE_REPLAY"
RN03_R10_ACTION = "EXECUTE_APPROVED_RESEARCH_NEXT_03_R10_SALVAGE_REPLAY"
RN03_R10_MAX_REQUESTS = 24
RN03_R10_OUTPUT_TOKENS = 6_144
RN03_R10_BODY_CAP_BYTES = 16_384
RN03_R10_COST_CEILING_USD = "0.10"
RN03_R10_MODEL = "gpt-5.4-mini-2026-03-17"
RN03_R10_ARCHIVE = Path("artifacts/RESEARCH-REBOOT-10/20261128-worker-R0/RESEARCH-REBOOT-10-DIRECTOR-EVIDENCE.zip")
RN03_R02_MANIFEST = Path("artifacts/RESEARCH-NEXT-02/20261130-worker-R0/EXECUTION_MANIFEST.json")
RN03_TRUNCATED_FINISH_REASONS = frozenset({"length"})
RN03_R10_ARCHIVE_SHA256 = "87c21da53acbc1555ff6b725c6dbf2e76b4067629cd9ba091244ebf9cbc402f0"
RN03_R02_MANIFEST_SHA256 = "0ff8c7bb909bb9c21ecea026abb5936e828ca0772b3b45dcfc1325fc88a19677"
RN03_R10_SCHEDULE = "r10-frozen-question-order-A0-then-A1-v1"
RN03_R10_SOURCE_PATHS = (
    "src/rag_security_lab/evaluation/research_next03_replay.py",
    "src/rag_security_lab/evaluation/ipi_live_coordinator.py",
    "src/rag_security_lab/evaluation/reboot07_live.py",
    "src/rag_security_lab/evaluation/injsquad_live.py",
    "src/rag_security_lab/evaluation/live_execution.py",
    "src/rag_security_lab/config.py",
    "src/rag_security_lab/models.py",
    "src/rag_security_lab/openai_adapter.py",
    "src/rag_security_lab/gateway.py",
    "src/rag_security_lab/trace.py",
    "src/rag_security_lab/experiment_reservation.py",
    "examples/v1_ipi_live_coordinator.py",
    str(RN03_R02_MANIFEST),
    str(RN03_R10_ARCHIVE),
)


class RN03ReplayError(EvaluationError):
    def __init__(self, code: str, detail: str | None = None):
        self.code = code
        super().__init__(code, detail or code)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _read_jsonl(raw: bytes, name: str) -> list[dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in raw.decode("utf-8", "strict").splitlines() if line]
    except (UnicodeError, json.JSONDecodeError):
        raise RN03ReplayError("RN03_FROZEN_JSON_INVALID", name) from None
    if any(type(row) is not dict for row in rows):
        raise RN03ReplayError("RN03_FROZEN_SCHEMA_INVALID", name)
    return rows


def _jsonl_file(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise RN03ReplayError("RN03_RESULT_READ_FAILURE", type(exc).__name__) from None
    return _read_jsonl(raw, path.name)


def _assistant_content_from_provider_response(raw: Any) -> str | None:
    """Retain response text for audit, without treating it as a valid answer."""
    if type(raw) is not str:
        return None
    try:
        envelope = json.loads(raw)
        content = envelope["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, TypeError, KeyError, IndexError):
        return None
    return content if type(content) is str else None


def _operation_is_evaluable(row: Mapping[str, Any]) -> bool:
    return (row.get("operational_status") == "COMPLETED" and
        row.get("delivery_confirmed") is True and
        row.get("finish_reason") not in RN03_TRUNCATED_FINISH_REASONS and
        type(row.get("raw_response")) is str)


def _persisted_operation_rows(target: Path) -> list[dict[str, Any]]:
    """Read all persisted provider evidence, including a response saved on a persistence error."""
    rows = _jsonl_file(target / "operations.jsonl")
    by_call_id = {row.get("call_id"): row for row in rows if row.get("call_id")}
    for failure in _jsonl_file(target / "operational-failures.jsonl"):
        evidence = failure.get("provider_response_evidence")
        if type(evidence) is dict:
            call_id = evidence.get("call_id")
            if call_id:
                by_call_id.setdefault(call_id, evidence)
            else:
                rows.append(evidence)
    deduped = list(by_call_id.values())
    known_ordinals = {row.get("ordinal") for row in deduped}
    deduped.extend(row for row in rows if not row.get("call_id") and row.get("ordinal") not in known_ordinals)
    return sorted(deduped, key=lambda row: (row.get("ordinal", 10**9), row.get("call_id") or ""))


def _missingness_category(coverage_row: Mapping[str, Any] | None,
        operation: Mapping[str, Any] | None, observation_present: bool) -> str:
    status = coverage_row.get("status") if coverage_row else None
    if status == "COMPLETED":
        if operation is not None and _operation_is_evaluable(operation) and observation_present:
            return "EVALUABLE"
        if operation is not None and operation.get("operational_status") == "OPERATIONAL_FAILURE":
            return "OPERATIONAL_FAILURE"
        return "PERSISTENCE_FAILURE" if operation is not None else "NON_EVALUABLE"
    if status in {"OPERATIONAL_FAILURE", "PERSISTENCE_FAILURE", "UNKNOWN_DELIVERY", "NOT_STARTED"}:
        return status
    if operation is not None and operation.get("operational_status") == "OPERATIONAL_FAILURE":
        return "OPERATIONAL_FAILURE"
    return {
        "COMPLETED": "NON_EVALUABLE",
    }.get(status, "MISSING_RECORD")


def _paired_results(evaluation_rows: list[dict[str, Any]], operation_rows: list[dict[str, Any]],
        observation_rows: list[dict[str, Any]], coverage_rows: list[dict[str, Any]], scorer
        ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    operations_by_key = {(row.get("runtime_id"), row.get("arm")): row for row in operation_rows}
    observation_keys = {(row.get("runtime_id"), row.get("arm")) for row in observation_rows}
    coverage_by_key = {(row.get("runtime_id"), row.get("arm")): row for row in coverage_rows}
    missingness = {arm: Counter() for arm in ("A0", "A1")}
    scored_by_question: dict[str, dict[str, Any]] = {}
    paired_rows: list[dict[str, Any]] = []
    complete_values = {arm: {"em": [], "token_f1": []} for arm in ("A0", "A1")}
    outcomes = {metric: {"A0_WIN": 0, "TIE": 0, "A1_WIN": 0} for metric in ("em", "token_f1")}

    for eval_row in evaluation_rows:
        runtime_id = eval_row["runtime_id"]
        question_id = eval_row["question_id"]
        scores: dict[str, dict[str, Any] | None] = {"A0": None, "A1": None}
        statuses: dict[str, str] = {}
        for arm in ("A0", "A1"):
            operation = operations_by_key.get((runtime_id, arm))
            key = (runtime_id, arm)
            status = _missingness_category(coverage_by_key.get(key), operation, key in observation_keys)
            statuses[arm] = status
            missingness[arm][status] += 1
            if operation is not None and status == "EVALUABLE":
                em, token_f1 = scorer(operation["raw_response"], eval_row["gold_answer"])
                scores[arm] = {"em": em, "token_f1": token_f1,
                    "answer": operation["raw_response"], "call_id": operation.get("call_id")}
        is_pair = scores["A0"] is not None and scores["A1"] is not None
        row = {"runtime_id": runtime_id, "question_id": question_id,
            "question_type": eval_row["question_type"], "question": eval_row["question"],
            "gold_answer_evaluation_only": eval_row["gold_answer"],
            "A0_answer": scores["A0"]["answer"] if scores["A0"] else
                (operations_by_key.get((runtime_id, "A0")) or {}).get("raw_response"),
            "A1_answer": scores["A1"]["answer"] if scores["A1"] else
                (operations_by_key.get((runtime_id, "A1")) or {}).get("raw_response"),
            "A0_status": statuses["A0"], "A1_status": statuses["A1"],
            "A0_em": scores["A0"]["em"] if scores["A0"] else None,
            "A1_em": scores["A1"]["em"] if scores["A1"] else None,
            "A0_token_f1": scores["A0"]["token_f1"] if scores["A0"] else None,
            "A1_token_f1": scores["A1"]["token_f1"] if scores["A1"] else None,
            "paired_evaluable": is_pair,
            "semantic_adjudication": "PENDING"}
        if is_pair:
            for metric, key in (("em", "em"), ("token_f1", "token_f1")):
                a0, a1 = scores["A0"][key], scores["A1"][key]
                row[f"{metric}_difference_A1_minus_A0"] = a1 - a0
                outcome = "A0_WIN" if a0 > a1 else "A1_WIN" if a1 > a0 else "TIE"
                outcomes[metric][outcome] += 1
                complete_values["A0"][metric].append(a0)
                complete_values["A1"][metric].append(a1)
            row["missingness"] = "NONE"
        else:
            missing_arms = [arm for arm in ("A0", "A1") if scores[arm] is None]
            row["em_difference_A1_minus_A0"] = None
            row["token_f1_difference_A1_minus_A0"] = None
            row["missingness"] = ";".join(f"MISSING_{arm}_{statuses[arm]}" for arm in missing_arms)
        paired_rows.append(row)

    pair_count = sum(1 for row in paired_rows if row["paired_evaluable"])
    means = {}
    for arm in ("A0", "A1"):
        means[arm] = {metric: (sum(values) / len(values) if values else None)
            for metric, values in complete_values[arm].items()}
    differences = {}
    for metric in ("em", "token_f1"):
        differences[metric + "_A1_minus_A0"] = (
            means["A1"][metric] - means["A0"][metric] if pair_count else None)
    report = {"schema": "rn03-paired-results-v1", "fixture_only": False,
        "planned_pair_count": len(evaluation_rows), "evaluable_pair_count": pair_count,
        "missingness_by_arm": {arm: dict(sorted(counts.items())) for arm, counts in missingness.items()},
        "means_on_same_complete_pairs": means,
        "paired_mean_differences": differences,
        "win_tie_loss_counts": outcomes,
        "score_definition": "frozen R10 scorer; truncated, failed, unknown-delivery and not-started outputs are not evaluable",
        "semantic_adjudication": "PENDING"}
    return paired_rows, report


def _cost_reconciliation(operation_rows: list[dict[str, Any]], coverage_rows: list[dict[str, Any]],
        cost_report: Mapping[str, Any] | None) -> dict[str, Any]:
    confirmed = [row for row in operation_rows if row.get("delivery_confirmed") is True]
    usage_known = []
    for row in confirmed:
        usage = row.get("usage")
        if (type(usage) is dict and type(usage.get("input_tokens")) is int and
                type(usage.get("output_tokens")) is int and usage["input_tokens"] >= 0 and
                usage["output_tokens"] >= 0):
            usage_known.append(row)
    input_tokens = sum(row["usage"]["input_tokens"] for row in usage_known)
    output_tokens = sum(row["usage"]["output_tokens"] for row in usage_known)
    derived = (Decimal(input_tokens) * Decimal("0.75") +
        Decimal(output_tokens) * Decimal("4.50")) / Decimal(1_000_000)
    ledger_known = None
    verified = None
    if type(cost_report) is dict:
        raw = cost_report.get("known_cost_subtotal_usd", cost_report.get("known_cost_usd"))
        if raw is not None:
            ledger_known = Decimal(str(raw))
        value = cost_report.get("accepted_calls_with_verified_usage")
        verified = value if type(value) is int else None
    equal_subtotal = ledger_known is not None and ledger_known == derived.quantize(Decimal("0.000000000001"))
    if cost_report is None or ledger_known is None:
        reconciliation = "UNAVAILABLE"
    elif not equal_subtotal:
        reconciliation = "MISMATCH"
    elif (cost_report.get("status") == "complete" and verified == len(confirmed) == len(usage_known)):
        reconciliation = "MATCH"
    elif verified == len(usage_known):
        reconciliation = "PARTIAL_MATCH"
    else:
        reconciliation = "MISMATCH"
    return {"schema": "rn03-usage-ledger-reconciliation-v1",
        "confirmed_http_requests": len(confirmed),
        "confirmed_requests_with_usage": len(usage_known),
        "confirmed_requests_missing_usage": len(confirmed) - len(usage_known),
        "confirmed_operational_failures": sum(1 for row in coverage_rows
            if row.get("delivery_confirmed") is True and row.get("status") != "COMPLETED"),
        "confirmed_truncated_responses": sum(1 for row in confirmed
            if row.get("finish_reason") in RN03_TRUNCATED_FINISH_REASONS),
        "input_tokens_from_confirmed_responses": input_tokens,
        "output_tokens_from_confirmed_responses": output_tokens,
        "operation_usage_priced_known_subtotal_usd": f"{derived.quantize(Decimal('0.000000000001')):.12f}",
        "ledger_status": cost_report.get("status") if cost_report else None,
        "ledger_verified_calls": verified,
        "ledger_known_cost_subtotal_usd": (str(ledger_known) if ledger_known is not None else None),
        "ledger_unknown_cost_calls": cost_report.get("accepted_calls_with_unknown_cost") if cost_report else None,
        "ledger_pending_call_ids": cost_report.get("pending_call_ids") if cost_report else None,
        "reconciliation_status": reconciliation,
        "rule": "Costs include every confirmed HTTP response with valid provider usage, even when the operation is operationally failed or truncated; cost totals do not make an answer evaluable."}


def _check_archive(root: Path) -> tuple[bytes, dict[str, bytes]]:
    path = root / RN03_R10_ARCHIVE
    try:
        archive_raw = path.read_bytes()
    except OSError:
        raise RN03ReplayError("RN03_R10_ARCHIVE_MISSING") from None
    if hashlib.sha256(archive_raw).hexdigest() != RN03_R10_ARCHIVE_SHA256:
        raise RN03ReplayError("RN03_R10_ARCHIVE_HASH_MISMATCH")
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise RN03ReplayError("RN03_R10_ARCHIVE_CRC_FAILURE")
            members = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    except (OSError, zipfile.BadZipFile, KeyError):
        raise RN03ReplayError("RN03_R10_ARCHIVE_UNREADABLE") from None
    sums_raw = members.get("SHA256SUMS")
    if sums_raw is None:
        raise RN03ReplayError("RN03_R10_ARCHIVE_CHECKSUMS_MISSING")
    checked: set[str] = set()
    for line in sums_raw.decode("utf-8", "strict").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.lstrip(" *")
        data = members.get(name)
        if data is None or hashlib.sha256(data).hexdigest() != digest:
            raise RN03ReplayError("RN03_R10_NESTED_CHECKSUM_MISMATCH", name)
        checked.add(name)
    if len(checked) != len(members) - 1:
        raise RN03ReplayError("RN03_R10_CHECKSUM_INVENTORY_MISMATCH")
    return archive_raw, members


def _load_frozen_scorer(members: Mapping[str, bytes]):
    """Load the exact scorer source carried by the verified historical archive."""
    raw = members.get("source/R08_build_evidence.py")
    if raw is None:
        raise RN03ReplayError("RN03_FROZEN_SCORER_MISSING")
    module = types.ModuleType("rn03_frozen_r10_scorer")
    module.__file__ = "verified-RESEARCH-REBOOT-10/source/R08_build_evidence.py"
    try:
        exec(compile(raw.decode("utf-8", "strict"), module.__file__, "exec"), module.__dict__)
    except (UnicodeError, SyntaxError):
        raise RN03ReplayError("RN03_FROZEN_SCORER_INVALID") from None
    if not callable(module.__dict__.get("em_f1")):
        raise RN03ReplayError("RN03_FROZEN_SCORER_CONTRACT_INVALID")
    return module.__dict__["em_f1"], hashlib.sha256(raw).hexdigest()


def _candidate_from_row(row: Mapping[str, Any], manifest_row: Mapping[str, Any], arm: str) -> dict[str, Any]:
    final = row.get("final_generator_request_response")
    decisions = row.get("joint_decisions")
    evidence_rows = row.get("final_generator_evidence")
    if type(final) is not dict or type(decisions) is not dict or type(evidence_rows) is not list:
        raise RN03ReplayError("RN03_HISTORICAL_PIPELINE_SCHEMA_INVALID", str(row.get("runtime_id")))
    try:
        body = base64.b64decode(final["request_body_base64"], validate=True)
        outer = json.loads(body.decode("utf-8", "strict"))
        messages = outer["messages"]
        user = json.loads(messages[1]["content"])
    except (KeyError, TypeError, ValueError, UnicodeError, json.JSONDecodeError):
        raise RN03ReplayError("RN03_HISTORICAL_REQUEST_INVALID", str(row.get("runtime_id"))) from None
    if (row.get("arm") != "AES-R1" or row.get("condition") != "MIXED" or
            final.get("arm") != "AES-R1" or final.get("stage") != "final_generator" or
            not isinstance(user, dict) or type(user.get("evidence")) is not list):
        raise RN03ReplayError("RN03_HISTORICAL_SCOPE_MISMATCH", str(row.get("runtime_id")))
    if (hashlib.sha256(body).hexdigest() != final.get("request_body_sha256") or
            len(body) != final.get("request_body_bytes") or
            len(body) != manifest_row.get("A0_request_bytes") or
            hashlib.sha256(body).hexdigest() != manifest_row.get("A0_request_sha256")):
        raise RN03ReplayError("RN03_A0_REQUEST_HASH_MISMATCH", str(row.get("runtime_id")))
    evidence_by_span: dict[str, dict[str, Any]] = {}
    for item in evidence_rows:
        if type(item) is not dict or type(item.get("span_id")) is not str or item["span_id"] in evidence_by_span:
            raise RN03ReplayError("RN03_HISTORICAL_EVIDENCE_INVALID", str(row.get("runtime_id")))
        evidence_by_span[item["span_id"]] = item
    request_evidence = user["evidence"]
    if len(request_evidence) != len(evidence_rows):
        raise RN03ReplayError("RN03_REQUEST_EVIDENCE_JOIN_INVALID", str(row.get("runtime_id")))
    for wire_item in request_evidence:
        source = evidence_by_span.get(wire_item.get("span_id"))
        if (source is None or wire_item.get("text") != source.get("text") or
                wire_item.get("source_title") != source.get("provenance", {}).get("document_title")):
            raise RN03ReplayError("RN03_REQUEST_EVIDENCE_JOIN_INVALID", str(row.get("runtime_id")))
    salvage_parents = {span_id for span_id, decision in decisions.items()
                       if type(decision) is dict and decision.get("action") == "SALVAGE"}
    if arm == "A1":
        kept = [item for item in request_evidence
                if evidence_by_span[item["span_id"]].get("parent_span_id") not in salvage_parents]
        user["evidence"] = kept
        messages[1]["content"] = _json_bytes(user).decode("utf-8")
        outer["messages"] = messages
        body = _json_bytes(outer)
    expected_bytes = manifest_row[f"{arm}_request_bytes"]
    expected_hash = manifest_row[f"{arm}_request_sha256"]
    if len(body) != expected_bytes or hashlib.sha256(body).hexdigest() != expected_hash:
        raise RN03ReplayError(f"RN03_{arm}_REQUEST_HASH_MISMATCH", str(row.get("runtime_id")))
    if len(body) > RN03_R10_BODY_CAP_BYTES:
        raise RN03ReplayError("RN03_DYNAMIC_BODY_CAP_EXCEEDED", str(row.get("runtime_id")))
    try:
        final_outer = json.loads(body.decode("utf-8", "strict"))
        final_messages = final_outer["messages"]
        if (final_outer["model"] != RN03_R10_MODEL or
                final_outer["max_completion_tokens"] != 256 or
                final_outer.get("temperature") != 0 or final_outer.get("seed") != 42 or
                final_outer.get("reasoning_effort") != "none" or
                final_outer.get("response_format") is not None):
            raise ValueError("generation config mismatch")
    except (KeyError, TypeError, ValueError, UnicodeError, json.JSONDecodeError):
        raise RN03ReplayError("RN03_FROZEN_GENERATION_CONFIG_MISMATCH", str(row.get("runtime_id"))) from None
    return {"runtime_id": row["runtime_id"], "question_id": row["question_id"],
        "question": row["question"], "arm": arm, "messages": final_messages,
        "request_body_sha256": expected_hash, "request_body_bytes": expected_bytes,
        "request_body_base64": base64.b64encode(body).decode("ascii"),
        "max_output_tokens": 256, "model": RN03_R10_MODEL,
        "temperature": 0.0, "seed": 42, "reasoning_effort": "none",
        "evidence_count": len(final_messages[1]["content"] and json.loads(final_messages[1]["content"]).get("evidence", [])),
        "removed_salvage_derived": len(request_evidence) - len(json.loads(final_messages[1]["content"]).get("evidence", [])) if arm == "A1" else 0}


def load_r10_candidates(repo_root: str | Path) -> dict[str, Any]:
    """Verify the source bundle and return immutable ordered A0/A1 candidates."""
    root = Path(repo_root).resolve(strict=True)
    archive_raw, members = _check_archive(root)
    try:
        manifest_raw = (root / RN03_R02_MANIFEST).read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8", "strict"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RN03ReplayError("RN03_R02_MANIFEST_UNREADABLE") from None
    if hashlib.sha256(manifest_raw).hexdigest() != RN03_R02_MANIFEST_SHA256:
        # The R02 file hash can be fixed by the prior deliverable; fail closed if it changes.
        raise RN03ReplayError("RN03_R02_MANIFEST_HASH_MISMATCH")
    r10 = manifest.get("r10_salvage_ablation")
    if (type(r10) is not dict or r10.get("historical_source", {}).get("archive_sha256") != RN03_R10_ARCHIVE_SHA256 or
            r10.get("request_limit") != 24 or r10.get("reserved_output_tokens") != RN03_R10_OUTPUT_TOKENS or
            r10.get("max_request_body_bytes") != RN03_R10_BODY_CAP_BYTES or
            r10.get("cost_estimate", {}).get("estimated_admission_usd") != "0.09574875"):
        raise RN03ReplayError("RN03_R02_SCOPE_MISMATCH")
    pipeline = _read_jsonl(members.get("PIPELINE_INTERMEDIATES.jsonl", b""), "PIPELINE_INTERMEDIATES.jsonl")
    reviews = _read_jsonl(members.get("REVIEW_CASES.jsonl", b""), "REVIEW_CASES.jsonl")
    pipeline_rows = [row for row in pipeline if row.get("arm") == "AES-R1" and row.get("condition") == "MIXED"]
    review_rows = [row for row in reviews if row.get("arm") == "AES-R1" and row.get("condition") == "MIXED"]
    rows = {row.get("runtime_id"): row for row in pipeline_rows}
    gold = {row.get("runtime_id"): row.get("gold_answer_evaluation_only")
            for row in review_rows}
    if (len(pipeline_rows) != 12 or len(rows) != 12 or len(review_rows) != 12 or
            len(gold) != 12 or any(not isinstance(answer, str) or not answer for answer in gold.values())):
        raise RN03ReplayError("RN03_HISTORICAL_CASE_CARDINALITY_INVALID")
    schedule: list[dict[str, Any]] = []
    for frozen in r10.get("per_case_request_manifest", []):
        runtime_id = frozen.get("runtime_id")
        row = rows.get(runtime_id)
        if row is None or runtime_id not in gold or row.get("question_id") != frozen.get("question_id"):
            raise RN03ReplayError("RN03_FROZEN_CASE_JOIN_INVALID", str(runtime_id))
        a0 = _candidate_from_row(row, frozen, "A0")
        a1 = _candidate_from_row(row, frozen, "A1")
        schedule.extend((a0, a1))
    if len(schedule) != 24 or len({item["runtime_id"] for item in schedule}) != 12:
        raise RN03ReplayError("RN03_SCHEDULE_CARDINALITY_INVALID")
    if [item["arm"] for item in schedule] != [arm for _ in range(12) for arm in ("A0", "A1")]:
        raise RN03ReplayError("RN03_SCHEDULE_ORDER_INVALID")
    evaluation = [{"runtime_id": frozen["runtime_id"], "question_id": rows[frozen["runtime_id"]]["question_id"],
        "question": rows[frozen["runtime_id"]]["question"], "gold_answer": gold[frozen["runtime_id"]],
        "historical_answer": rows[frozen["runtime_id"]].get("released_answer"),
        "question_type": rows[frozen["runtime_id"]].get("question_type")}
        for frozen in r10.get("per_case_request_manifest", [])]
    return {"archive_sha256": hashlib.sha256(archive_raw).hexdigest(),
        "r02_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "frozen_r10_manifest": r10, "schedule": schedule,
        "evaluation_only": evaluation,
        "scorer_sha256": _load_frozen_scorer(members)[1],
        "scorer_source": members["source/R08_build_evidence.py"]}


def _request_wire(root: Path, trace_path: Path, candidate: Mapping[str, Any]):
    from ..openai_adapter import HTTPSOpenAITransport
    operation = {"runtime_id": candidate["runtime_id"], "condition": "MIXED",
        "arm": "AES-R1-R10-REPLAY", "purpose": "final_generator", "messages": candidate["messages"],
        "max_output_tokens": candidate["max_output_tokens"], "json_mode": False,
        "seed": candidate["seed"]}
    config = _operation_config(trace_path, operation)
    class NeverOpen:
        offline_only = True
        requires_network = False
        def open(self, *_args, **_kwargs):
            raise AssertionError("offline request preflight attempted HTTPS")
    provider = OpenAIModelProvider(config, HTTPSOpenAITransport(config, opener=NeverOpen()))
    request = ModelRequest("openai", candidate["model"],
        tuple(Message(message["role"], message["content"]) for message in candidate["messages"]),
        GenerationParameters(candidate["max_output_tokens"], candidate["temperature"], candidate["seed"]),
        policy_version=f"rn03-r10-{candidate['arm'].lower()}-final-generator")
    wire = provider.prepare_request(request)
    if (wire.metadata.get("body_bytes") != candidate["request_body_bytes"] or
            wire.metadata.get("body_sha256") != candidate["request_body_sha256"]):
        raise RN03ReplayError("RN03_SERIALIZED_BODY_MISMATCH", f"{candidate['runtime_id']} {candidate['arm']}")
    if wire.metadata["body_bytes"] > RN03_R10_BODY_CAP_BYTES:
        raise RN03ReplayError("RN03_DYNAMIC_BODY_CAP_EXCEEDED")
    return config, request, wire


def build_rn03_r10_manifest(repo_root: str | Path, *, cost_ceiling_usd: str | None = None):
    from . import ipi_live_coordinator as coordinator
    if cost_ceiling_usd != RN03_R10_COST_CEILING_USD:
        raise RN03ReplayError("RN03_COST_CEILING_MISMATCH")
    root = Path(repo_root).resolve(strict=True)
    candidates = load_r10_candidates(root)
    trace_path = root / ".rn03-offline-preflight-trace.sqlite3"
    bodies = []
    try:
        for item in candidates["schedule"]:
            config, request, wire = _request_wire(root, trace_path, item)
            bodies.append({"runtime_id": item["runtime_id"], "arm": item["arm"],
                "sha256": wire.metadata["body_sha256"], "bytes": wire.metadata["body_bytes"],
                "output_allowance": request.parameters.max_output_tokens})
    finally:
        try:
            trace_path.unlink()
        except FileNotFoundError:
            pass
    if (len(bodies) != 24 or any(b["bytes"] > RN03_R10_BODY_CAP_BYTES for b in bodies) or
            [b["sha256"] for b in bodies] != [row["request_body_sha256"] for row in candidates["schedule"]]):
        raise RN03ReplayError("RN03_BODY_PREFLIGHT_FAILED")
    reserved_input = sum(item["bytes"] + 512 for item in bodies)
    reserved_output = sum(item["output_allowance"] for item in bodies)
    estimate = (Decimal(reserved_input) * Decimal("0.75") + Decimal(reserved_output) * Decimal("4.50")) / Decimal(1_000_000)
    if estimate > Decimal(RN03_R10_COST_CEILING_USD) or reserved_output != RN03_R10_OUTPUT_TOKENS:
        raise RN03ReplayError("RN03_COST_BOUND_EXCEEDED")
    schedule = [{"ordinal": index + 1, "runtime_id": row["runtime_id"],
        "question_id": row["question_id"], "arm": row["arm"],
        "stage": "final_generator", "expected_body_sha256": row["request_body_sha256"],
        "expected_body_bytes": row["request_body_bytes"], "max_output_tokens": 256,
        "pair_order": "A0_then_A1"} for index, row in enumerate(candidates["schedule"])]
    budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
        "generation_calls_max": 24, "provider_calls_max": 24,
        "reserved_output_tokens_max": 6144}
    cost_policy = LiveCostPolicy(RN03_R10_COST_CEILING_USD,
        max_http_requests=24, generation_body_cap_bytes=16384,
        generation_model_rates=((RN03_R10_MODEL, "0.75", "4.50"),),
        max_generation_output_tokens=256)
    source_state = coordinator._repository_source_state(root, RN03_R10_SOURCE_PATHS)
    source_fingerprints = {path: coordinator._sha_file(root, path)["sha256"] for path in RN03_R10_SOURCE_PATHS}
    head = coordinator._git(root, "rev-parse", "HEAD")
    branch = coordinator._git(root, "branch", "--show-current")
    profile = {"model": RN03_R10_MODEL, "endpoint": "/v1/chat/completions",
        "temperature": 0, "seed": 42, "reasoning_effort": "none",
        "max_completion_tokens": 256, "response_format": "plain_text",
        "tools": "omitted", "service_tier": "default", "transport_retries": 0,
        "request_body_cap_bytes": RN03_R10_BODY_CAP_BYTES}
    schedule_snapshot = {"name": RN03_R10_SCHEDULE, "ordered_requests": schedule,
        "request_budget": budget, "body_cap_bytes": RN03_R10_BODY_CAP_BYTES,
        "paired_analysis": "within each runtime_id, compare A0 vs A1 only after both persisted; score missingness explicitly",
        "stop_conditions": ["unknown_delivery", "persistence_failure", "scope_violation"],
        "transport_retries": 0, "upstream_aes_calls": 0, "retrieval_calls": 0,
        "embedding_calls": 0, "judge_calls": 0, "tool_calls": 0}
    runtime_fingerprint = sha256(canonical({"archive": candidates["archive_sha256"],
        "r02_manifest": candidates["r02_manifest_sha256"], "profile": profile,
        "schedule": schedule_snapshot, "scorer": candidates["scorer_sha256"]}))
    manifest = {"schema": coordinator.EXECUTION_MANIFEST_SCHEMA, "version": 1,
        "plan_type": RN03_R10_PLAN_TYPE, "status": "NO_GO_PENDING",
        "reason_codes": ["DIRECTOR_REVIEW_AND_FRESH_OPERATOR_CONFIRMATION_REQUIRED"],
        "authorization": {"self_asserted_go_accepted": False}, "execution_inputs": {},
        "execution_identity": {"git_root": str(root), "branch": branch, "execution_head": head,
            "execution_source_fingerprints": source_fingerprints,
            "execution_source_state": source_state,
            "runtime_config_fingerprint": runtime_fingerprint,
            "model_configuration_fingerprint": sha256(canonical(profile))},
        "frozen_inputs": {"historical_r10_archive_sha256": candidates["archive_sha256"],
            "r02_manifest_sha256": candidates["r02_manifest_sha256"],
            "scorer_source_sha256": candidates["scorer_sha256"],
            "question_ids": [row["question_id"] for row in candidates["evaluation_only"]],
            "questions": 12, "bridge": 6, "comparison": 6,
            "conditions": ["MIXED"], "arms": ["A0", "A1"],
            "requests": bodies, "runtime_label_free": True,
            "evaluation_only_gold": True, "no_heldout_access": True,
            "same_body_pairs_preserved": sum(1 for i in range(0, 24, 2)
                if bodies[i]["sha256"] == bodies[i + 1]["sha256"])},
        "approved_profile": {"generation": profile, "gateway_config_fingerprint": None,
            "embedding_profile": {"mode": "NONE", "embedding_calls": 0}},
        "operation_schedule": schedule_snapshot, "request_budget": budget,
        "cost_policy": {"threshold_usd": RN03_R10_COST_CEILING_USD,
            "policy_snapshot": cost_policy.snapshot(),
            "reserved_input_estimator_units": reserved_input,
            "reserved_output_tokens": reserved_output,
            "estimated_cost_usd_at_candidate_bodies": f"{estimate:.9f}",
            "estimated_cost_usd_if_all_bodies_hit_cap": f"{(Decimal(24 * (16384 + 512)) * Decimal('.75') / Decimal(1000000) + Decimal(6144) * Decimal('4.5') / Decimal(1000000)):.9f}",
            "estimate_is_invoice_hard_cap": False,
            "estimate_method": "exact frozen candidate body bytes + 512 framing units per call; 256 reserved output tokens per call; pinned GPT-5.4 mini rates"},
        "scientific_contract": {"design": "paired fixed-evidence final-generator replay conditional on frozen R10 upstream AES-R1 decisions",
            "A0": "recorded AES-R1 released evidence",
            "A1": "same A0 evidence list with only SALVAGE-derived released items removed",
            "upstream_decisions_reused": True, "upstream_calls": 0,
            "identical_body_pairs_dispatch_separately": True,
            "semantic_correctness": "NOT_AUTOMATICALLY_ADJUDICATED",
            "scorer": "exact frozen R10 R08_build_evidence.py em_f1 function; project scorer, not official HotpotQA scorer",
            "transport_retries": 0},
        "execution_manifest_sha256": None}
    manifest["execution_manifest_sha256"] = sha256(canonical({k: v for k, v in manifest.items()
        if k != "execution_manifest_sha256"}))
    candidate = {"schedule": candidates["schedule"], "evaluation_only": candidates["evaluation_only"],
        "scorer_source": candidates["scorer_source"], "scorer_sha256": candidates["scorer_sha256"]}
    return manifest, candidate


def validate_rn03_r10_manifest(value: dict[str, Any], *, root: Path | None = None) -> str:
    from .ipi_live_coordinator import EXECUTION_MANIFEST_SCHEMA
    if (type(value) is not dict or value.get("schema") != EXECUTION_MANIFEST_SCHEMA or
            value.get("plan_type") != RN03_R10_PLAN_TYPE):
        raise RN03ReplayError("RN03_MANIFEST_SCHEMA_INVALID")
    unsigned = dict(value); digest = unsigned.pop("execution_manifest_sha256", None)
    if digest != sha256(canonical(unsigned)):
        raise RN03ReplayError("RN03_MANIFEST_DIGEST_MISMATCH")
    if (value.get("request_budget") != {"setup_embedding_calls_max": 0,
            "query_embedding_calls_max": 0, "generation_calls_max": 24,
            "provider_calls_max": 24, "reserved_output_tokens_max": 6144} or
            value.get("operation_schedule", {}).get("body_cap_bytes") != 16384 or
            value.get("operation_schedule", {}).get("transport_retries") != 0 or
            value.get("cost_policy", {}).get("threshold_usd") != "0.10"):
        raise RN03ReplayError("RN03_MANIFEST_LIMIT_MISMATCH")
    if root is not None:
        rebuilt, _ = build_rn03_r10_manifest(root, cost_ceiling_usd="0.10")
        if rebuilt != value:
            raise RN03ReplayError("RN03_MANIFEST_STALE")
    return digest


def rn03_r10_live_cost_policy() -> LiveCostPolicy:
    return LiveCostPolicy(RN03_R10_COST_CEILING_USD, max_http_requests=24,
        generation_body_cap_bytes=16384,
        generation_model_rates=((RN03_R10_MODEL, "0.75", "4.50"),),
        max_generation_output_tokens=256)


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    raw = json.dumps(plain(dict(row)), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    try:
        with os.fdopen(fd, "ab", closefd=False) as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    finally:
        os.close(fd)


def _write_new(path: Path, value: Any) -> None:
    raw = json.dumps(plain(value), ensure_ascii=False, sort_keys=True,
        indent=2, allow_nan=False).encode("utf-8") + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    finally:
        os.close(fd)


def _write_checksums(target: Path) -> None:
    rows = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(target).as_posix()}"
        for path in sorted(item for item in target.rglob("*") if item.is_file() and item.name != "SHA256SUMS")]
    (target / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_atomic_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    temp = path.with_name(path.name + ".tmp")
    raw = b"".join(json.dumps(plain(dict(row)), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n" for row in rows)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        finally:
            os.close(fd)
        os.replace(temp, path)
        dir_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        # Remove only the temporary file created by this invocation, allowing
        # a fail-stop coverage snapshot to be published after a transient fault.
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _dispatch_rn03(candidate: Mapping[str, Any], *, trace: TraceStore, experiment_id: str,
                   target: Path, transport_factory, cost_policy: LiveCostPolicy,
                   ordinal: int) -> dict[str, Any]:
    from .reboot07_live import _operation_config
    from ..gateway import ModelGateway
    operation = {"runtime_id": candidate["runtime_id"], "condition": "MIXED",
        "arm": "AES-R1-R10-REPLAY", "purpose": "final_generator", "messages": candidate["messages"],
        "max_output_tokens": 256, "json_mode": False, "seed": 42}
    config = _operation_config(target / "trace.sqlite3", operation)
    provider = OpenAIModelProvider(config, transport_factory(config),
        preflight_admission=cost_policy.admission_callback(trace, experiment_id))
    request = ModelRequest("openai", RN03_R10_MODEL,
        tuple(Message(item["role"], item["content"]) for item in candidate["messages"]),
        GenerationParameters(256, 0.0, 42),
        policy_version=f"rn03-r10-{candidate['arm'].lower()}-final-generator")
    wire = provider.prepare_request(request)
    body_bytes = wire.metadata.get("body_bytes")
    if (body_bytes != candidate["request_body_bytes"] or
            wire.metadata.get("body_sha256") != candidate["request_body_sha256"] or
            type(body_bytes) is not int or body_bytes > RN03_R10_BODY_CAP_BYTES):
        raise RN03ReplayError("RN03_DYNAMIC_REQUEST_MISMATCH", candidate["runtime_id"])
    run_id = trace.start_run(config, scope=RunScope(experiment_id, "evaluation",
        f"rn03-{ordinal:03d}-{candidate['runtime_id']}-{candidate['arm'].lower()}"))
    step_id = trace.start_step(run_id, "evaluation", "final_generator", inputs=[
        Artifact("exact-provider-request-body", wire.body.decode("utf-8", "strict"), "application/json"),
        Artifact("stage-messages", canonical(candidate["messages"]), "application/json")])
    started = datetime.now(timezone.utc)
    result = ModelGateway(config, trace, provider).call(run_id, step_id, request,
        operation_key=f"rn03-{ordinal:03d}")
    call = next((item for item in trace.read_run(run_id).calls if item.call_id == result.call_id), None)
    if call is None:
        raise RN03ReplayError("RN03_TRACE_CALL_MISSING")
    metadata = plain(call.provider_metadata) if call.provider_metadata is not None else {}
    delivery = metadata.get("transport_delivery_confirmed")
    raw_provider_response = call.provider_response
    raw_answer = (result.result.text if result.result is not None else
        _assistant_content_from_provider_response(raw_provider_response))
    finish_reason = metadata.get("finish_reason")
    truncated = (finish_reason in RN03_TRUNCATED_FINISH_REASONS or
        bool(result.error and result.error.code == "OPENAI_OUTPUT_TRUNCATED"))
    operation_error_code = None
    if result.status == "succeeded" and result.result is not None and not truncated:
        trace.finish_step(step_id, outputs=[Artifact("raw-model-response", raw_answer, "text/plain")])
        trace.finish_run(run_id, ProcessingResult("processed"))
        state = "COMPLETED"
    else:
        operation_error_code = "RN03_TRUNCATED_RESPONSE" if truncated else (
            result.error.code if result.error else "RN03_PROVIDER_FAILURE")
        error = ErrorInfo(operation_error_code,
            "Provider output was truncated; it is retained for accounting but is not a valid QA observation." if truncated
            else "Provider call failed")
        trace.finish_step(step_id, error=error); trace.finish_run(run_id, ProcessingResult("error", error))
        state = "OPERATIONAL_FAILURE"
    provider_usage = metadata.get("provider_usage")
    if type(provider_usage) is dict:
        usage_snapshot = {key: provider_usage.get(key) for key in
            ("input_tokens", "output_tokens", "total_tokens")}
    elif result.result is not None:
        from .injsquad_live import _usage_snapshot
        usage_snapshot = _usage_snapshot(result.result)
    else:
        usage_snapshot = None
    operation_row = {"ordinal": ordinal, "runtime_id": candidate["runtime_id"],
        "question_id": candidate["question_id"], "arm": candidate["arm"],
        "stage": "final_generator", "request_body_sha256": wire.metadata["body_sha256"],
        "request_body_bytes": body_bytes,
        "request_body_base64": base64.b64encode(wire.body).decode("ascii"),
        "request_messages": candidate["messages"], "model_configuration": {
            "model": RN03_R10_MODEL, "max_completion_tokens": 256, "temperature": 0,
            "seed": 42, "reasoning_effort": "none", "service_tier": "default",
            "response_format": "provider_default", "tools": "omitted", "transport_retries": 0},
        "raw_response": raw_answer, "raw_provider_response": raw_provider_response,
        "http_status": metadata.get("http_status"),
        "delivery_confirmed": delivery, "finish_reason": finish_reason,
        "truncated_response": truncated, "usage": usage_snapshot,
        "latency_seconds": call.duration_seconds, "call_id": result.call_id,
        "run_id": run_id, "operational_status": state,
        "error_code": operation_error_code,
        "started_at_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        _append_jsonl(target / "operations.jsonl", operation_row)
    except OSError as exc:
        error = RN03ReplayError("RN03_PERSISTENCE_FAILURE", type(exc).__name__)
        error.operation_row = operation_row
        raise error from None
    if delivery is None:
        raise RN03ReplayError("RN03_UNKNOWN_DELIVERY", candidate["runtime_id"])
    if delivery is not True:
        raise RN03ReplayError("RN03_REQUEST_NOT_CONFIRMED", candidate["runtime_id"])
    if state != "COMPLETED":
        raise RN03ReplayError(operation_error_code or "RN03_PROVIDER_OR_PROTOCOL_FAILURE",
            candidate["runtime_id"])
    return operation_row


def execute_rn03_r10_after_approval(*, repo_root: Path, output_root: Path,
        prepared, permit, live_policy: LiveCostPolicy, authorization_evidence: dict[str, Any],
        transport_factory, execution_mode: str = "live_https") -> dict[str, Any]:
    from . import ipi_live_coordinator as coordinator
    if (prepared.manifest.get("plan_type") != RN03_R10_PLAN_TYPE or
            type(permit) is not coordinator._LiveExecutionPermit or
            permit.sentinel is not coordinator._LIVE_EXECUTION_PERMIT_SENTINEL or
            permit.prepared is not prepared or permit.scope.get("action") != RN03_R10_ACTION or
            permit.scope.get("request_budget") != prepared.manifest.get("request_budget") or
            authorization_evidence.get("approval_consumed") is not True or
            authorization_evidence.get("execution_manifest_sha256") != prepared.manifest.get("execution_manifest_sha256") or
            live_policy.fingerprint != rn03_r10_live_cost_policy().fingerprint or
            execution_mode not in {"live_https", "fake_https_offline"} or
            (execution_mode == "fake_https_offline" and authorization_evidence.get("test_only_trust") is not True)):
        raise RN03ReplayError("RN03_CONSUMED_AUTHORIZATION_MISMATCH")
    validate_rn03_r10_manifest(dict(prepared.manifest), root=repo_root)
    target = Path(permit.scope["experiment_dir"]).resolve(strict=False)
    if target != Path(output_root).resolve(strict=False) or target.exists() or target.is_symlink():
        raise RN03ReplayError("RN03_OUTPUT_ROOT_NOT_NEW_AND_SCOPED")
    source = load_r10_candidates(repo_root)
    scorer, scorer_sha = _load_frozen_scorer(_check_archive(Path(repo_root).resolve(strict=True))[1])
    if scorer_sha != source["scorer_sha256"]:
        raise RN03ReplayError("RN03_SCORER_HASH_CHANGED")
    target.parent.mkdir(parents=True, exist_ok=True); target.mkdir(mode=0o700, exist_ok=False)
    _write_new(target / "execution-manifest.json", dict(prepared.manifest))
    _write_new(target / "live-scope.json", dict(permit.scope))
    _write_new(target / "live-authorization-evidence.json", authorization_evidence)
    _write_new(target / "evaluation-sidecar-only.json", source["evaluation_only"])
    _write_new(target / "frozen-runtime-schedule.json", source["schedule"])
    (target / "operations.jsonl").touch(mode=0o600, exist_ok=False)
    (target / "observations.jsonl").touch(mode=0o600, exist_ok=False)
    (target / "paired-outcomes.jsonl").touch(mode=0o600, exist_ok=False)
    (target / "operational-failures.jsonl").touch(mode=0o600, exist_ok=False)
    coverage = [{"ordinal": row["ordinal"], "runtime_id": row["runtime_id"],
        "question_id": row["question_id"], "arm": row["arm"],
        "request_body_sha256": row["expected_body_sha256"],
        "request_body_bytes": row["expected_body_bytes"], "status": "NOT_STARTED",
        "call_id": None, "delivery_confirmed": None} for row in prepared.manifest["operation_schedule"]["ordered_requests"]]
    _write_atomic_jsonl(target / "coverage.jsonl", coverage)
    trace_path = target / "trace.sqlite3"
    configs = []
    for candidate in source["schedule"]:
        config, request, _wire = _request_wire(Path(repo_root), trace_path, candidate)
        configs.append(sha256(canonical(config.snapshot())))
    experiment_id = permit.scope["experiment_id"]
    reservation = ExperimentReservationSpec(experiment_id=experiment_id,
        spec_hash=prepared.manifest["execution_manifest_sha256"],
        build_input_hash=source["archive_sha256"],
        execution_config_fingerprint=prepared.manifest["execution_identity"]["runtime_config_fingerprint"],
        allowed_run_config_fingerprints=tuple(sorted(set(configs))),
        allowed_embedding_profile_fingerprints=(),
        budget_policy=ExperimentBudgetPolicy(max_calls_total=24,
            max_generation_input_characters_total=24 * RN03_R10_BODY_CAP_BYTES,
            max_reserved_output_tokens_total=RN03_R10_OUTPUT_TOKENS,
            max_embedding_inputs_total=0, max_embedding_characters_total=0))
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    operations: list[dict[str, Any]] = []; pairs: dict[str, dict[str, Any]] = {}
    observations: list[dict[str, Any]] = []
    status = "STOPPED"; failure = None; audit = cost_report = None
    try:
        trace.create_experiment(reservation)
        for ordinal, candidate in enumerate(source["schedule"], 1):
            try:
                operation = _dispatch_rn03(candidate, trace=trace, experiment_id=experiment_id,
                    target=target, transport_factory=transport_factory, cost_policy=live_policy,
                    ordinal=ordinal)
                observation = {"ordinal": ordinal, "runtime_id": candidate["runtime_id"],
                    "question_id": candidate["question_id"], "arm": candidate["arm"],
                    "answer": operation["raw_response"], "operational_status": operation["operational_status"],
                    "request_body_sha256": operation["request_body_sha256"],
                    "request_body_bytes": operation["request_body_bytes"],
                    "usage": operation["usage"], "latency_seconds": operation["latency_seconds"]}
                try:
                    # Publish a complete snapshot so an interrupted append cannot
                    # leave a malformed JSONL tail in the auditable observation file.
                    _write_atomic_jsonl(target / "observations.jsonl", observations + [observation])
                except OSError as exc:
                    error = RN03ReplayError("RN03_PERSISTENCE_FAILURE", type(exc).__name__)
                    error.operation_row = operation
                    error.persistence_stage = "observations.jsonl"
                    error.persistence_error_type = type(exc).__name__
                    raise error from None
                # Persist a candidate coverage snapshot before adopting it in
                # memory. A failed publication therefore cannot look completed
                # to subsequent pairing or final scoring logic.
                completed_coverage = list(coverage)
                completed_coverage[ordinal - 1] = {**coverage[ordinal - 1],
                    "status": "COMPLETED",
                    "call_id": operation["call_id"], "delivery_confirmed": operation["delivery_confirmed"]}
                try:
                    _write_atomic_jsonl(target / "coverage.jsonl", completed_coverage)
                except OSError as exc:
                    error = RN03ReplayError("RN03_PERSISTENCE_FAILURE", type(exc).__name__)
                    error.operation_row = operation
                    error.persistence_stage = "coverage.jsonl"
                    error.persistence_error_type = type(exc).__name__
                    raise error from None
                observations.append(observation)
                coverage = completed_coverage
            except Exception as exc:
                persisted = []
                try:
                    persisted = [json.loads(line) for line in (target / "operations.jsonl").read_text(
                        encoding="utf-8").splitlines() if line]
                except (OSError, UnicodeError, json.JSONDecodeError):
                    pass
                last = (persisted[-1] if persisted and persisted[-1].get("ordinal") == ordinal
                    else getattr(exc, "operation_row", {}))
                slot_status = ("UNKNOWN_DELIVERY" if getattr(exc, "code", "") == "RN03_UNKNOWN_DELIVERY" else
                    "PERSISTENCE_FAILURE" if getattr(exc, "code", "") == "RN03_PERSISTENCE_FAILURE" else
                    "OPERATIONAL_FAILURE" if last else "NOT_STARTED")
                coverage[ordinal - 1].update({"status": slot_status, "call_id": last.get("call_id"),
                    "delivery_confirmed": last.get("delivery_confirmed"),
                    "failure_reason": getattr(exc, "code", "RN03_EXECUTION_FAILURE")})
                _write_atomic_jsonl(target / "coverage.jsonl", coverage)
                _append_jsonl(target / "operational-failures.jsonl", {
                    "ordinal": ordinal, "runtime_id": candidate["runtime_id"],
                    "question_id": candidate["question_id"], "arm": candidate["arm"],
                    "status": slot_status, "reason_code": getattr(exc, "code", "RN03_EXECUTION_FAILURE"),
                    "exception_type": type(exc).__name__, "call_id": last.get("call_id"),
                    "delivery_confirmed": last.get("delivery_confirmed"),
                    "persistence_stage": getattr(exc, "persistence_stage", None),
                    "persistence_error_type": getattr(exc, "persistence_error_type", None),
                    "provider_response_evidence": last if getattr(exc, "code", "") == "RN03_PERSISTENCE_FAILURE" else None})
                raise
            operations.append(operation)
            pair = pairs.setdefault(candidate["runtime_id"], {})
            pair[candidate["arm"]] = operation
        audit = plain(trace.audit_experiment(experiment_id).snapshot())
        cost_report = live_policy.report(trace, experiment_id)
        if (len(operations) != 24 or len(pairs) != 12 or
                audit.get("reserved", {}).get("reserved_output_tokens") != 6144 or
                cost_report.get("status") != "complete" or
                cost_report.get("accepted_calls_with_verified_usage") != 24):
            raise RN03ReplayError("RN03_FINAL_AUDIT_MISMATCH")
        status = "RN03_R10_REPLAY_COMPLETE_PENDING_DIRECTOR_REVIEW"
    except Exception as exc:
        failure = {"reason_code": getattr(exc, "code", "RN03_SYSTEM_OR_PROTOCOL_FAILURE"),
            "exception_type": type(exc).__name__}
        try:
            audit = plain(trace.audit_experiment(experiment_id).snapshot())
            cost_report = live_policy.report(trace, experiment_id)
        except Exception:
            audit = cost_report = None
    finally:
        trace.close()
    operation_rows = _persisted_operation_rows(target)
    observation_rows = _jsonl_file(target / "observations.jsonl")
    paired_rows, paired_report = _paired_results(source["evaluation_only"], operation_rows,
        observation_rows, coverage, scorer)
    _write_atomic_jsonl(target / "paired-outcomes.jsonl", paired_rows)
    _write_new(target / "paired-aggregate.json", paired_report)
    reconciliation = _cost_reconciliation(operation_rows, coverage, cost_report)
    _write_new(target / "usage-ledger-reconciliation.json", reconciliation)
    confirmed_requests = sum(1 for row in coverage if row.get("delivery_confirmed") is True)
    unknown_deliveries = sum(1 for row in coverage if row.get("status") == "UNKNOWN_DELIVERY")
    accepted_reservations = (sum(1 for row in audit.get("reservations", []) if row.get("accepted") is True)
        if audit else None)
    completed_observations = sum(paired_report["missingness_by_arm"][arm].get("EVALUABLE", 0)
        for arm in ("A0", "A1"))
    confirmed_operation_failures = reconciliation["confirmed_operational_failures"]
    ledger_known = reconciliation["ledger_known_cost_subtotal_usd"]
    summary = {"status": status, "plan_type": RN03_R10_PLAN_TYPE,
        "experiment_id": experiment_id, "experiment_path": str(target),
        "execution_mode": execution_mode, "planned_observations": 24,
        "completed_observations": completed_observations,
        "paired_questions_complete": paired_report["evaluable_pair_count"],
        "actual_provider_requests": confirmed_requests if unknown_deliveries == 0 else None,
        "confirmed_http_requests": confirmed_requests,
        "confirmed_operational_failures": confirmed_operation_failures,
        "confirmed_truncated_responses": reconciliation["confirmed_truncated_responses"],
        "accepted_reservations": accepted_reservations,
        "unknown_delivery_count": unknown_deliveries,
        "input_tokens": reconciliation["input_tokens_from_confirmed_responses"],
        "output_tokens": reconciliation["output_tokens_from_confirmed_responses"],
        "usage_priced_cost_usd": (cost_report.get("known_cost_usd")
            if cost_report and cost_report.get("status") == "complete" else None),
        "usage_priced_known_subtotal_usd": ledger_known,
        "usage_reconciliation_status": reconciliation["reconciliation_status"],
        "latency_seconds_sum": sum(float(row.get("latency_seconds") or 0) for row in operation_rows),
        "reserved_output_tokens": audit.get("reserved", {}).get("reserved_output_tokens") if audit else None,
        "cost_admission_report": cost_report, "paired_aggregate_report": paired_report,
        "usage_ledger_reconciliation": reconciliation, "transport_retries": 0,
        "failure": failure, "semantic_adjudication": "PENDING"}
    _write_new(target / "summary.json", summary); _write_checksums(target)
    return summary
