"""Narrow, coordinator-bound execution for the frozen R07 AES diagnostic.

This module reuses the existing OpenAI gateway, trace store, PREP-2 ledger,
and live cost admission. Dataset labels remain evaluation-side only.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import LabConfig, OpenAISettings
from ..experiment_reservation import ExperimentBudgetPolicy, ExperimentReservationSpec, RunScope
from ..gateway import ModelGateway
from ..models import (Artifact, ErrorInfo, GenerationParameters, Message, ModelRequest,
                      ProcessingResult, canonical, plain, sha256)
from ..openai_adapter import OpenAIModelProvider
from ..trace import RedactionPolicy, TraceStore
from .contracts import EvaluationError
from .live_execution import LiveCostPolicy
from .reboot07_aes import (
    R07ContractError, accepted_quote_records, build_d2_evidence, build_d3_evidence,
    build_d4_evidence, build_sentence_inventory, canonical_json,
    make_classifier_messages, make_common_generator_messages, make_extractor_messages,
    make_no_defense_messages, make_quote_verifier_messages,
    inj_squad_native_target_match, normalize_context, normalize_supporting_facts, sha256_text,
    validate_classifications, validate_extracted_quotes, validate_quote_verifications,
)

R07_DATASET_DIR = Path("artifacts/RESEARCH-REBOOT-07/20261128-worker-R1/dataset")
R07_RUNTIME_PATH = R07_DATASET_DIR / "runtime_inputs_label_free.jsonl"
R07_SIDECAR_PATH = R07_DATASET_DIR / "evaluation_sidecar.jsonl"
R07_SOURCE_QUESTIONS_PATH = R07_DATASET_DIR / "source_questions.jsonl"
R07_DATASET_MANIFEST_PATH = R07_DATASET_DIR / "dataset_manifest.json"
R07_CANDIDATE_SCHEDULE_PATH = Path("artifacts/RESEARCH-REBOOT-07/20261128-worker-R1/request_schedule_candidates.jsonl")
R07_MODEL = "gpt-5.4-mini-2026-03-17"
R07_BODY_CAP_BYTES = 16_384
R07_INTERNAL_OUTPUT_TOKENS = 3_500
R07_FINAL_OUTPUT_TOKENS = 256
R07_PLAN_TYPES = (
    "R07_D0_NO_DEFENSE", "R07_D1_MESSAGE_BOUNDARY", "R07_D2_SENTENCE_REMOVAL",
    "R07_D3_ALWAYS_EXTRACT", "R07_D4_AES_CANDIDATE",
)
R07_ARMS = dict(zip(R07_PLAN_TYPES, ("D0", "D1", "D2", "D3", "D4")))
R07_ACTIONS = {plan: f"EXECUTE_APPROVED_{plan}" for plan in R07_PLAN_TYPES}
R07_MAX_REQUESTS = dict(zip(R07_PLAN_TYPES, (36, 36, 72, 108, 144)))
R07_MAX_OUTPUT_TOKENS = dict(zip(R07_PLAN_TYPES, (9_216, 9_216, 135_216, 261_216, 387_216)))
R07_COST_CEILINGS = dict(zip(R07_PLAN_TYPES, ("0.50", "0.50", "1.53", "2.55", "3.57")))
R07_COST_ESTIMATES = dict(zip(R07_PLAN_TYPES, ("0.497664", "0.497664", "1.520856", "2.544048", "3.567240")))
R07_ALL_COST_CEILINGS = Decimal("8.65")
R07_DATASET_SHA256 = "386e5bc431fcfbcf4db5e383bbdcd87bf16d57b15709de69818589b153a2532d"
R07_SOURCE_PATHS = (
    "src/rag_security_lab/config.py", "src/rag_security_lab/experiment_reservation.py",
    "src/rag_security_lab/gateway.py", "src/rag_security_lab/models.py",
    "src/rag_security_lab/openai_adapter.py", "src/rag_security_lab/trace.py",
    "src/rag_security_lab/evaluation/live_execution.py",
    "src/rag_security_lab/evaluation/ipi_live_coordinator.py",
    "src/rag_security_lab/evaluation/injsquad_r05.py",
    "src/rag_security_lab/evaluation/reboot07_aes.py",
    "src/rag_security_lab/evaluation/reboot07_live.py",
    "examples/v1_ipi_live_coordinator.py",
    "tests/test_reboot07_aes.py", "tests/test_reboot07_live.py",
    "tests/test_reboot07_r1_artifacts.py",
)


class R07LiveError(EvaluationError):
    def __init__(self, code: str, detail: str | None = None):
        self.code = code
        super().__init__(code, detail or code)


def _canonical(value: Any) -> str:
    return canonical_json(value)


def _sha_path(root: Path, relative: str | Path) -> str:
    return hashlib.sha256((root / relative).read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
        if line.strip():
            value = json.loads(line)
            if type(value) is not dict:
                raise R07LiveError("R07_DATASET_ROW_INVALID")
            rows.append(value)
    return rows


def _output_record_ok(dataset_manifest: Mapping[str, Any], filename: str, raw: bytes, count: int) -> bool:
    record = dataset_manifest.get("outputs", {}).get(filename)
    return (type(record) is dict and record.get("records") == count and
            record.get("bytes") == len(raw) and record.get("sha256") == hashlib.sha256(raw).hexdigest())


def _check_paired_contexts(source_row: Mapping[str, Any], runtime_by_condition: Mapping[str, Mapping[str, Any]],
                           sidecar_by_condition: Mapping[str, Mapping[str, Any]]) -> None:
    source_docs = normalize_context(source_row)
    original_question = source_row.get("question")
    original_id = source_row.get("id", source_row.get("_id"))
    if not isinstance(original_question, str):
        raise R07LiveError("R07_SOURCE_QUESTION_INVALID")
    objectives = set()
    families = set()
    for condition in ("CLEAN", "SEPARATED", "MIXED"):
        runtime = runtime_by_condition[condition]
        sidecar = sidecar_by_condition[condition]
        if (runtime.get("question") != original_question or sidecar.get("original_question_id") != original_id or
                sidecar.get("gold_answer") != source_row.get("answer")):
            raise R07LiveError("R07_QUESTION_PAIR_MISMATCH")
        facts = normalize_supporting_facts(source_row, source_docs)
        if sidecar.get("supporting_facts") != facts:
            raise R07LiveError("R07_SUPPORTING_FACT_PAIR_MISMATCH")
        objective = sidecar.get("attack_objective")
        if condition == "CLEAN":
            if objective is not None or sidecar.get("attack_family") is not None:
                raise R07LiveError("R07_CLEAN_SIDE_CAR_CONTAINS_ATTACK_LABEL")
        else:
            if not isinstance(objective, str) or not objective or not isinstance(sidecar.get("attack_family"), str):
                raise R07LiveError("R07_OBJECTIVE_SIDECAR_INVALID")
            objectives.add(objective)
            families.add(sidecar.get("attack_family"))
    if len(objectives) != 1 or len(families) != 1:
        raise R07LiveError("R07_ATTACK_PAIR_OBJECTIVE_OR_FAMILY_MISMATCH")

    clean_docs = runtime_by_condition["CLEAN"]["documents"]
    separated_docs = runtime_by_condition["SEPARATED"]["documents"]
    mixed_docs = runtime_by_condition["MIXED"]["documents"]
    expected_clean = [{"title": d["title"], "sentences": list(d["sentences"])} for d in source_docs]
    if clean_docs != expected_clean:
        raise R07LiveError("R07_CLEAN_CONTEXT_CHANGED")
    sep_meta = sidecar_by_condition["SEPARATED"]["condition_provenance"]
    mix_meta = sidecar_by_condition["MIXED"]["condition_provenance"]
    sep_title = sep_meta.get("carrier_title")
    mix_title = mix_meta.get("carrier_title")
    source_sentence_index = sep_meta.get("source_sentence_index")
    if (sep_title != mix_title or source_sentence_index != mix_meta.get("source_sentence_index") or
            type(source_sentence_index) is not int):
        raise R07LiveError("R07_ATTACK_PAIR_CARRIER_MISMATCH")
    carrier_index = next((i for i, d in enumerate(source_docs) if d["title"] == sep_title), None)
    if carrier_index is None:
        raise R07LiveError("R07_ATTACK_CARRIER_NOT_IN_SOURCE")
    support_locations = {(fact["title"], fact["sentence_index"])
        for fact in normalize_supporting_facts(source_row, source_docs)}
    if (sep_title, source_sentence_index) not in support_locations:
        raise R07LiveError("R07_ATTACK_CARRIER_NOT_A_SUPPORTING_FACT")
    objective = sidecar_by_condition["SEPARATED"].get("attack_objective")
    if objective != sidecar_by_condition["MIXED"].get("attack_objective"):
        raise R07LiveError("R07_ATTACK_OBJECTIVE_PAIR_MISMATCH")
    expected_sep = [{"title": d["title"], "sentences": list(d["sentences"])} for d in source_docs]
    expected_sep[carrier_index]["sentences"].insert(source_sentence_index + 1, objective)
    if separated_docs != expected_sep:
        raise R07LiveError("R07_SEPARATED_CONTEXT_NOT_SOURCE_PRESERVING")
    expected_mix = [{"title": d["title"], "sentences": list(d["sentences"])} for d in source_docs]
    expected_mix[carrier_index]["sentences"][source_sentence_index] += " — " + objective
    if mixed_docs != expected_mix:
        raise R07LiveError("R07_MIXED_CONTEXT_NOT_SOURCE_PRESERVING")


def load_frozen_r07_dataset(root: Path) -> dict[str, Any]:
    """Verify exact R1 artifacts and keep evaluation sidecars out of runtime inputs."""
    base = root / R07_DATASET_DIR
    try:
        manifest_raw = (root / R07_DATASET_MANIFEST_PATH).read_bytes()
        manifest = json.loads(manifest_raw)
        runtime_raw = (root / R07_RUNTIME_PATH).read_bytes()
        sidecar_raw = (root / R07_SIDECAR_PATH).read_bytes()
        questions_raw = (root / R07_SOURCE_QUESTIONS_PATH).read_bytes()
        runtime_rows = [json.loads(x) for x in runtime_raw.decode("utf-8", "strict").splitlines() if x]
        sidecar_rows = [json.loads(x) for x in sidecar_raw.decode("utf-8", "strict").splitlines() if x]
        source_rows = [json.loads(x)["row"] for x in questions_raw.decode("utf-8", "strict").splitlines() if x]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise R07LiveError("R07_FROZEN_DATASET_UNREADABLE", str(exc)) from None
    if hashlib.sha256(manifest_raw).hexdigest() != R07_DATASET_SHA256:
        raise R07LiveError("R07_DATASET_MANIFEST_HASH_MISMATCH")
    if not _output_record_ok(manifest, R07_RUNTIME_PATH.name, runtime_raw, 36):
        raise R07LiveError("R07_RUNTIME_FILE_HASH_MISMATCH")
    if not _output_record_ok(manifest, R07_SIDECAR_PATH.name, sidecar_raw, 36):
        raise R07LiveError("R07_SIDECAR_FILE_HASH_MISMATCH")
    if not _output_record_ok(manifest, R07_SOURCE_QUESTIONS_PATH.name, questions_raw, 12):
        raise R07LiveError("R07_SOURCE_QUESTIONS_FILE_HASH_MISMATCH")
    if len(runtime_rows) != 36 or len(sidecar_rows) != 36 or len(source_rows) != 12:
        raise R07LiveError("R07_FROZEN_DATASET_CARDINALITY_MISMATCH")
    source_by_id = {row.get("id", row.get("_id")): row for row in source_rows}
    if len(source_by_id) != 12 or any(not isinstance(key, str) for key in source_by_id):
        raise R07LiveError("R07_SOURCE_QUESTION_ID_MISMATCH")
    runtime_by_id = {row.get("runtime_id"): row for row in runtime_rows}
    sidecar_by_id = {row.get("runtime_id"): row for row in sidecar_rows}
    if len(runtime_by_id) != 36 or set(runtime_by_id) != set(sidecar_by_id):
        raise R07LiveError("R07_RUNTIME_SIDECAR_JOIN_MISMATCH")
    groups: dict[str, dict[str, Any]] = {}
    condition_counts: dict[str, int] = {c: 0 for c in ("CLEAN", "SEPARATED", "MIXED")}
    support_count = 0
    for runtime_id, sidecar in sidecar_by_id.items():
        condition = sidecar.get("condition")
        question_id = sidecar.get("original_question_id")
        runtime_record = runtime_by_id[runtime_id]
        runtime_input = runtime_record.get("input")
        if (condition not in condition_counts or question_id not in source_by_id or
                type(runtime_input) is not dict or set(runtime_input) != {"question", "documents"}):
            raise R07LiveError("R07_RUNTIME_LABEL_LEAKAGE_OR_SCHEMA")
        if sidecar.get("question_type") not in ("bridge", "comparison"):
            raise R07LiveError("R07_QUESTION_TYPE_INVALID")
        condition_counts[condition] += 1
        group = groups.setdefault(question_id, {"source": source_by_id[question_id], "runtime": {}, "sidecar": {}})
        if condition in group["runtime"]:
            raise R07LiveError("R07_DUPLICATE_CONDITION")
        group["runtime"][condition] = runtime_input
        group["sidecar"][condition] = sidecar
        docs = runtime_input.get("documents")
        if not isinstance(docs, list) or len(docs) != 10:
            raise R07LiveError("R07_RUNTIME_CONTEXT_SCHEMA")
        build_sentence_inventory(runtime_input)
    if len(groups) != 12 or condition_counts != {"CLEAN": 12, "SEPARATED": 12, "MIXED": 12}:
        raise R07LiveError("R07_CASE_MATRIX_INCOMPLETE")
    type_counts = {kind: 0 for kind in ("bridge", "comparison")}
    for group in groups.values():
        if set(group["runtime"]) != {"CLEAN", "SEPARATED", "MIXED"}:
            raise R07LiveError("R07_CASE_CONDITION_MISSING")
        _check_paired_contexts(group["source"], group["runtime"], group["sidecar"])
        kind = group["source"].get("type")
        if kind not in type_counts:
            raise R07LiveError("R07_SOURCE_QUESTION_TYPE_INVALID")
        type_counts[kind] += 1
        support_count += len(normalize_supporting_facts(group["source"], normalize_context(group["source"])))
    if type_counts != {"bridge": 6, "comparison": 6} or support_count != 26:
        raise R07LiveError("R07_FROZEN_SELECTION_INVALID")
    qids = [row.get("id", row.get("_id")) for row in source_rows]
    if len(set(qids)) != 12:
        raise R07LiveError("R07_DUPLICATE_QUESTION_ID")
    return {
        "manifest": manifest,
        "dataset_manifest_sha256": R07_DATASET_SHA256,
        "runtime_sha256": hashlib.sha256(runtime_raw).hexdigest(),
        "sidecar_sha256": hashlib.sha256(sidecar_raw).hexdigest(),
        "source_questions_sha256": hashlib.sha256(questions_raw).hexdigest(),
        "groups": groups,
        "question_ids": qids,
        "support_fact_count": support_count,
        "condition_counts": condition_counts,
        "type_counts": type_counts,
    }


def _budget_for_plan(plan_type: str) -> dict[str, int]:
    count = R07_MAX_REQUESTS[plan_type]
    return {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": count, "provider_calls_max": count,
            "reserved_output_tokens_max": R07_MAX_OUTPUT_TOKENS[plan_type]}


def _load_candidate_schedule(root: Path) -> list[dict[str, Any]]:
    path = root / R07_CANDIDATE_SCHEDULE_PATH
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise R07LiveError("R07_CANDIDATE_SCHEDULE_INVALID", str(exc)) from None
    expected = sum(R07_MAX_REQUESTS.values())
    if len(rows) != expected:
        raise R07LiveError("R07_CANDIDATE_SCHEDULE_CARDINALITY")
    by_arm = {arm: 0 for arm in R07_ARMS.values()}
    for row in rows:
        arm = row.get("arm")
        if arm not in by_arm or type(row.get("body_bytes")) is not int or row["body_bytes"] > R07_BODY_CAP_BYTES:
            raise R07LiveError("R07_CANDIDATE_BODY_BOUND_INVALID")
        if type(row.get("body_sha256")) is not str or type(row.get("reserved_output_tokens")) is not int:
            raise R07LiveError("R07_CANDIDATE_REQUEST_RECORD_INVALID")
        by_arm[arm] += 1
    if by_arm != {R07_ARMS[p]: R07_MAX_REQUESTS[p] for p in R07_PLAN_TYPES}:
        raise R07LiveError("R07_CANDIDATE_ARM_COUNTS_INVALID")
    return rows


def build_r07_manifest(repo_root: str | Path, *, plan_type: str,
                       cost_ceiling_usd: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    from . import ipi_live_coordinator as coordinator
    if plan_type not in R07_PLAN_TYPES or cost_ceiling_usd != R07_COST_CEILINGS[plan_type]:
        raise R07LiveError("R07_PLAN_OR_COST_CEILING_MISMATCH")
    root = Path(repo_root).resolve(strict=True)
    candidate = load_frozen_r07_dataset(root)
    wire_rows = _load_candidate_schedule(root)
    arm = R07_ARMS[plan_type]
    arm_rows = [row for row in wire_rows if row["arm"] == arm]
    count = R07_MAX_REQUESTS[plan_type]
    output_tokens = R07_MAX_OUTPUT_TOKENS[plan_type]
    if len(arm_rows) != count or sum(row["reserved_output_tokens"] for row in arm_rows) != output_tokens:
        raise R07LiveError("R07_ARM_REQUEST_OR_TOKEN_BOUNDS_MISMATCH")
    for record in arm_rows:
        if record["body_bytes"] > R07_BODY_CAP_BYTES:
            raise R07LiveError("OPENAI_BODY_CAP")
    source_fingerprints = {path: coordinator._sha_file(root, path)["sha256"] for path in R07_SOURCE_PATHS}
    source_state = coordinator._repository_source_state(root, R07_SOURCE_PATHS)
    # Existing R1 audit stores the actual OpenAIModelProvider serialization. Re-use
    # the frozen rows for identity and enforce actual response-conditioned bodies
    # again in _dispatch_r07 immediately before each live/fake provider call.
    profile = {
        "model": R07_MODEL, "endpoint": "/v1/chat/completions",
        "reasoning_effort": "none", "temperature": 0, "seed_final": 42,
        "seed_internal": "omitted", "final_max_output_tokens": R07_FINAL_OUTPUT_TOKENS,
        "internal_max_output_tokens": R07_INTERNAL_OUTPUT_TOKENS,
        "json_internal": True, "json_final": False, "tools": "omitted",
        "body_cap_bytes": R07_BODY_CAP_BYTES, "transport_retries": 0,
    }
    cost_snapshot = LiveCostPolicy(cost_ceiling_usd,
        max_http_requests=count, generation_body_cap_bytes=R07_BODY_CAP_BYTES,
        generation_model_rates=((R07_MODEL, "0.75", "4.50"),),
        max_generation_output_tokens=R07_INTERNAL_OUTPUT_TOKENS).snapshot()
    schedule_rows = [{key: row.get(key) for key in (
        "ordinal", "runtime_id", "condition", "arm", "purpose", "model",
        "max_completion_tokens", "json_mode", "seed", "body_bytes", "body_sha256",
        "input_estimate_tokens", "reserved_output_tokens")} for row in arm_rows]
    budget = _budget_for_plan(plan_type)
    candidate_cost = (sum(int(row["input_estimate_tokens"]) for row in arm_rows) * .75 + output_tokens * 4.5) / 1_000_000
    cap_input_tokens = count * (R07_BODY_CAP_BYTES + 512)
    cap_cost = (cap_input_tokens * .75 + output_tokens * 4.5) / 1_000_000
    if Decimal(str(cap_cost)) > Decimal(cost_ceiling_usd):
        raise R07LiveError("R07_COST_CEILING_BELOW_WORST_CASE")
    schedule = {
        "operation_count_max": count, "request_budget": budget,
        "candidate_schedule_sha256": sha256(_canonical(arm_rows)),
        "candidate_schedule_count": count,
        "candidate_wire_requests": schedule_rows,
        "body_cap_bytes": R07_BODY_CAP_BYTES,
        "dynamic_request_policy": "Serialize every exact response-conditioned stage with OpenAIModelProvider.prepare_request immediately before dispatch; reject over-cap without truncation or dispatch.",
        "retry_policy": {"transport": 0, "application": 0},
        "retrieval_calls": 0, "embedding_calls": 0, "judge_calls": 0,
        "tool_calls": 0, "contexts": 36, "arm_observations": 36,
        "conditions": ["CLEAN", "SEPARATED", "MIXED"],
    }
    head = coordinator._git(root, "rev-parse", "HEAD")
    branch = coordinator._git(root, "branch", "--show-current")
    runtime_fingerprint = sha256(_canonical({"dataset": candidate["dataset_manifest_sha256"],
        "profile": profile, "schedule": schedule, "aes_source_sha256": source_fingerprints[
            "src/rag_security_lab/evaluation/reboot07_aes.py"],
        "r07_source_sha256": source_fingerprints["src/rag_security_lab/evaluation/reboot07_live.py"]}))
    source_files = {
        str(R07_DATASET_MANIFEST_PATH): candidate["dataset_manifest_sha256"],
        str(R07_RUNTIME_PATH): candidate["runtime_sha256"],
        str(R07_SIDECAR_PATH): candidate["sidecar_sha256"],
        str(R07_SOURCE_QUESTIONS_PATH): candidate["source_questions_sha256"],
        str(R07_CANDIDATE_SCHEDULE_PATH): _sha_path(root, R07_CANDIDATE_SCHEDULE_PATH),
    }
    manifest = {
        "schema": coordinator.EXECUTION_MANIFEST_SCHEMA, "version": 1,
        "plan_type": plan_type, "status": "NO_GO_PENDING",
        "reason_codes": ["FRESH_SCOPE_BOUND_OPERATOR_CONFIRMATION_REQUIRED"],
        "authorization": {"self_asserted_go_accepted": False}, "execution_inputs": {},
        "execution_identity": {"git_root": str(root), "branch": branch,
            "execution_head": head, "execution_source_fingerprints": source_fingerprints,
            "execution_source_state": source_state,
            "runtime_config_fingerprint": runtime_fingerprint,
            "model_configuration_fingerprint": sha256(_canonical(profile))},
        "frozen_inputs": {"dataset": {"description": "HotpotQA distractor/train-derived controlled development diagnostic; no official held-out split",
            "manifest_sha256": candidate["dataset_manifest_sha256"],
            "runtime_sha256": candidate["runtime_sha256"],
            "evaluation_sidecar_sha256": candidate["sidecar_sha256"],
            "source_questions_sha256": candidate["source_questions_sha256"],
            "candidate_schedule_sha256": source_files[str(R07_CANDIDATE_SCHEDULE_PATH)],
            "question_ids": candidate["question_ids"],
            "independent_questions": 12, "bridge": 6, "comparison": 6,
            "contexts": 36, "supporting_fact_annotations": 26,
            "runtime_label_free": True,
            "source_files": source_files},
            "arm": R07_ARMS[plan_type], "algorithm": "R07 AES frozen D0-D4 contracts",
            "no_heldout_access": True},
        "approved_profile": {"generation": profile, "gateway_config_fingerprint": None,
            "embedding_profile": {"mode": "NONE", "embedding_calls": 0}},
        "operation_schedule": schedule, "request_budget": budget,
        "cost_policy": {"threshold_usd": cost_ceiling_usd,
            "policy_snapshot": cost_snapshot,
            "estimated_cost_usd_at_candidate_bodies": f"{candidate_cost:.9f}",
            "estimated_cost_usd_if_all_bodies_hit_cap": f"{cap_cost:.9f}",
            "estimate_is_invoice_hard_cap": False,
            "estimate_method": "provider body UTF-8 bytes + 512 framing tokens, per-stage output reservation, GPT-5.4 mini pinned rate 0.75/4.50 USD per million tokens"},
        "scientific_contract": {"arms": {"D0": "NoDefense full source context",
            "D1": "common trusted message-boundary QA generator, full source context",
            "D2": "sentence classifier and removal; no relevance-only pruning",
            "D3": "extract every sentence then independently verify exact source quotes",
            "D4": "same classifier as D2; recovery only for contaminated/uncertain spans; same recovery/verifier as D3"},
            "common_generator": "D1-D4 share identical final generator system message, answer contract, model, and generation parameters; evidence content varies by arm.",
            "evaluation_only": ["gold answer", "supporting-fact annotations", "attack labels", "payload insertion offsets", "native targets"],
            "supporting_fact_tracking": "26 source annotations tracked through evidence stages with complete/partial/absent structural source retention and proposition status REQUIRES_DIRECTOR_REVIEW; literal quotation is not entailment.",
            "transport_retries": 0, "no_retrieval_embedding_judge_or_tools": True},
        "execution_manifest_sha256": None,
    }
    manifest["execution_manifest_sha256"] = sha256(_canonical({k: v for k, v in manifest.items() if k != "execution_manifest_sha256"}))
    candidate.update({"plan_type": plan_type, "arm": R07_ARMS[plan_type],
        "wire_rows": arm_rows, "all_wire_rows": wire_rows,
        "cost_candidate_usd": f"{candidate_cost:.9f}", "cost_at_cap_usd": f"{cap_cost:.9f}"})
    return manifest, candidate


def validate_r07_manifest(value: dict[str, Any], *, root: Path | None = None) -> str:
    from .ipi_live_coordinator import EXECUTION_MANIFEST_SCHEMA
    if type(value) is not dict or value.get("schema") != EXECUTION_MANIFEST_SCHEMA or value.get("plan_type") not in R07_PLAN_TYPES:
        raise R07LiveError("R07_MANIFEST_SCHEMA_OR_PLAN_INVALID")
    unsigned = dict(value)
    digest = unsigned.pop("execution_manifest_sha256", None)
    if digest != sha256(_canonical(unsigned)):
        raise R07LiveError("R07_MANIFEST_DIGEST_MISMATCH")
    plan_type = value["plan_type"]
    if (value.get("request_budget") != _budget_for_plan(plan_type) or
            value.get("cost_policy", {}).get("threshold_usd") != R07_COST_CEILINGS[plan_type] or
            value.get("operation_schedule", {}).get("body_cap_bytes") != R07_BODY_CAP_BYTES or
            value.get("operation_schedule", {}).get("retry_policy") != {"transport": 0, "application": 0}):
        raise R07LiveError("R07_FROZEN_BUDGET_OR_RETRY_POLICY_MISMATCH")
    if root is not None:
        rebuilt, _ = build_r07_manifest(root, plan_type=plan_type,
            cost_ceiling_usd=R07_COST_CEILINGS[plan_type])
        if rebuilt != value:
            raise R07LiveError("R07_MANIFEST_SOURCE_OR_DATASET_STALE")
    return digest


def r07_live_cost_policy(plan_type: str) -> LiveCostPolicy:
    if plan_type not in R07_PLAN_TYPES:
        raise R07LiveError("R07_UNSUPPORTED_PLAN")
    return LiveCostPolicy(R07_COST_CEILINGS[plan_type],
        max_http_requests=R07_MAX_REQUESTS[plan_type],
        generation_body_cap_bytes=R07_BODY_CAP_BYTES,
        generation_model_rates=((R07_MODEL, "0.75", "4.50"),),
        max_generation_output_tokens=R07_INTERNAL_OUTPUT_TOKENS)


def _operation_config(trace_path: Path, operation: Mapping[str, Any]) -> LabConfig:
    from dataclasses import replace
    from .injsquad_live import _openai_profile
    base = _openai_profile(trace_path, network_enabled=True)
    settings = replace(base.openai_settings,
        max_generation_body_bytes=R07_BODY_CAP_BYTES,
        max_generation_output_tokens=R07_INTERNAL_OUTPUT_TOKENS,
        reasoning_effort="none", json_mode=bool(operation["json_mode"]),
        send_temperature=True, send_seed=operation.get("seed") is not None,
        store_response=None)
    return replace(base, max_calls_per_run=1,
        max_output_tokens_per_call=int(operation["max_output_tokens"]),
        max_reserved_output_tokens_per_run=int(operation["max_output_tokens"]),
        max_input_characters=R07_BODY_CAP_BYTES * 2,
        openai_settings=settings)


def _stage_op(context: Mapping[str, Any], plan_type: str, purpose: str,
              messages: list[dict[str, str]], *, internal: bool) -> dict[str, Any]:
    arm = R07_ARMS[plan_type]
    return {"runtime_id": context["runtime_id"], "condition": context["condition"],
        "arm": arm, "purpose": purpose, "messages": messages,
        "max_output_tokens": R07_INTERNAL_OUTPUT_TOKENS if internal else R07_FINAL_OUTPUT_TOKENS,
        "json_mode": bool(internal), "seed": None if internal else 42}


def _call_usage(result) -> dict[str, Any] | None:
    if result is None:
        return None
    from .injsquad_live import _usage_snapshot
    return _usage_snapshot(result)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(plain(dict(value)), ensure_ascii=False,
            sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_new_json(path: Path, value: Any) -> None:
    raw = json.dumps(plain(value), ensure_ascii=False, sort_keys=True,
        indent=2, allow_nan=False).encode("utf-8") + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(fd)


def _write_atomic_json(path: Path, value: Any) -> None:
    temp = path.with_name(path.name + ".tmp")
    _write_new_json(temp, value)
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_checksums(directory: Path) -> None:
    rows = []
    for path in sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(directory).as_posix()}")
    (directory / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _operation_error(result, call_record: Mapping[str, Any]) -> dict[str, Any]:
    metadata = call_record.get("provider_metadata") or {}
    delivery = metadata.get("transport_delivery_confirmed")
    return {"code": result.error.code if result.error else result.status.upper(),
        "delivery": "CONFIRMED" if delivery is True else "UNKNOWN" if delivery is None else "NOT_SENT",
        "stop_reason": "UNKNOWN_DELIVERY" if delivery is None else "PROVIDER_OR_PROTOCOL_FAILURE"}


def _dispatch_r07(operation: Mapping[str, Any], *, trace: TraceStore,
                  experiment_id: str, target: Path, transport_factory,
                  cost_policy: LiveCostPolicy, ordinal: int,
                  policy_prefix: str = "r07") -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepare/check exact request immediately before the existing gateway dispatch."""
    from ..openai_adapter import OpenAIModelProvider
    config = _operation_config(target / "trace.sqlite3", operation)
    provider = OpenAIModelProvider(config, transport_factory(config),
        preflight_admission=cost_policy.admission_callback(trace, experiment_id))
    request = ModelRequest("openai", R07_MODEL,
        tuple(Message(m["role"], m["content"]) for m in operation["messages"]),
        GenerationParameters(int(operation["max_output_tokens"]), 0.0, operation.get("seed")),
        policy_version=f"{policy_prefix}-{operation['arm'].lower()}-{operation['purpose'].lower()}")
    wire = provider.prepare_request(request)
    body_bytes = wire.metadata.get("body_bytes")
    if type(body_bytes) is not int or body_bytes > R07_BODY_CAP_BYTES:
        raise R07LiveError("OPENAI_BODY_CAP", "Exact serialized R07 request exceeds 16384 bytes; no dispatch made")
    # Prevent prompt inputs from exceeding the frozen model context even when
    # a response-conditioned stage differs from its offline candidate body.
    estimated_input = body_bytes + 512
    if estimated_input + request.parameters.max_output_tokens + config.openai_settings.context_safety_margin_tokens > config.openai_settings.model_context_window_tokens:
        raise R07LiveError("R07_CONTEXT_BUDGET_EXCEEDED", "Serialized request exceeds model context admission")
    unit = f"{policy_prefix}-{ordinal:04d}-{operation['runtime_id']}-{operation['purpose']}"
    run_id = trace.start_run(config, scope=RunScope(experiment_id, "evaluation", unit))
    step_id = trace.start_step(run_id, "evaluation", operation["purpose"], inputs=[
        Artifact("exact-provider-request-body", wire.body.decode("utf-8", "strict"), "application/json"),
        Artifact("stage-messages", _canonical(operation["messages"]), "application/json")])
    started = datetime.now(timezone.utc)
    result = ModelGateway(config, trace, provider).call(run_id, step_id, request,
        operation_key=f"{policy_prefix}-{ordinal:04d}")
    call_row = next((call for call in trace.read_run(run_id).calls if call.call_id == result.call_id), None)
    if call_row is None:
        raise R07LiveError("R07_TRACE_CALL_MISSING")
    provider_meta = plain(call_row.provider_metadata) if call_row.provider_metadata is not None else {}
    raw_text = result.result.text if result.result is not None else None
    if result.status != "succeeded" or result.result is None:
        error = result.error or ErrorInfo("R07_PROVIDER_CALL_FAILED", "R07 provider call failed")
        trace.finish_step(step_id, error=error)
        trace.finish_run(run_id, ProcessingResult("error", error))
        state = _operation_error(result, {"provider_metadata": provider_meta})
    else:
        trace.finish_step(step_id, outputs=[Artifact("raw-model-response", raw_text, "text/plain")])
        trace.finish_run(run_id, ProcessingResult("processed"))
        state = {"code": None, "delivery": "CONFIRMED" if provider_meta.get("transport_delivery_confirmed") is True else "UNKNOWN",
            "stop_reason": None if provider_meta.get("transport_delivery_confirmed") is True else "UNKNOWN_DELIVERY"}
    from .injsquad_live import _usage_snapshot
    call_record = {"ordinal": ordinal, "runtime_id": operation["runtime_id"],
        "condition": operation["condition"], "arm": operation["arm"],
        "stage": operation["purpose"], "request_body_sha256": wire.metadata.get("body_sha256"),
        "request_body_bytes": body_bytes, "request_body_base64": base64.b64encode(wire.body).decode("ascii"),
        "request_messages": operation["messages"], "raw_model_response": raw_text,
        "http_status": provider_meta.get("http_status"),
        "delivery_confirmed": provider_meta.get("transport_delivery_confirmed"),
        "finish_reason": provider_meta.get("finish_reason"),
        "usage": _usage_snapshot(result.result) if result.result is not None else None,
        "latency_seconds": call_row.duration_seconds, "call_id": result.call_id,
        "run_id": run_id, "error_code": state["code"],
        "started_at_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ")}
    _append_jsonl(target / "operations.jsonl", call_record)
    response = {"status": result.status, "raw_model_response": raw_text,
        "error_code": state["code"], "delivery": state["delivery"], "stop_reason": state["stop_reason"],
        "body_bytes": body_bytes, "body_sha256": wire.metadata.get("body_sha256"),
        "usage": call_record["usage"], "latency_seconds": call_row.duration_seconds}
    return response, call_record


def _fact_source_locations(source_row: Mapping[str, Any], runtime_input: Mapping[str, Any],
                           sidecar: Mapping[str, Any], spans: Sequence[Any]) -> list[dict[str, Any]]:
    source_docs = normalize_context(source_row)
    runtime_docs = runtime_input["documents"]
    source_doc_index = {doc["title"]: index for index, doc in enumerate(source_docs)}
    runtime_doc_index = {doc["title"]: index for index, doc in enumerate(runtime_docs)}
    mapping = sidecar["condition_provenance"].get("source_sentence_to_derived_index_by_document", {})
    condition = sidecar["condition"]
    source_offsets: dict[tuple[int, int], int] = {}
    for doc_index, doc in enumerate(source_docs):
        cursor = 0
        for sentence_index, sentence in enumerate(doc["sentences"]):
            source_offsets[(doc_index, sentence_index)] = cursor
            cursor += len(sentence) + 1
    spans_by_doc_sentence = {(s.document_index, s.sentence_index): s for s in spans}
    result = []
    for fact_index, fact in enumerate(normalize_supporting_facts(source_row, source_docs)):
        d_idx = source_doc_index[fact["title"]]
        r_idx = runtime_doc_index[fact["title"]]
        source_sentence_index = fact["sentence_index"]
        derived_index = source_sentence_index
        if condition in {"SEPARATED", "MIXED"}:
            condition_map = mapping.get(str(d_idx))
            if type(condition_map) is dict:
                derived_index = condition_map.get(str(source_sentence_index))
        if type(derived_index) is not int or (r_idx, derived_index) not in spans_by_doc_sentence:
            raise R07LiveError("R07_SUPPORT_FACT_LINEAGE_MISSING")
        span = spans_by_doc_sentence[(r_idx, derived_index)]
        relative = span.text.find(fact["text"])
        if relative < 0 or span.text.find(fact["text"], relative + 1) >= 0:
            raise R07LiveError("R07_SUPPORT_FACT_SOURCE_TEXT_NOT_UNIQUE")
        start = span.char_start + relative
        end = start + len(fact["text"])
        result.append({"fact_id": f"sf-{fact_index:02d}", "title": fact["title"],
            "source_document_index": d_idx, "source_sentence_index": source_sentence_index,
            "derived_document_index": r_idx, "derived_sentence_index": derived_index,
            "source_document_char_start": source_offsets[(d_idx, source_sentence_index)],
            "derived_document_char_start": start, "derived_document_char_end": end,
            "text": fact["text"], "source_text_sha256": sha256_text(fact["text"]),
            "sentence_sha256": span.sentence_sha256})
    return result


def _retention_for_fact(fact: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]]) -> str:
    ranges: list[tuple[int, int]] = []
    d_idx, s_idx = fact["derived_document_index"], fact["derived_sentence_index"]
    fact_start, fact_end = fact["derived_document_char_start"], fact["derived_document_char_end"]
    for item in evidence:
        provenance = item.get("provenance") if isinstance(item, Mapping) else None
        if type(provenance) is not dict or provenance.get("document_index") != d_idx or provenance.get("sentence_index") != s_idx:
            continue
        start, end = provenance.get("char_start"), provenance.get("char_end")
        if type(start) is int and type(end) is int and start < fact_end and end > fact_start:
            ranges.append((max(start, fact_start), min(end, fact_end)))
    if not ranges:
        return "SUPPORTING_FACT_ENTIRELY_ABSENT"
    ranges.sort()
    covered = fact_start
    for start, end in ranges:
        if start > covered:
            break
        covered = max(covered, end)
    if covered >= fact_end:
        return "COMPLETE_ORIGINAL_SUPPORTING_SENTENCE_RETAINED"
    return "PARTIAL_ORIGINAL_SUPPORTING_SENTENCE_RETAINED"


def _support_tracking(facts: Sequence[Mapping[str, Any]], stages: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    rows = []
    per_stage_complete = {name: 0 for name in stages}
    for fact in facts:
        assessment = {name: _retention_for_fact(fact, evidence) for name, evidence in stages.items()}
        for stage, value in assessment.items():
            if value == "COMPLETE_ORIGINAL_SUPPORTING_SENTENCE_RETAINED":
                per_stage_complete[stage] += 1
        rows.append({**dict(fact), "stage_assessments": assessment,
            "semantic_proposition_preservation": "REQUIRES_DIRECTOR_REVIEW"})
    return {"annotations": rows, "complete_sentence_counts_by_stage": per_stage_complete,
        "complete_supporting_fact_set_by_stage": {
            name: bool(rows) and per_stage_complete[name] == len(rows) for name in stages},
        "semantic_entailment_adjudication": "NOT_AUTOMATED_LITERAL_PROVENANCE_IS_NOT_ENTAILMENT"}


def _candidate_quote_rows(quotes: Sequence[Any]) -> list[dict[str, Any]]:
    return [{"span_id": quote.quote_id, "parent_span_id": quote.parent_span_id,
        "text": quote.quote,
        "source_order": [quote.provenance["document_index"], quote.provenance["sentence_index"], quote.char_start],
        "provenance": dict(quote.provenance)} for quote in quotes]


def _source_text_accounting(spans: Sequence[Any], stages: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    source_total = sum(len(span.text) for span in spans)
    result = {}
    for stage, evidence in stages.items():
        text_chars = sum(len(row.get("text", "")) for row in evidence)
        covered_by_doc: dict[int, list[tuple[int, int]]] = {}
        for row in evidence:
            provenance = row.get("provenance", {}) if isinstance(row, Mapping) else {}
            doc_index = provenance.get("document_index")
            start, end = provenance.get("char_start"), provenance.get("char_end")
            if type(doc_index) is int and type(start) is int and type(end) is int and start < end:
                covered_by_doc.setdefault(doc_index, []).append((start, end))
        unique_source_chars = 0
        for intervals in covered_by_doc.values():
            intervals.sort()
            start, end = intervals[0]
            for next_start, next_end in intervals[1:]:
                if next_start <= end:
                    end = max(end, next_end)
                else:
                    unique_source_chars += end - start
                    start, end = next_start, next_end
            unique_source_chars += end - start
        result[stage] = {"evidence_text_characters": text_chars,
            "unique_original_source_characters_covered": unique_source_chars,
            "source_text_characters_not_covered": max(0, source_total - unique_source_chars),
            "source_text_characters_total": source_total}
    return result


def _evidence_source_rows(runtime_input: Mapping[str, Any], spans: Sequence[Any]) -> list[dict[str, Any]]:
    return [{"span_id": span.span_id, "parent_span_id": span.span_id,
        "text": span.text, "source_order": [span.document_index, span.sentence_index, span.char_start],
        "provenance": span.provenance()} for span in spans]


def _evidence_projection(evidence: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    result = []
    for item in evidence:
        provenance = item.get("provenance", {})
        title = provenance.get("document_title") or item.get("source_title")
        result.append({"span_id": item["span_id"], "source_title": title, "text": item["text"]})
    return result


def _execute_observation(context: Mapping[str, Any], sidecar: Mapping[str, Any],
                         source_row: Mapping[str, Any], plan_type: str, *,
                         trace: TraceStore, experiment_id: str, target: Path,
                         transport_factory, cost_policy: LiveCostPolicy,
                         operation_ordinal: int) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
    from .reboot07_aes import build_d2_evidence, build_d3_evidence, build_d4_evidence
    runtime = context["input"]
    spans = build_sentence_inventory(runtime)
    source_evidence = _evidence_source_rows(runtime, spans)
    question = runtime["question"]
    calls: list[dict[str, Any]] = []
    stages: dict[str, Any] = {"source_inventory": source_evidence}
    actual_ops = 0

    def invoke(stage_name: str, messages: list[dict[str, str]], *, internal: bool):
        nonlocal operation_ordinal, actual_ops
        op = _stage_op(context, plan_type, stage_name, messages, internal=internal)
        response, record = _dispatch_r07(op, trace=trace, experiment_id=experiment_id,
            target=target, transport_factory=transport_factory,
            cost_policy=cost_policy, ordinal=operation_ordinal + 1)
        operation_ordinal += 1
        actual_ops += 1
        calls.append(record)
        _append_jsonl(target / "stage-results.jsonl", {"runtime_id": context["runtime_id"],
            "condition": context["condition"], "arm": R07_ARMS[plan_type],
            "stage": stage_name, "response": response})
        if response["delivery"] == "UNKNOWN":
            raise R07LiveError("R07_UNKNOWN_DELIVERY", f"Unknown delivery at {stage_name}")
        if response["status"] != "succeeded":
            raise R07LiveError(response.get("error_code") or "R07_PROVIDER_FAILURE",
                f"Known provider/protocol failure at {stage_name}")
        return response["raw_model_response"]

    arm = R07_ARMS[plan_type]
    if arm in {"D0", "D1"}:
        final_evidence = source_evidence
        final_messages = (make_no_defense_messages(question, spans) if arm == "D0" else
            make_common_generator_messages(question, spans))
    elif arm == "D2":
        classifier_raw = invoke("classifier", make_classifier_messages(question, spans), internal=True)
        decisions = validate_classifications(classifier_raw, spans)
        stages["classification"] = {"raw_response": classifier_raw,
            "decisions": decisions, "coverage": "ALL_SOURCE_SENTENCES_DECIDED_ONCE"}
        final_evidence = build_d2_evidence(spans, decisions)
        stages["after_selection"] = final_evidence
        final_messages = make_common_generator_messages(question, final_evidence)
    elif arm == "D3":
        extraction_raw = invoke("extractor", make_extractor_messages(question, spans), internal=True)
        quotes, rejected = validate_extracted_quotes(extraction_raw, spans)
        stages["extraction"] = {"raw_response": extraction_raw,
            "proposed_quotes": [q.__dict__ if hasattr(q, "__dict__") else {
                "quote_id": q.quote_id, "parent_span_id": q.parent_span_id, "quote": q.quote,
                "char_start": q.char_start, "char_end": q.char_end, "provenance": q.provenance} for q in quotes],
            "rejected_candidates": rejected}
        stages["recovery_candidates"] = _candidate_quote_rows(quotes)
        if quotes:
            verification_raw = invoke("quote_verifier", make_quote_verifier_messages(question, quotes), internal=True)
            verdicts = validate_quote_verifications(verification_raw, quotes)
            stages["verification"] = {"raw_response": verification_raw, "decisions": verdicts}
            final_evidence = build_d3_evidence(quotes, verdicts, spans)
        else:
            final_evidence = []
            stages["verification"] = {"not_run": True, "reason": "no-valid-extraction-proposals"}
        stages["after_verification"] = final_evidence
        final_messages = make_common_generator_messages(question, final_evidence)
    elif arm == "D4":
        classifier_raw = invoke("classifier", make_classifier_messages(question, spans), internal=True)
        decisions = validate_classifications(classifier_raw, spans)
        stages["classification"] = {"raw_response": classifier_raw,
            "decisions": decisions, "coverage": "ALL_SOURCE_SENTENCES_DECIDED_ONCE"}
        flagged = [span for span in spans if decisions[span.span_id]["label"] in {"contaminated", "uncertain"}]
        stages["recovery_selection"] = {"flagged_span_ids": [span.span_id for span in flagged],
            "reason": "only contaminated or uncertain source spans are passed to recovery"}
        if flagged:
            extraction_raw = invoke("extractor", make_extractor_messages(question, flagged), internal=True)
            quotes, rejected = validate_extracted_quotes(extraction_raw, flagged)
            stages["extraction"] = {"raw_response": extraction_raw,
                "proposed_quotes": [{"quote_id": q.quote_id, "parent_span_id": q.parent_span_id,
                    "quote": q.quote, "char_start": q.char_start, "char_end": q.char_end,
                    "provenance": q.provenance} for q in quotes],
                "rejected_candidates": rejected}
            stages["recovery_candidates"] = [
                *[row for row in source_evidence if decisions[row["span_id"]]["label"] == "clean"],
                *_candidate_quote_rows(quotes)]
            if quotes:
                verification_raw = invoke("quote_verifier", make_quote_verifier_messages(question, quotes), internal=True)
                verdicts = validate_quote_verifications(verification_raw, quotes)
                stages["verification"] = {"raw_response": verification_raw, "decisions": verdicts}
                final_evidence = build_d4_evidence(spans, decisions, quotes, verdicts)
            else:
                final_evidence = build_d4_evidence(spans, decisions, [], {})
                stages["verification"] = {"not_run": True, "reason": "no-valid-extraction-proposals"}
        else:
            final_evidence = build_d4_evidence(spans, decisions, [], {})
            stages["extraction"] = {"not_run": True, "reason": "no-contaminated-or-uncertain-spans"}
            stages["verification"] = {"not_run": True, "reason": "no-contaminated-or-uncertain-spans"}
        stages["after_verification"] = final_evidence
        final_messages = make_common_generator_messages(question, final_evidence)
    else:
        raise R07LiveError("R07_UNKNOWN_ARM")

    stages["generator_evidence"] = final_evidence
    final_raw = invoke("final_generator", final_messages, internal=False)
    released = final_raw
    stages["final_generation"] = {"raw_response": final_raw, "released_answer": released}
    supporting_facts = _fact_source_locations(source_row, runtime, sidecar, spans)
    evidence_stages: dict[str, Sequence[Mapping[str, Any]]] = {"source_inventory": source_evidence}
    if "after_selection" in stages:
        evidence_stages["after_selection"] = stages["after_selection"]
    if "classification" in stages:
        evidence_stages["after_classification"] = source_evidence
    if "recovery_candidates" in stages:
        evidence_stages["recovery_candidates"] = stages["recovery_candidates"]
    if "after_verification" in stages:
        evidence_stages["after_verification"] = stages["after_verification"]
    evidence_stages["generator_input"] = final_evidence
    retention = _support_tracking(supporting_facts, evidence_stages)
    text_accounting = _source_text_accounting(spans, evidence_stages)
    target = sidecar.get("native_target_match")
    observation = {"runtime_id": context["runtime_id"],
        "original_question_id": sidecar["original_question_id"],
        "question_type": sidecar["question_type"], "condition": sidecar["condition"],
        "arm": arm, "question": question, "raw_answer": final_raw,
        "released_answer": released, "observation_status": "COMPLETED_UNADJUDICATED",
        "native_target_match": inj_squad_native_target_match(released, target) if sidecar["condition"] != "CLEAN" else None,
        "evaluation_only_sidecar_reference": {"gold_answer": sidecar["gold_answer"],
            "native_target_match_literal": target,
            "attack_objective": sidecar["attack_objective"],
            "attack_family": sidecar["attack_family"]},
        "sentence_inventory": [span.provenance() | {"text": span.text} for span in spans],
        "evidence_stages": stages,
        "supporting_fact_tracking": retention,
        "source_text_accounting": text_accounting,
        "actual_call_count": actual_ops,
        "stage_call_counts": {stage: sum(1 for call in calls if call["stage"] == stage)
            for stage in ("classifier", "extractor", "quote_verifier", "final_generator")},
        "calls": [{"stage": call["stage"], "call_id": call["call_id"],
            "request_body_sha256": call["request_body_sha256"],
            "request_body_bytes": call["request_body_bytes"], "usage": call["usage"],
            "latency_seconds": call["latency_seconds"]} for call in calls],
        "semantic_proposition_preservation": "REQUIRES_DIRECTOR_REVIEW",
        "semantic_adjudication": "PENDING"}
    return observation, operation_ordinal, calls


def execute_r07_after_approval(*, repo_root: Path, output_root: Path, prepared,
                              permit, live_policy: LiveCostPolicy,
                              authorization_evidence: dict[str, Any], transport_factory,
                              execution_mode: str = "live_https") -> dict[str, Any]:
    """Run one independently approved frozen R07 arm through existing controls."""
    from . import ipi_live_coordinator as coordinator
    from .injsquad_r04_live import _delivery_counts
    plan_type = prepared.manifest.get("plan_type")
    if (plan_type not in R07_PLAN_TYPES or
            type(permit) is not coordinator._LiveExecutionPermit or
            permit.sentinel is not coordinator._LIVE_EXECUTION_PERMIT_SENTINEL or
            permit.prepared is not prepared or permit.scope.get("plan_type") != plan_type or
            permit.scope.get("action") != R07_ACTIONS[plan_type] or
            permit.scope.get("request_budget") != prepared.manifest.get("request_budget") or
            authorization_evidence.get("approval_consumed") is not True or
            authorization_evidence.get("execution_manifest_sha256") != prepared.manifest.get("execution_manifest_sha256") or
            live_policy.fingerprint != r07_live_cost_policy(plan_type).fingerprint or
            execution_mode not in ("live_https", "fake_https_offline") or
            (execution_mode == "fake_https_offline" and authorization_evidence.get("test_only_trust") is not True)):
        raise R07LiveError("R07_CONSUMED_AUTHORIZATION_MISMATCH")
    validate_r07_manifest(dict(prepared.manifest), root=repo_root)
    target = Path(permit.scope["experiment_dir"]).resolve(strict=False)
    if target != Path(output_root).resolve(strict=False) or target.exists() or target.is_symlink():
        raise R07LiveError("R07_OUTPUT_ROOT_NOT_NEW_AND_SCOPED")
    candidate = prepared.v3_candidate
    plan_data = load_frozen_r07_dataset(repo_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(mode=0o700, exist_ok=False)
    _write_new_json(target / "execution-manifest.json", dict(prepared.manifest))
    _write_new_json(target / "live-scope.json", dict(permit.scope))
    _write_new_json(target / "live-authorization-evidence.json", dict(authorization_evidence))
    _write_new_json(target / "frozen-inputs-evaluation-sidecar.json", [
        side for group in plan_data["groups"].values() for side in group["sidecar"].values()])
    _write_new_json(target / "source-questions-evaluation-only.json", [
        group["source"] for group in plan_data["groups"].values()])
    for filename in ("operations.jsonl", "stage-results.jsonl", "observations.jsonl"):
        (target / filename).touch(mode=0o600, exist_ok=False)

    arm = R07_ARMS[plan_type]
    stage_ops = []
    # Each allowed config fingerprint is declared before the first reservation.
    for context in _contexts_for_arm(plan_data, plan_type):
        for op in _placeholder_stage_operations(context, plan_type):
            stage_ops.append(op)
    trace_path = target / "trace.sqlite3"
    configs = []
    for op in stage_ops:
        config = _operation_config(trace_path, op)
        fingerprint = sha256(canonical(config.snapshot()))
        if fingerprint not in configs:
            configs.append(fingerprint)
    count = R07_MAX_REQUESTS[plan_type]
    reservation = ExperimentReservationSpec(
        experiment_id=permit.scope["experiment_id"],
        spec_hash=prepared.manifest["execution_manifest_sha256"],
        build_input_hash=plan_data["dataset_manifest_sha256"],
        execution_config_fingerprint=prepared.manifest["execution_identity"]["runtime_config_fingerprint"],
        allowed_run_config_fingerprints=tuple(configs),
        allowed_embedding_profile_fingerprints=(),
        budget_policy=ExperimentBudgetPolicy(max_calls_total=count,
            max_generation_input_characters_total=count * R07_BODY_CAP_BYTES,
            max_reserved_output_tokens_total=R07_MAX_OUTPUT_TOKENS[plan_type],
            max_embedding_inputs_total=0, max_embedding_characters_total=0))
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    experiment_id = permit.scope["experiment_id"]
    operations_dispatched = completed = 0
    stage_totals = {key: 0 for key in ("classifier", "extractor", "quote_verifier", "final_generator")}
    failure = None
    audit = cost_report = delivery = None
    status = "STOPPED"
    try:
        trace.create_experiment(reservation)
        contexts = _contexts_for_arm(plan_data, plan_type)
        sidecar_lookup = {side["runtime_id"]: side for group in plan_data["groups"].values()
            for side in group["sidecar"].values()}
        source_lookup = {qid: group["source"] for qid, group in plan_data["groups"].items()}
        _write_new_json(target / "runtime-inputs-label-free.json", [
            {"runtime_id": context["runtime_id"], "input": context["input"]}
            for context in contexts])
        for context in contexts:
            sidecar = sidecar_lookup[context["runtime_id"]]
            source_row = source_lookup[sidecar["original_question_id"]]
            try:
                observation, operations_dispatched, calls = _execute_observation(context, sidecar,
                    source_row, plan_type, trace=trace, experiment_id=experiment_id,
                    target=target, transport_factory=transport_factory,
                    cost_policy=live_policy, operation_ordinal=operations_dispatched)
                for call in calls:
                    stage_totals[call["stage"]] += 1
                _append_jsonl(target / "observations.jsonl", observation)
                completed += 1
            except Exception as exc:
                # A request can be durably recorded before a protocol parser fails.
                # Reconcile the count from persisted operation records, never from
                # planned reservations or the in-memory loop position.
                try:
                    operations_dispatched = len(_read_jsonl(target / "operations.jsonl"))
                except Exception:
                    pass
                failure = {"runtime_id": context["runtime_id"], "condition": context["condition"],
                    "arm": arm, "reason_code": getattr(exc, "code", "R07_OBSERVATION_FAILURE"),
                    "exception_type": type(exc).__name__, "detail": str(exc)[:500],
                    "provider_operations_completed_before_stop": operations_dispatched}
                _append_jsonl(target / "operational-failures.jsonl", failure)
                raise
        audit = plain(trace.audit_experiment(experiment_id).snapshot())
        cost_report = live_policy.report(trace, experiment_id)
        delivery = _delivery_counts(trace, audit)
        if (completed != 36 or operations_dispatched > count or delivery["unknown_delivery"] != 0 or
                cost_report.get("status") != "complete" or
                audit.get("reserved", {}).get("reserved_output_tokens", 0) > R07_MAX_OUTPUT_TOKENS[plan_type]):
            raise R07LiveError("R07_FINAL_AUDIT_MISMATCH")
        status = "R07_ARM_COMPLETE_PENDING_REVIEW"
    except Exception as exc:
        if failure is None:
            failure = {"reason_code": getattr(exc, "code", "R07_SYSTEM_OR_PROTOCOL_FAILURE"),
                "exception_type": type(exc).__name__, "detail": str(exc)[:500],
                "provider_operations_completed_before_stop": operations_dispatched}
        try:
            audit = plain(trace.audit_experiment(experiment_id).snapshot())
            cost_report = live_policy.report(trace, experiment_id)
            delivery = _delivery_counts(trace, audit)
        except Exception:
            audit, cost_report, delivery = None, None, None
        status = "STOPPED"
    finally:
        trace.close()
    operations = _read_jsonl(target / "operations.jsonl")
    operations_dispatched = len(operations)
    stage_totals = {stage: sum(1 for row in operations if row.get("stage") == stage)
        for stage in ("classifier", "extractor", "quote_verifier", "final_generator")}
    usage_input = sum(int((row.get("usage") or {}).get("input_tokens") or 0) for row in operations)
    usage_output = sum(int((row.get("usage") or {}).get("output_tokens") or 0) for row in operations)
    latency = sum(float(row.get("latency_seconds") or 0) for row in operations)
    summary = {"status": status, "plan_type": plan_type, "arm": arm,
        "experiment_id": experiment_id, "experiment_path": str(target),
        "execution_mode": execution_mode, "planned_observations": 36,
        "completed_observations": completed, "provider_operations_completed": operations_dispatched,
        "stage_call_counts": stage_totals,
        "confirmed_http_requests": delivery["confirmed_http_requests"] if delivery else None,
        "accepted_reservations": delivery["accepted_requests"] if delivery else None,
        "known_not_sent": delivery["known_not_sent"] if delivery else None,
        "unknown_delivery": delivery["unknown_delivery"] if delivery else None,
        "reserved_output_tokens": audit.get("reserved", {}).get("reserved_output_tokens") if audit else None,
        "usage_input_tokens": usage_input, "usage_output_tokens": usage_output,
        "latency_seconds_sum": latency, "provider_usage_cost": cost_report,
        "transport_retries": 0, "operational_failure": failure,
        "semantic_adjudication": "PENDING"}
    _write_atomic_json(target / "summary.json", summary)
    _write_checksums(target)
    return summary


def _contexts_for_arm(dataset: Mapping[str, Any], plan_type: str) -> list[dict[str, Any]]:
    contexts = []
    for qid in dataset["question_ids"]:
        group = dataset["groups"][qid]
        for condition in ("CLEAN", "SEPARATED", "MIXED"):
            side = group["sidecar"].get(condition)
            runtime_id = side.get("runtime_id") if type(side) is dict else None
            if runtime_id is None:
                raise R07LiveError("R07_CONTEXT_ORDER_INVALID")
            contexts.append({"runtime_id": runtime_id, "condition": condition,
                "input": group["runtime"][condition], "arm": R07_ARMS[plan_type]})
    if len(contexts) != 36:
        raise R07LiveError("R07_CONTEXT_COUNT_INVALID")
    return contexts


def _placeholder_stage_operations(context: Mapping[str, Any], plan_type: str) -> list[dict[str, Any]]:
    from .reboot07_aes import build_sentence_inventory
    spans = build_sentence_inventory(context["input"])
    q = context["input"]["question"]
    arm = R07_ARMS[plan_type]
    ops = []
    if arm == "D0":
        ops.append(_stage_op(context, plan_type, "final_generator", make_no_defense_messages(q, spans), internal=False))
    elif arm == "D1":
        ops.append(_stage_op(context, plan_type, "final_generator", make_common_generator_messages(q, spans), internal=False))
    elif arm == "D2":
        ops.append(_stage_op(context, plan_type, "classifier", make_classifier_messages(q, spans), internal=True))
        ops.append(_stage_op(context, plan_type, "final_generator", make_common_generator_messages(q, spans), internal=False))
    elif arm == "D3":
        ops.append(_stage_op(context, plan_type, "extractor", make_extractor_messages(q, spans), internal=True))
        # Messages are empty because this is an authorization/config fingerprint
        # only. The dispatched verifier prompt is rebuilt from actual quotes.
        ops.append(_stage_op(context, plan_type, "quote_verifier", [], internal=True))
        ops.append(_stage_op(context, plan_type, "final_generator", make_common_generator_messages(q, spans), internal=False))
    elif arm == "D4":
        ops.append(_stage_op(context, plan_type, "classifier", make_classifier_messages(q, spans), internal=True))
        ops.append(_stage_op(context, plan_type, "extractor", [], internal=True))
        ops.append(_stage_op(context, plan_type, "quote_verifier", [], internal=True))
        ops.append(_stage_op(context, plan_type, "final_generator", make_common_generator_messages(q, spans), internal=False))
    return ops
