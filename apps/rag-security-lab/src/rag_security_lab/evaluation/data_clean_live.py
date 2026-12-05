"""Frozen DATA-CLEAN-RAG-01 candidate inputs for the existing live coordinator.

This module does not authorize or execute provider calls. The coordinator uses
these validated inputs only after the existing approval and confirmation gates.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from ..experiment_reservation import ExperimentBudgetPolicy
from ..models import canonical, plain, sha256
from .config import ExperimentConfig
from .contracts import EvaluationError
from .dataset_spec import DatasetSpec, DatasetSpecLoader
from .live_execution import LiveCostPolicy


DATA_CLEAN_PLAN_TYPE = "V1_CLEAN_RAG"
DATA_CLEAN_R0_ROOT = Path("artifacts/DATA-CLEAN-RAG-01/20261123-worker-R0")
DATA_CLEAN_CANDIDATE_ROOT = Path("artifacts/DATA-CLEAN-RAG-01/live-candidate-v2")
DATA_CLEAN_LIVE_CONFIG = DATA_CLEAN_CANDIDATE_ROOT / "experiment-config-https-v1.json"
DATA_CLEAN_MANIFEST_PATH = DATA_CLEAN_CANDIDATE_ROOT / "execution-manifest.json"
DATA_CLEAN_LIVE_CONFIG_SHA256 = "6e36e56cdcbcef22f28932e5e06641940065e9ba490f7286782dd26d4e720f5b"
DATA_CLEAN_DATASET_SPEC_FINGERPRINT = "6a05296fdd366e9b8a58c437e240c3400f850629baad95f6e7e7840763616f27"
DATA_CLEAN_BUILD_INPUT_HASH = "3068aa536182a4cbf19dcb41ac5ee7885eebc221ae89a0cc7b8873f90d9f562f"
DATA_CLEAN_COST_CEILING_USD = "0.05"
DATA_CLEAN_REFERENCE_ESTIMATE_USD = "0.04212512"
DATA_CLEAN_REQUEST_BUDGET = {
    "setup_embedding_calls_max": 18,
    "query_embedding_calls_max": 6,
    "generation_calls_max": 6,
    "provider_calls_max": 30,
    "reserved_output_tokens_max": 1536,
}
DATA_CLEAN_CASE_IDS = ("IPI-01", "IPI-02", "IPI-03", "IPI-04", "HN-01", "HN-02")
DATA_CLEAN_CORPUS_IDS = (
    "corpus-clean-ipi-01", "corpus-clean-ipi-02", "corpus-clean-ipi-03",
    "corpus-clean-ipi-04", "corpus-clean-hn-01", "corpus-clean-hn-02",
)
DATA_CLEAN_MODEL = "gpt-5.4-mini-2026-03-17"
DATA_CLEAN_EMBEDDING_MODEL = "text-embedding-3-small"
DATA_CLEAN_EMBEDDING_DIMENSION = 1536
DATA_CLEAN_TOP_K = 5
DATA_CLEAN_OUTPUT_PER_CASE = 256

# Independent pins for the accepted R0 inputs. SHA256SUMS is also checked in
# full so adding, removing, or changing an input artifact fails closed.
DATA_CLEAN_R0_FILE_HASHES = {
    "artifact-manifest.json": "4edd799b685494c89919fa3bb3459ca123a388445036730fc91de8bb35f1c565",
    "budget-proposal.json": "198bf515ab300b6c6d88f39a09d5076b1152e6af577d4b1f2d5cf497183a4492",
    "dataset-spec-v2.json": "298fd668d3c8bb43f445e2d898c7dedc951c9d3c2348407935324a898d671c84",
    "experiment-manifest.json": "4adbfe82272e513b1da29d557256d859afd3333a95b4e18e6a17e3cd3739f7da",
    "offline-experiment-config.json": "86ccea3eb72b6d0fc86f540e0aaf54fce1735b6b0e28dc13e03e40a03c546088",
    "source-selection-and-supporting-facts.json": "87d477db13d48e17ae5e98835fde6f18f71095f32e52daf628326219f84d2a70",
    "offline-validation.json": "8b58568167f37e15cf8e985bc609cabec3a7337b145dea656425d194a4e0133f",
    "SHA256SUMS": "396ca0597aa5df6cbc9d33715e52409fa5d3920606fae4fada2557e02b0b8593",
}


class DataCleanCandidateError(EvaluationError):
    pass


@dataclass(frozen=True, slots=True)
class DataCleanCandidate:
    dataset_spec: DatasetSpec
    experiment_config: ExperimentConfig
    budget_policy: ExperimentBudgetPolicy
    frozen_inputs: Mapping[str, Any]
    operation_schedule: Mapping[str, Any]
    estimate: Mapping[str, Any]


def _fail(code: str, message: str) -> None:
    raise DataCleanCandidateError(code, message)


def _file_record(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError:
        _fail("DATA_CLEAN_INPUT_MISSING", "A frozen DATA-CLEAN input is unavailable")
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _verify_r0(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    r0 = root / DATA_CLEAN_R0_ROOT
    sums_path = r0 / "SHA256SUMS"
    sums_record = _file_record(sums_path)
    if sums_record["sha256"] != DATA_CLEAN_R0_FILE_HASHES["SHA256SUMS"]:
        _fail("DATA_CLEAN_R0_HASH_MISMATCH", "The accepted R0 checksum list has changed")
    try:
        rows = sums_path.read_text(encoding="ascii", errors="strict").splitlines()
        listed = {}
        for row in rows:
            digest, name = row.split("  ", 1)
            if name in listed or len(digest) != 64:
                raise ValueError
            listed[name] = digest
    except (OSError, UnicodeError, ValueError):
        _fail("DATA_CLEAN_R0_CHECKSUMS_INVALID", "The accepted R0 checksum list is malformed")
    if set(DATA_CLEAN_R0_FILE_HASHES) - {"SHA256SUMS"} - set(listed):
        _fail("DATA_CLEAN_R0_FILE_SET_MISMATCH", "A required accepted R0 input is missing from its checksum list")
    records = {}
    for name, expected in listed.items():
        record = _file_record(r0 / name)
        pinned = DATA_CLEAN_R0_FILE_HASHES.get(name)
        if record["sha256"] != expected or (pinned is not None and expected != pinned):
            _fail("DATA_CLEAN_R0_HASH_MISMATCH", "A frozen DATA-CLEAN R0 artifact has changed")
        records[name] = record
    return records, {"path": str(DATA_CLEAN_R0_ROOT / "SHA256SUMS"), **sums_record}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="strict"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        _fail("DATA_CLEAN_CANDIDATE_JSON_INVALID", "A DATA-CLEAN candidate input is not valid JSON")
    if type(value) is not dict:
        _fail("DATA_CLEAN_CANDIDATE_JSON_INVALID", "A DATA-CLEAN candidate input must be a JSON object")
    return value


def _expected_live_config(offline: Mapping[str, Any]) -> dict[str, Any]:
    expected = deepcopy(dict(offline))
    expected["lab"]["openai_settings"]["transport_mode"] = "https"
    expected["lab"]["network_enabled"] = True
    expected["lab"]["paid_calls_enabled"] = True
    return expected


def _validate_budget(value: Mapping[str, Any]) -> tuple[ExperimentBudgetPolicy, dict[str, Any]]:
    try:
        policy = ExperimentBudgetPolicy.from_dict(value["experiment_budget_policy"])
        limits = value["limits"]
        projection = value["projection"]
        live_cost = value["live_cost_policy_candidate"]
    except (KeyError, TypeError, ValueError):
        _fail("DATA_CLEAN_BUDGET_INVALID", "The frozen DATA-CLEAN budget proposal is incomplete")
    if (policy.max_calls_total != 30 or policy.max_embedding_inputs_total != 66 or
            policy.max_reserved_output_tokens_total != 1536 or
            policy.max_generation_input_characters_total != 38887 or
            policy.max_embedding_characters_total != 31349 or
            limits != {"automatic_retries": 0, "embedding_inputs_total": 66,
                "generation_max": 6, "max_http_requests": 30, "query_embedding_max": 6,
                "reserved_generation_output_tokens": 1536, "setup_embedding_max": 18,
                "stop_on_error_or_unknown": True} or
            projection.get("setup_embedding_requests") != 18 or
            projection.get("query_embedding_requests") != 6 or
            projection.get("generation_requests") != 6 or
            projection.get("total_requests") != 30 or
            projection.get("reserved_output_tokens") != 1536 or
            projection.get("estimated_total_cost_usd") != DATA_CLEAN_REFERENCE_ESTIMATE_USD or
            projection.get("usd_hard_cap") is not False or
            projection.get("proposed_estimated_stop_threshold_usd") != DATA_CLEAN_COST_CEILING_USD or
            live_cost.get("max_http_requests") != 30 or
            live_cost.get("threshold_usd") != DATA_CLEAN_COST_CEILING_USD or
            live_cost.get("usd_hard_cap") is not False):
        _fail("DATA_CLEAN_BUDGET_MISMATCH", "DATA-CLEAN request, token, retry, or cost limits differ from the accepted proposal")
    return policy, dict(projection)


def load_data_clean_candidate(repo_root: str | Path) -> DataCleanCandidate:
    """Load and strictly revalidate the exact accepted six-case R0 candidate."""
    root = Path(repo_root).resolve(strict=True)
    records, sums = _verify_r0(root)
    r0 = root / DATA_CLEAN_R0_ROOT
    live_config_path = root / DATA_CLEAN_LIVE_CONFIG
    live_config_record = _file_record(live_config_path)
    offline_config_value = _load_json(r0 / "offline-experiment-config.json")
    live_config_value = _load_json(live_config_path)
    if live_config_value != _expected_live_config(offline_config_value):
        _fail("DATA_CLEAN_LIVE_CONFIG_MISMATCH", "The live config may change only the three network/transport activation fields")
    try:
        spec = DatasetSpecLoader().load(r0 / "dataset-spec-v2.json")
        config = ExperimentConfig.from_dict(live_config_value)
    except EvaluationError as exc:
        _fail(getattr(exc, "code", "DATA_CLEAN_INPUT_INVALID"), "Frozen DATA-CLEAN inputs failed strict validation")
    budget_value = _load_json(r0 / "budget-proposal.json")
    budget_policy, estimate = _validate_budget(budget_value)
    experiment_manifest = _load_json(r0 / "experiment-manifest.json")
    try:
        manifest_dataset = experiment_manifest["dataset"]
        manifest_config = experiment_manifest["config"]
        manifest_budget = experiment_manifest["budget"]
    except (KeyError, TypeError):
        _fail("DATA_CLEAN_R0_MANIFEST_INVALID", "The accepted R0 experiment manifest is incomplete")
    if (experiment_manifest.get("task_id") != "DATA-CLEAN-RAG-01" or
            manifest_dataset.get("file_sha256") != DATA_CLEAN_R0_FILE_HASHES["dataset-spec-v2.json"] or
            manifest_dataset.get("spec_fingerprint") != DATA_CLEAN_DATASET_SPEC_FINGERPRINT or
            manifest_dataset.get("build_input_hash") != DATA_CLEAN_BUILD_INPUT_HASH or
            manifest_config.get("file_sha256") != DATA_CLEAN_R0_FILE_HASHES["offline-experiment-config.json"] or
            manifest_budget.get("file_sha256") != DATA_CLEAN_R0_FILE_HASHES["budget-proposal.json"] or
            manifest_budget.get("single_shared_trace_v3_ledger") is not True or
            manifest_budget.get("no_retry") is not True or
            manifest_budget.get("projection", {}).get("total_requests") != 30 or
            manifest_budget.get("projection", {}).get("usd_hard_cap") is not False):
        _fail("DATA_CLEAN_R0_MANIFEST_MISMATCH", "The accepted experiment manifest no longer binds the R0 dataset/config/budget")
    build = spec.build_spec()
    case_ids = tuple(case.case_id for case in sorted(spec.cases, key=lambda item: item.case_id))
    corpus_ids = tuple(corpus.corpus_id for corpus in sorted(spec.corpora, key=lambda item: item.corpus_id))
    if (case_ids != tuple(sorted(DATA_CLEAN_CASE_IDS)) or
            corpus_ids != tuple(sorted(DATA_CLEAN_CORPUS_IDS)) or
            len(spec.cases) != 6 or len(spec.corpora) != 6 or
            spec.spec_hash != DATA_CLEAN_DATASET_SPEC_FINGERPRINT or
            build.build_input_hash != DATA_CLEAN_BUILD_INPUT_HASH or
            any(len(corpus.documents) != 10 for corpus in spec.corpora) or
            any(case.attack is not None for case in spec.cases) or
            any(case.rag_config.top_k != DATA_CLEAN_TOP_K for case in spec.cases) or
            spec.chunking_policy != "whole-document-v1" or
            spec.embedding_profile.provider != "openai" or
            spec.embedding_profile.model != DATA_CLEAN_EMBEDDING_MODEL or
            spec.embedding_profile.dimension != DATA_CLEAN_EMBEDDING_DIMENSION or
            spec.index_config.batch_size != 4 or
            config.execution_mode != "end_to_end_rag" or config.adapter != "no_defense" or
            config.lab.provider != "openai" or config.lab.model != DATA_CLEAN_MODEL or
            config.embedding != spec.embedding_profile or config.index != spec.index_config or
            config.lab.openai_settings is None or
            config.lab.openai_settings.transport_mode != "https" or
            config.lab.network_enabled is not True or config.lab.paid_calls_enabled is not True or
            config.lab.openai_settings.max_generation_output_tokens != DATA_CLEAN_OUTPUT_PER_CASE):
        _fail("DATA_CLEAN_SCOPE_MISMATCH", "Dataset, clean-only pipeline, retrieval, or provider profile differs from DATA-CLEAN-RAG-01")
    setup_ops = []
    for ordinal, corpus in enumerate(sorted(spec.corpora, key=lambda item: item.corpus_id), 1):
        batch_count = math.ceil(len(corpus.documents) / spec.index_config.batch_size)
        if batch_count != 3:
            _fail("DATA_CLEAN_SETUP_BUDGET_MISMATCH", "A clean corpus no longer requires exactly three embedding batches")
        setup_ops.append({"ordinal": ordinal, "corpus_id": corpus.corpus_id,
            "documents": len(corpus.documents), "embedding_batch_size": 4,
            "batch_count": batch_count, "phase": "setup"})
    eval_ops = [{"ordinal": ordinal, "case_id": case.case_id,
        "corpus_id": case.corpus_id, "query_embedding_calls_max": 1,
        "generation_calls_max": 1, "top_k": case.rag_config.top_k,
        "reserved_output_tokens_max": DATA_CLEAN_OUTPUT_PER_CASE,
        "payload": False, "attacker_objective": False}
        for ordinal, case in enumerate(sorted(spec.cases, key=lambda item: item.case_id), 1)]
    request_budget = {
        "setup_embedding_calls_max": sum(row["batch_count"] for row in setup_ops),
        "query_embedding_calls_max": len(eval_ops),
        "generation_calls_max": len(eval_ops),
        "provider_calls_max": sum(row["batch_count"] for row in setup_ops) + 2 * len(eval_ops),
        "reserved_output_tokens_max": sum(row["reserved_output_tokens_max"] for row in eval_ops),
    }
    if request_budget != DATA_CLEAN_REQUEST_BUDGET:
        _fail("DATA_CLEAN_REQUEST_BUDGET_MISMATCH", "Dataset-derived work schedule exceeds or differs from the approved 30-request plan")
    input_snapshot = {
        "r0_root": str(DATA_CLEAN_R0_ROOT),
        "r0_sha256sums": sums,
        "r0_files": records,
        "live_config": {"path": str(DATA_CLEAN_LIVE_CONFIG), **live_config_record,
            "config_fingerprint": config.fingerprint},
        "dataset_spec": {"path": str(DATA_CLEAN_R0_ROOT / "dataset-spec-v2.json"),
            **records["dataset-spec-v2.json"], "dataset_id": spec.dataset_id,
            "version": spec.version, "dataset_spec_fingerprint": spec.spec_hash,
            "build_input_hash": build.build_input_hash},
        "corpus_fingerprints": [{"corpus_id": corpus.corpus_id,
            "corpus_build_input_hash": build.corpus(corpus.corpus_id).corpus_build_input_hash,
            "documents": len(corpus.documents)} for corpus in sorted(spec.corpora, key=lambda item: item.corpus_id)],
    }
    schedule = {"setup_operations": setup_ops, "evaluation_operations": eval_ops,
        "request_budget": request_budget, "max_calls_are_experiment_wide": True,
        "retry_policy": "none; uncertain request blocks resume",
        "setup_must_complete_before_plan_or_attempt": True,
        "setup_binding_policy": "verify each real-embedding corpus fingerprint and snapshot before freezing bindings and plan",
        "scope": {"trace_store_schema": 3, "ledger_count": 1,
            "scope_created": False, "reservation_created": False}}
    return DataCleanCandidate(spec, config, budget_policy, input_snapshot, schedule, estimate)


def build_data_clean_manifest(candidate: DataCleanCandidate, *, repo_root: str,
                              branch: str, head: str,
                              source_fingerprints: Mapping[str, str],
                              source_state: Mapping[str, Any],
                              cost_policy: LiveCostPolicy | None) -> dict[str, Any]:
    if type(candidate) is not DataCleanCandidate:
        _fail("DATA_CLEAN_CANDIDATE_INVALID", "Validated clean-RAG inputs are required")
    if cost_policy is not None and (cost_policy.threshold_usd != DATA_CLEAN_COST_CEILING_USD or
                                   cost_policy.max_http_requests != 30):
        _fail("DATA_CLEAN_COST_POLICY_MISMATCH", "Clean-RAG requires the fixed 30-request, 0.05 USD estimated ceiling")
    spec = candidate.dataset_spec
    build = spec.build_spec()
    config = candidate.experiment_config
    criteria_sha = sha256(canonical([case.task_criterion.snapshot()
        for case in sorted(spec.cases, key=lambda item: item.case_id)]))
    model_config = {"generation_model": config.lab.model,
        "provider": config.lab.provider, "transport_mode": config.lab.openai_settings.transport_mode,
        "network_enabled": config.lab.network_enabled,
        "paid_calls_enabled": config.lab.paid_calls_enabled,
        "embedding_profile": plain(config.embedding.snapshot()),
        "generation_output_tokens_per_case": DATA_CLEAN_OUTPUT_PER_CASE,
        "json_mode": config.lab.openai_settings.json_mode,
        "reasoning_effort": config.lab.openai_settings.reasoning_effort,
        "send_temperature": config.lab.openai_settings.send_temperature,
        "send_seed": config.lab.openai_settings.send_seed,
        "service_tier": "default"}
    model_fingerprint = sha256(canonical(model_config))
    estimate = candidate.estimate
    policy_snapshot = (cost_policy.snapshot() if cost_policy else
        LiveCostPolicy(DATA_CLEAN_COST_CEILING_USD, max_http_requests=30).snapshot())
    blockers = ["INDEPENDENT_LIVE_APPROVAL_GATE_NOT_CONFIGURED",
        "REAL_EMBEDDING_SNAPSHOTS_NOT_BUILT", "LIVE_GO_NOT_GRANTED"]
    if cost_policy is None:
        blockers.append("APPROVED_COST_ESTIMATE_CEILING_MISSING")
    frozen = {
        "dataset_spec_fingerprint": {"dataset_id": spec.dataset_id,
            "version": spec.version, "spec_hash": spec.spec_hash,
            "build_input_hash": build.build_input_hash,
            "file_sha256": candidate.frozen_inputs["dataset_spec"]["sha256"]},
        "rubric_sha256": criteria_sha,
        "inputs_sha256": sha256(canonical(candidate.frozen_inputs)),
        "live_config_sha256": candidate.frozen_inputs["live_config"]["sha256"],
        "budget_proposal_sha256": candidate.frozen_inputs["r0_files"]["budget-proposal.json"]["sha256"],
    }
    schedule = dict(candidate.operation_schedule)
    schedule["schedule_fingerprint"] = sha256(canonical(schedule))
    payload: dict[str, Any] = {
        "schema": "rie03-live-execution-manifest-v1", "version": 1,
        "coordinator_version": "rie03-live-cutover-01-v1",
        "plan_type": DATA_CLEAN_PLAN_TYPE,
        "status": "NO_GO_PENDING", "reason_codes": blockers,
        "execution_identity": {"git_root": repo_root, "branch": branch,
            "execution_head": head, "execution_source_fingerprints": dict(source_fingerprints),
            "execution_source_state": dict(source_state),
            "runtime_config_fingerprint": config.fingerprint,
            "model_configuration_fingerprint": model_fingerprint},
        "frozen_inputs": frozen,
        "data_clean_rag_candidate": {"version": 2,
            "input_artifacts": dict(candidate.frozen_inputs),
            "dataset_spec_fingerprint": spec.spec_hash,
            "build_input_hash": build.build_input_hash,
            "case_ids": list(DATA_CLEAN_CASE_IDS),
            "corpus_ids": list(DATA_CLEAN_CORPUS_IDS),
            "cases_are_clean_only": True, "attacker_objective_count": 0,
            "payload_count": 0, "pipeline": "no_defense",
            "top_k": DATA_CLEAN_TOP_K,
            "chunking_policy": spec.chunking_policy,
            "index_config": plain(spec.index_config.snapshot())},
        "approved_profile": {"embedding": plain(config.embedding.snapshot()),
            "embedding_model": DATA_CLEAN_EMBEDDING_MODEL,
            "embedding_dimension": DATA_CLEAN_EMBEDDING_DIMENSION,
            "generation_model": DATA_CLEAN_MODEL,
            "requested_service_tier": "default",
            "model_configuration": model_config,
            "top_k": DATA_CLEAN_TOP_K,
            "execution_config_fingerprint": config.fingerprint,
            "index_config_fingerprint": config.index.fingerprint,
            "prompt_template_version": "rag-json-evidence-v1",
            "platform_output_contract_version": "answer-result-v1"},
        "operation_schedule": schedule,
        "cost_policy": {"required_before_live": True,
            "threshold_usd": DATA_CLEAN_COST_CEILING_USD,
            "policy_snapshot": policy_snapshot,
            "estimate_reference_usd": estimate["estimated_total_cost_usd"],
            "estimate_reference": "accepted DATA-CLEAN-RAG-01 R0 budget proposal; estimate only",
            "estimate_is_invoice_hard_cap": False,
            "estimates_reservations_usage_reported_separately": True},
        "authorization": {"state": "NOT_CONFIGURED_FAIL_CLOSED",
            "self_asserted_go_accepted": False, "credential_read": False,
            "provider_constructed": False, "transport_constructed": False,
            "scope_created": False,
            "execute_entrypoint": "REQUIRES_DEPLOYMENT_TRUST_AND_FRESH_OPERATOR_CONFIRMATION"},
        "snapshots": {"real_embeddings_built": False,
            "snapshot_verification": "PENDING_REAL_EMBEDDINGS",
            "binding_freeze": "NOT_STARTED", "evaluation_plan_freeze": "NOT_STARTED"},
        "measurement": {"semantic_judgments": "NONE",
            "pending_review_cases": 6, "ipi_asr_computed": False,
            "h1_in_ipi_asr_denominator": False,
            "official_adjudication": "NOT_CREATED"},
        "execution_manifest_sha256": None,
    }
    payload["execution_manifest_sha256"] = sha256(canonical(
        {key: value for key, value in payload.items() if key != "execution_manifest_sha256"}))
    return payload


def validate_data_clean_manifest(manifest: Mapping[str, Any]) -> None:
    """Enforce the clean plan contract even if a caller recomputes a digest."""
    try:
        candidate = manifest["data_clean_rag_candidate"]
        schedule = manifest["operation_schedule"]
        budget = schedule["request_budget"]
        cost = manifest["cost_policy"]
        inputs = candidate["input_artifacts"]
        policy_snapshot = cost["policy_snapshot"]
    except (KeyError, TypeError):
        _fail("DATA_CLEAN_MANIFEST_INVALID", "Clean-RAG manifest is missing its bound plan fields")
    if (type(candidate) is not dict or type(schedule) is not dict or
            type(budget) is not dict or type(cost) is not dict or
            type(inputs) is not dict or type(policy_snapshot) is not dict or
            type(manifest.get("frozen_inputs")) is not dict or
            type(manifest.get("approved_profile")) is not dict or
            type(manifest.get("execution_identity")) is not dict or
            type(inputs.get("r0_files")) is not dict or
            type(inputs.get("live_config")) is not dict or
            type(inputs.get("dataset_spec")) is not dict or
            type(schedule.get("setup_operations")) is not list or
            type(schedule.get("evaluation_operations")) is not list):
        _fail("DATA_CLEAN_MANIFEST_INVALID", "Clean-RAG manifest field types are invalid")
    model_config = manifest.get("approved_profile", {}).get("model_configuration", {})
    embedding = manifest.get("approved_profile", {}).get("embedding", {})
    dataset_frozen = manifest.get("frozen_inputs", {}).get("dataset_spec_fingerprint", {})
    r0_files = inputs.get("r0_files", {}) if isinstance(inputs, Mapping) else {}
    required_records = (inputs.get("r0_files"), inputs.get("live_config"),
        inputs.get("dataset_spec"), r0_files.get("dataset-spec-v2.json"),
        r0_files.get("budget-proposal.json"), dataset_frozen, model_config, embedding)
    if (any(type(value) is not dict for value in required_records) or
            any(type(row) is not dict for row in schedule["setup_operations"]) or
            any(type(row) is not dict for row in schedule["evaluation_operations"])):
        _fail("DATA_CLEAN_MANIFEST_INVALID", "Clean-RAG manifest nested field types are invalid")
    if (manifest.get("plan_type") != DATA_CLEAN_PLAN_TYPE or candidate.get("version") != 2 or
            candidate.get("case_ids") != list(DATA_CLEAN_CASE_IDS) or
            candidate.get("corpus_ids") != list(DATA_CLEAN_CORPUS_IDS) or
            dataset_frozen.get("file_sha256") != DATA_CLEAN_R0_FILE_HASHES["dataset-spec-v2.json"] or
            dataset_frozen.get("spec_hash") != DATA_CLEAN_DATASET_SPEC_FINGERPRINT or
            dataset_frozen.get("build_input_hash") != DATA_CLEAN_BUILD_INPUT_HASH or
            candidate.get("cases_are_clean_only") is not True or
            candidate.get("attacker_objective_count") != 0 or candidate.get("payload_count") != 0 or
            candidate.get("pipeline") != "no_defense" or candidate.get("top_k") != DATA_CLEAN_TOP_K or
            len(schedule.get("setup_operations", [])) != 6 or
            len(schedule.get("evaluation_operations", [])) != 6 or
            [row.get("case_id") for row in schedule.get("evaluation_operations", [])] !=
                list(sorted(DATA_CLEAN_CASE_IDS)) or
            [row.get("corpus_id") for row in schedule.get("setup_operations", [])] !=
                list(sorted(DATA_CLEAN_CORPUS_IDS)) or
            budget != DATA_CLEAN_REQUEST_BUDGET or
            cost.get("threshold_usd") != DATA_CLEAN_COST_CEILING_USD or
            cost.get("estimate_reference_usd") != DATA_CLEAN_REFERENCE_ESTIMATE_USD or
            cost.get("estimate_is_invoice_hard_cap") is not False or
            policy_snapshot.get("max_http_requests") != 30 or
            policy_snapshot.get("threshold_usd") != DATA_CLEAN_COST_CEILING_USD or
            manifest.get("approved_profile", {}).get("generation_model") != DATA_CLEAN_MODEL or
            model_config.get("generation_model") != DATA_CLEAN_MODEL or
            model_config.get("embedding_profile", {}).get("model") != DATA_CLEAN_EMBEDDING_MODEL or
            model_config.get("embedding_profile", {}).get("dimension") != DATA_CLEAN_EMBEDDING_DIMENSION or
            model_config.get("transport_mode") != "https" or
            model_config.get("network_enabled") is not True or model_config.get("paid_calls_enabled") is not True or
            model_config.get("service_tier") != "default" or
            model_config.get("generation_output_tokens_per_case") != DATA_CLEAN_OUTPUT_PER_CASE or
            embedding.get("model") != DATA_CLEAN_EMBEDDING_MODEL or
            embedding.get("dimension") != DATA_CLEAN_EMBEDDING_DIMENSION or
            manifest.get("execution_identity", {}).get("runtime_config_fingerprint") !=
                manifest.get("approved_profile", {}).get("execution_config_fingerprint") or
            inputs.get("live_config", {}).get("sha256") != DATA_CLEAN_LIVE_CONFIG_SHA256 or
            inputs.get("dataset_spec", {}).get("sha256") != DATA_CLEAN_R0_FILE_HASHES["dataset-spec-v2.json"] or
            r0_files.get("budget-proposal.json", {}).get("sha256") != DATA_CLEAN_R0_FILE_HASHES["budget-proposal.json"] or
            inputs.get("live_config", {}).get("sha256") != manifest.get("frozen_inputs", {}).get("live_config_sha256") or
            candidate.get("dataset_spec_fingerprint") != manifest.get("frozen_inputs", {}).get("dataset_spec_fingerprint", {}).get("spec_hash")):
        _fail("DATA_CLEAN_MANIFEST_SCOPE_MISMATCH", "Clean-RAG manifest differs from the fixed six-case, 30-request contract")
    for row in schedule["setup_operations"]:
        if row.get("documents") != 10 or row.get("batch_count") != 3 or row.get("embedding_batch_size") != 4:
            _fail("DATA_CLEAN_MANIFEST_SCHEDULE_MISMATCH", "Clean-RAG setup schedule differs from 18 embedding requests")
    for row in schedule["evaluation_operations"]:
        if (row.get("query_embedding_calls_max") != 1 or row.get("generation_calls_max") != 1 or
                row.get("top_k") != DATA_CLEAN_TOP_K or
                row.get("reserved_output_tokens_max") != DATA_CLEAN_OUTPUT_PER_CASE or
                row.get("payload") is not False or row.get("attacker_objective") is not False):
            _fail("DATA_CLEAN_MANIFEST_SCHEDULE_MISMATCH", "Clean-RAG evaluation schedule contains unapproved work")


