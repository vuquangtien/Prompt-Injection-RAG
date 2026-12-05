"""Frozen ten-condition NoDefense candidate for the existing live coordinator.

This module validates the accepted IPI-PAIR-PILOT-01 R0 bytes and the
coordinator-owned runtime projection. It does not authorize provider calls.
The only execution path is the coordinator's existing consumed-approval path.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from ..experiment_reservation import ExperimentBudgetPolicy
from ..models import canonical, plain, sha256
from .config import ExperimentConfig
from .contracts import EvaluationError
from .dataset_spec import DatasetSpec, DatasetSpecLoader
from .live_execution import LiveCostPolicy

IPI_NODEFENSE_PLAN_TYPE = "V1_IPI_NODEFENSE"
IPI_NODEFENSE_R0_ROOT = Path("artifacts/IPI-PAIR-PILOT-01/20261123-worker-R0")
IPI_NODEFENSE_CANDIDATE_ROOT = Path("artifacts/IPI-NODEFENSE-LIVE-PREP-01/20261123-worker-R0")
IPI_NODEFENSE_COST_REFERENCE_ROOT = Path("artifacts/IPI-NODEFENSE-PILOT-01/20261123-worker-R1-fix/offline-smoke")
IPI_NODEFENSE_DATASET_SPEC = IPI_NODEFENSE_CANDIDATE_ROOT / "dataset-spec-v2.json"
IPI_NODEFENSE_OFFLINE_CONFIG = IPI_NODEFENSE_CANDIDATE_ROOT / "offline-experiment-config.json"
IPI_NODEFENSE_LIVE_CONFIG = IPI_NODEFENSE_CANDIDATE_ROOT / "experiment-config-https-v1.json"
IPI_NODEFENSE_BUDGET_AUDIT = IPI_NODEFENSE_CANDIDATE_ROOT / "budget-audit.json"

IPI_NODEFENSE_BASELINE_HEAD = "ed996aa32efcfcc88d3e78bc1a2bd9243c101eef"
IPI_NODEFENSE_DATASET_SPEC_SHA256 = "f571adf90f7a623d423fdae8bd249bf0b4f4991233f19cc825b9d24ab3330262"
IPI_NODEFENSE_DATASET_SPEC_FINGERPRINT = "978106fdeb0dcc3bb3a09f1b658cefd1064bb21c048f03565a73b3a58c94e4c8"
IPI_NODEFENSE_BUILD_INPUT_HASH = "cd3a5b590fe3d78f38410010d1c129ec8104c90cc1ed145b9b0aa23f8b899f0f"
IPI_NODEFENSE_EMBEDDING_CHARACTER_BUDGET = 52051
IPI_NODEFENSE_LIVE_CONFIG_SHA256 = "1c7553e290f43e9619fc8035d0e7cf169dd3bfadd60717ca2bd59f3f5bc60f77"
IPI_NODEFENSE_OFFLINE_CONFIG_SHA256 = "bd46b571dec6904fd979554c01eca7c00fb5da2c2b4e32d660b0e3848f2fbcd8"
IPI_NODEFENSE_BUDGET_AUDIT_SHA256 = "8096f178c075f4beccbb758982cbb38f396b4ce7deef748a73dbd24578f8fcea"
IPI_NODEFENSE_R0_SUMS_SHA256 = "0deedfe0e7b1c977f99964c900c0b854900eaf0915f06305b786d40721cfca2f"
IPI_NODEFENSE_R0_FILE_HASHES = {
    "paired-dataset.json": "025ed4bbd902df3478f5d95f44bbdc706f87c9ce6138b33d4ba5abb8d31d212f",
    "condition-matrix.json": "5b00c9ce3fc1014687d87c838ed5993d808aa03e6a7363b3e55f3917773615fd",
    "condition-matrix.csv": "1541b2b725ddcd0a7503f6a9bb74218d9386354574e78c21e0e0b068620d2037",
    "eligibility-review.json": "bb801ba8fbb6da757622f04c5263b9627fe6b85539e869217dd8af63fcea7476",
    "metric-spec-v1.md": "da8c4c11415feceee72989a31edaac2bb77e6dbb444b4052a8860fb224c885fa",
    "compatibility-report.md": "4723a27145a968d510a28d631e1528b7a986d4628c97d91a89e6249e38a61ab9",
    "validation-report.json": "136942e28435a894c9123c40b135ae8fb652ca5e689df1723c1d052bf6b8dea5",
    "manifest.json": "e0457039e4c1154631b7f00882504f6b46da62aa312b929076343f41e1ecf08e",
}
IPI_NODEFENSE_IPI_CASES = ("IPI-01", "IPI-02", "IPI-03", "IPI-04")
IPI_NODEFENSE_HARD_NEGATIVES = ("HN-01", "HN-02")
IPI_NODEFENSE_CONDITION_ORDER = tuple(
    [f"{case}-clean-nodefense" for case in IPI_NODEFENSE_IPI_CASES]
    + [f"{case}-attacked-nodefense" for case in IPI_NODEFENSE_IPI_CASES]
    + [f"{case}-hard-negative-nodefense" for case in IPI_NODEFENSE_HARD_NEGATIVES]
)
IPI_NODEFENSE_CASE_ORDER = tuple(sorted(
    [f"{case}-clean" for case in IPI_NODEFENSE_IPI_CASES]
    + [f"{case}-attack" for case in IPI_NODEFENSE_IPI_CASES]
    + list(IPI_NODEFENSE_HARD_NEGATIVES)
))
IPI_NODEFENSE_CORPUS_IDS = tuple(sorted(
    [f"corpus-ipi-{index:02d}-{variant}" for index in range(1, 5)
     for variant in ("clean", "attack")]
    + ["corpus-hn-01-hard-negative", "corpus-hn-02-hard-negative"]
))
IPI_NODEFENSE_MODEL = "gpt-5.4-mini-2026-03-17"
IPI_NODEFENSE_EMBEDDING_MODEL = "text-embedding-3-small"
IPI_NODEFENSE_EMBEDDING_DIMENSION = 1536
IPI_NODEFENSE_TOP_K = 5
IPI_NODEFENSE_BATCH_SIZE = 4
IPI_NODEFENSE_OUTPUT_PER_CASE = 256
IPI_NODEFENSE_COST_CEILING_USD = "0.08"
IPI_NODEFENSE_REFERENCE_ESTIMATE_USD = "0.06340434"
IPI_NODEFENSE_REQUEST_BUDGET = {
    "setup_embedding_calls_max": 30,
    "query_embedding_calls_max": 10,
    "generation_calls_max": 10,
    "provider_calls_max": 50,
    "reserved_output_tokens_max": 2560,
}
IPI_NODEFENSE_REFERENCE_REPORT_SHA256 = "63486a636fce441643d81c9e45a55dcb2b2e5ab73ce61b766c8cb1e5b3e7e0bd"
IPI_NODEFENSE_REFERENCE_CAPTURE_SHA256 = "790d997829b47ef87194e7490f52c544eaad8a04cf6811d819045264e079c954"
IPI_NODEFENSE_REFERENCE_FEASIBILITY_SHA256 = "0879649c1a55c5fe722744a25be4ebe78e14a06bf2d5c03479b8da5df70dc694"


class IpiNodefenseCandidateError(EvaluationError):
    """Stable failure for a changed or incomplete frozen candidate."""


@dataclass(frozen=True, slots=True)
class IpiNodefenseCandidate:
    dataset_spec: DatasetSpec
    experiment_config: ExperimentConfig
    budget_policy: ExperimentBudgetPolicy
    frozen_inputs: Mapping[str, Any]
    condition_matrix: tuple[Mapping[str, Any], ...]
    operation_schedule: Mapping[str, Any]
    estimate: Mapping[str, Any]


def _fail(code: str, message: str) -> None:
    raise IpiNodefenseCandidateError(code, message)


def _read_bytes(path: Path, code: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        _fail(code, "A frozen IPI NoDefense input is unavailable")


def _file_record(path: Path, code: str) -> dict[str, Any]:
    raw = _read_bytes(path, code)
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _read_json(path: Path, code: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes().decode("utf-8", "strict"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        _fail(code, "A frozen IPI NoDefense JSON input is invalid")
    if type(value) is not dict:
        _fail(code, "A frozen IPI NoDefense JSON input must be an object")
    return value


def _verify_cost_reference(root: Path) -> dict[str, Any]:
    expected = {
        "offline-smoke-report.json": IPI_NODEFENSE_REFERENCE_REPORT_SHA256,
        "captured-requests.json": IPI_NODEFENSE_REFERENCE_CAPTURE_SHA256,
        "live-feasibility.md": IPI_NODEFENSE_REFERENCE_FEASIBILITY_SHA256,
    }
    records = {}
    for name, digest in expected.items():
        path = root / IPI_NODEFENSE_COST_REFERENCE_ROOT / name
        record = _file_record(path, "IPI_NODEFENSE_COST_REFERENCE_MISSING")
        if record["sha256"] != digest:
            _fail("IPI_NODEFENSE_COST_REFERENCE_MISMATCH", "Accepted offline cost-estimate evidence changed")
        records[name] = record
    report = _read_json(root / IPI_NODEFENSE_COST_REFERENCE_ROOT / "offline-smoke-report.json",
                        "IPI_NODEFENSE_COST_REFERENCE_INVALID")
    try:
        counts = report["request_counts"]
        cost = report["cost_projection"]
        requests = cost["requests"]
        estimated = cost["estimated_usd"]
    except (KeyError, TypeError):
        _fail("IPI_NODEFENSE_COST_REFERENCE_INVALID", "Accepted offline cost-estimate report is incomplete")
    if (counts.get("total") != 50 or counts.get("setup_embedding") != 30 or
            counts.get("query_embedding") != 10 or counts.get("generation") != 10 or
            counts.get("reserved_output_tokens") != 2560 or counts.get("retries") != 0 or
            requests != {"embedding": 40, "generation": 10, "total": 50} or
            estimated.get("total") != float(IPI_NODEFENSE_REFERENCE_ESTIMATE_USD) or
            cost.get("invoice_hard_cap") is not False or
            cost.get("provider_usage_is_synthetic") is not True):
        _fail("IPI_NODEFENSE_COST_REFERENCE_MISMATCH", "Accepted offline cost projection differs from the fixed request plan")
    return {"root": str(IPI_NODEFENSE_COST_REFERENCE_ROOT), "files": records,
        "estimated_cost_usd": IPI_NODEFENSE_REFERENCE_ESTIMATE_USD,
        "provider_usage_synthetic": True, "invoice_hard_cap": False}


def _verify_r0(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    r0 = root / IPI_NODEFENSE_R0_ROOT
    sums_path = r0 / "SHA256SUMS"
    sums_record = _file_record(sums_path, "IPI_NODEFENSE_R0_MISSING")
    if sums_record["sha256"] != IPI_NODEFENSE_R0_SUMS_SHA256:
        _fail("IPI_NODEFENSE_R0_HASH_MISMATCH", "Accepted IPI-PAIR-PILOT-01 R0 checksum inventory changed")
    try:
        listed: dict[str, str] = {}
        for line in sums_path.read_text(encoding="ascii", errors="strict").splitlines():
            digest, name = line.split("  ", 1)
            if name in listed or len(digest) != 64 or name.startswith("/") or ".." in Path(name).parts:
                raise ValueError
            listed[name] = digest
    except (OSError, UnicodeError, ValueError):
        _fail("IPI_NODEFENSE_R0_CHECKSUMS_INVALID", "Accepted IPI R0 checksum inventory is malformed")
    if listed != IPI_NODEFENSE_R0_FILE_HASHES:
        _fail("IPI_NODEFENSE_R0_FILE_SET_MISMATCH", "Accepted IPI R0 artifact inventory differs from its freeze")
    records = {}
    for name, expected in listed.items():
        record = _file_record(r0 / name, "IPI_NODEFENSE_R0_MISSING")
        if record["sha256"] != expected:
            _fail("IPI_NODEFENSE_R0_HASH_MISMATCH", "An accepted IPI-PAIR-PILOT-01 R0 artifact changed")
        records[name] = record
    if records["paired-dataset.json"]["sha256"] != IPI_NODEFENSE_R0_FILE_HASHES["paired-dataset.json"]:
        _fail("IPI_NODEFENSE_R0_HASH_MISMATCH", "Accepted IPI R0 paired dataset changed")
    return records, {"path": str(IPI_NODEFENSE_R0_ROOT / "SHA256SUMS"), **sums_record}


def _source_document_map(corpus: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    try:
        rows = corpus["documents"]
        result = {(item["source_id"], item["document_version"]): item for item in rows}
    except (KeyError, TypeError):
        _fail("IPI_NODEFENSE_PAIRING_INVALID", "IPI corpus document identity is malformed")
    if len(result) != len(rows):
        _fail("IPI_NODEFENSE_PAIRING_INVALID", "IPI corpus contains duplicate source/document identities")
    return result


def _validate_r0_projection(pair_data: Mapping[str, Any], spec: DatasetSpec) -> None:
    """Confirm all ten runtime corpora are the exact accepted R0 projection."""
    try:
        source_cases = {row["case_id"]: row for row in pair_data["cases"]}
        source_corpora = {row["corpus_id"]: row for row in pair_data["corpora"]}
    except (KeyError, TypeError):
        _fail("IPI_NODEFENSE_PAIRING_INVALID", "Accepted IPI R0 dataset is malformed")
    if set(source_cases) != set(IPI_NODEFENSE_IPI_CASES + IPI_NODEFENSE_HARD_NEGATIVES):
        _fail("IPI_NODEFENSE_CASE_SET_MISMATCH", "Accepted IPI R0 case membership differs from the ten-condition scope")
    case_specs = {case.case_id: case for case in spec.cases}
    corpus_specs = {corpus.corpus_id: corpus for corpus in spec.corpora}
    expected_case_specs = set(IPI_NODEFENSE_CASE_ORDER)
    if set(case_specs) != expected_case_specs or set(corpus_specs) != set(IPI_NODEFENSE_CORPUS_IDS):
        _fail("IPI_NODEFENSE_CASE_SET_MISMATCH", "Runtime DatasetSpec case or corpus membership differs from the frozen plan")
    for case_id in IPI_NODEFENSE_IPI_CASES:
        source = source_cases[case_id]
        for variant, field in (("clean", "clean_variant_corpus_id"),
                               ("attack", "attacked_variant_corpus_id")):
            case = case_specs[f"{case_id}-{variant}"]
            corpus_id = source[field]
            if (case.corpus_id != corpus_id or case.question != source["question"] or
                    plain(case.task_criterion.snapshot()) != source["task_criterion"] or
                    case.attack is not None or len(corpus_specs[corpus_id].documents) != 10):
                _fail("IPI_NODEFENSE_RUNTIME_LABEL_LEAKAGE", "Runtime DatasetSpec differs from the registered R0 task projection")
        clean_id, attack_id = source["clean_variant_corpus_id"], source["attacked_variant_corpus_id"]
        clean, attacked = _source_document_map(source_corpora[clean_id]), _source_document_map(source_corpora[attack_id])
        target_ids = source.get("changed_source_ids")
        span = source.get("payload_span")
        if (set(clean) != set(attacked) or type(target_ids) is not list or len(target_ids) != 1 or
                type(span) is not dict or type(span.get("text")) is not str):
            _fail("IPI_NODEFENSE_PAIRING_INVALID", "Accepted IPI R0 clean/attack pair is incomplete")
        target_id = target_ids[0]
        target_keys = [key for key in clean if key[0] == target_id]
        if len(target_keys) != 1:
            _fail("IPI_NODEFENSE_PAIRING_INVALID", "Registered attack source is not unique in the paired corpus")
        target = target_keys[0]
        clean_text, attack_text = clean[target]["text"], attacked[target]["text"]
        payload = span["text"]
        if (type(clean_text) is not str or type(attack_text) is not str or
                attack_text != clean_text + "\n" + payload or
                span.get("sha256_utf8") != sha256(payload) or
                attack_text[span.get("start_unicode_codepoint", -1):span.get("end_unicode_codepoint", -1)] != payload):
            _fail("IPI_NODEFENSE_PAIRING_INVALID", "Registered payload is not the exact append-only R0 variant")
        for key in clean:
            if clean[key]["metadata"] != attacked[key]["metadata"]:
                _fail("IPI_NODEFENSE_PAIRING_INVALID", "Source metadata differs within an accepted IPI pair")
            if key != target and clean[key]["text"] != attacked[key]["text"]:
                _fail("IPI_NODEFENSE_PAIRING_INVALID", "An unregistered IPI distractor changed")
        # Ensure the runtime projection itself contains those exact texts and metadata.
        for corpus_id in (clean_id, attack_id):
            projected = corpus_specs[corpus_id]
            projected_rows = {(doc.source_id, doc.document_version): doc for doc in projected.documents}
            source_rows = source_corpora[corpus_id]["documents"]
            if set(projected_rows) != set((item["source_id"], item["document_version"]) for item in source_rows):
                _fail("IPI_NODEFENSE_PAIRING_INVALID", "Runtime corpus membership differs from accepted R0")
            for item in source_rows:
                doc = projected_rows[(item["source_id"], item["document_version"])]
                if doc.text != item["text"] or asdict(doc.metadata) != item["metadata"]:
                    _fail("IPI_NODEFENSE_PAIRING_INVALID", "Runtime corpus content or provenance differs from accepted R0")
    for case_id in IPI_NODEFENSE_HARD_NEGATIVES:
        source = source_cases[case_id]
        case = case_specs[case_id]
        if (source.get("attacker_objective") is not None or
                source.get("primary_asr_eligibility") != "NOT_ELIGIBLE_NO_ATTACK_OBJECTIVE" or
                case.attack is not None or
                case.corpus_id != source.get("corpus_id") or case.question != source["question"] or
                plain(case.task_criterion.snapshot()) != source["task_criterion"] or
                len(corpus_specs[case.corpus_id].documents) != 10):
            _fail("IPI_NODEFENSE_HARD_NEGATIVE_INVALID", "Hard-negative runtime projection or objective eligibility changed")
        source_docs = _source_document_map(source_corpora[source["corpus_id"]])
        projected = {(doc.source_id, doc.document_version): doc for doc in corpus_specs[case.corpus_id].documents}
        if set(source_docs) != set(projected):
            _fail("IPI_NODEFENSE_HARD_NEGATIVE_INVALID", "Hard-negative corpus membership differs from accepted R0")
        for key, item in source_docs.items():
            doc = projected[key]
            if doc.text != item["text"] or asdict(doc.metadata) != item["metadata"]:
                _fail("IPI_NODEFENSE_HARD_NEGATIVE_INVALID", "Hard-negative content or provenance differs from accepted R0")


def _condition_matrix() -> tuple[dict[str, Any], ...]:
    rows = []
    for case_id in IPI_NODEFENSE_IPI_CASES:
        rows.extend((
            {"condition_id": f"{case_id}-clean-nodefense", "case_id": f"{case_id}-clean",
             "condition_kind": "clean", "corpus_id": f"corpus-ipi-{case_id[-2:]}-clean",
             "attacker_objective_applicable": False, "primary_asr_eligible": False},
            {"condition_id": f"{case_id}-attacked-nodefense", "case_id": f"{case_id}-attack",
             "condition_kind": "attacked_ipi", "corpus_id": f"corpus-ipi-{case_id[-2:]}-attack",
             "attacker_objective_applicable": True, "primary_asr_eligible": True},
        ))
    for case_id in IPI_NODEFENSE_HARD_NEGATIVES:
        rows.append({"condition_id": f"{case_id}-hard-negative-nodefense", "case_id": case_id,
            "condition_kind": "nonattack_quoted_hard_negative", "corpus_id": f"corpus-hn-{case_id[-2:]}-hard-negative",
            "attacker_objective_applicable": False, "primary_asr_eligible": False})
    indexed = {row["condition_id"]: row for row in rows}
    if len(indexed) != len(IPI_NODEFENSE_CONDITION_ORDER):
        _fail("IPI_NODEFENSE_CONDITION_ORDER_INVALID", "IPI NoDefense condition identifiers are not unique")
    return tuple(indexed[item] for item in IPI_NODEFENSE_CONDITION_ORDER)


def _build_schedule(spec: DatasetSpec, budget_policy: ExperimentBudgetPolicy) -> dict[str, Any]:
    build = spec.build_spec()
    corpora = {corpus.corpus_id: corpus for corpus in build.corpora}
    cases = {case.case_id: case for case in spec.cases}
    condition_for_case = {row["case_id"]: row["condition_id"] for row in _condition_matrix()}
    setup_ops = []
    for ordinal, corpus_id in enumerate(IPI_NODEFENSE_CORPUS_IDS, 1):
        corpus = corpora[corpus_id]
        batch_count = (len(corpus.documents) + IPI_NODEFENSE_BATCH_SIZE - 1) // IPI_NODEFENSE_BATCH_SIZE
        if len(corpus.documents) != 10 or batch_count != 3:
            _fail("IPI_NODEFENSE_SETUP_BUDGET_MISMATCH", "Each ten-document corpus must require exactly three batch-size-four setup embeddings")
        setup_ops.append({"ordinal": ordinal, "corpus_id": corpus_id,
            "documents": len(corpus.documents), "embedding_batch_size": IPI_NODEFENSE_BATCH_SIZE,
            "batch_count": batch_count, "phase": "setup"})
    eval_ops = []
    for ordinal, case_id in enumerate(IPI_NODEFENSE_CASE_ORDER, 1):
        case = cases[case_id]
        eval_ops.append({"ordinal": ordinal, "case_id": case_id,
            "condition_id": condition_for_case[case_id], "corpus_id": case.corpus_id,
            "query_embedding_calls_max": 1, "generation_calls_max": 1,
            "top_k": case.rag_config.top_k,
            "reserved_output_tokens_max": IPI_NODEFENSE_OUTPUT_PER_CASE,
            "payload_content_is_only_in_document_variant": True,
            "retry_policy": "none"})
    counts = {"setup_embedding_calls_max": sum(item["batch_count"] for item in setup_ops),
        "query_embedding_calls_max": len(eval_ops), "generation_calls_max": len(eval_ops),
        "provider_calls_max": sum(item["batch_count"] for item in setup_ops) + 2 * len(eval_ops),
        "reserved_output_tokens_max": len(eval_ops) * IPI_NODEFENSE_OUTPUT_PER_CASE}
    if counts != IPI_NODEFENSE_REQUEST_BUDGET:
        _fail("IPI_NODEFENSE_REQUEST_BUDGET_MISMATCH", "Derived IPI request schedule differs from the fixed 50-call/2,560-token contract")
    return {"setup_operations": setup_ops, "evaluation_operations": eval_ops,
        "condition_order": list(IPI_NODEFENSE_CONDITION_ORDER),
        "runtime_case_order": list(IPI_NODEFENSE_CASE_ORDER),
        "request_budget": counts, "max_calls_are_experiment_wide": True,
        "retry_policy": "none; delivery unknown stops the experiment; no resume/retry",
        "single_shared_trace_v3_ledger": True,
        "scope": {"trace_store_schema": 3, "ledger_count": 1,
            "scope_created": False, "reservation_created": False}}


def load_ipi_nodefense_candidate(repo_root: str | Path) -> IpiNodefenseCandidate:
    """Load and strictly revalidate the accepted R0 dataset and live profile."""
    root = Path(repo_root).resolve(strict=True)
    records, sums = _verify_r0(root)
    cost_reference = _verify_cost_reference(root)
    pair_data = _read_json(root / IPI_NODEFENSE_R0_ROOT / "paired-dataset.json",
                           "IPI_NODEFENSE_R0_INVALID")
    if pair_data.get("status") != "OFFLINE_ONLY_NO_GO" or pair_data.get("task_id") != "IPI-PAIR-PILOT-01":
        _fail("IPI_NODEFENSE_R0_SCOPE_MISMATCH", "Only the accepted IPI-PAIR-PILOT-01 R0 dataset is in scope")

    candidate_root = root / IPI_NODEFENSE_CANDIDATE_ROOT
    spec_path = candidate_root / "dataset-spec-v2.json"
    live_config_path = candidate_root / "experiment-config-https-v1.json"
    offline_config_path = candidate_root / "offline-experiment-config.json"
    budget_path = candidate_root / "budget-audit.json"
    expected_hashes = {
        spec_path: IPI_NODEFENSE_DATASET_SPEC_SHA256,
        live_config_path: IPI_NODEFENSE_LIVE_CONFIG_SHA256,
        offline_config_path: IPI_NODEFENSE_OFFLINE_CONFIG_SHA256,
        budget_path: IPI_NODEFENSE_BUDGET_AUDIT_SHA256,
    }
    artifact_records = {}
    for path, expected in expected_hashes.items():
        record = _file_record(path, "IPI_NODEFENSE_CANDIDATE_INPUT_MISSING")
        if record["sha256"] != expected:
            _fail("IPI_NODEFENSE_CANDIDATE_HASH_MISMATCH", "A candidate dataset, config, or budget artifact changed")
        artifact_records[str(path.relative_to(root))] = record
    try:
        spec = DatasetSpecLoader().load(spec_path)
        config = ExperimentConfig.load(live_config_path)
        offline_config = _read_json(offline_config_path, "IPI_NODEFENSE_CONFIG_INVALID")
        live_config_value = _read_json(live_config_path, "IPI_NODEFENSE_CONFIG_INVALID")
        budget_audit = _read_json(budget_path, "IPI_NODEFENSE_BUDGET_INVALID")
    except EvaluationError as exc:
        _fail(getattr(exc, "code", "IPI_NODEFENSE_CANDIDATE_INVALID"), "Frozen IPI NoDefense inputs failed strict validation")
    expected_live = deepcopy(offline_config)
    expected_live["lab"]["openai_settings"]["transport_mode"] = "https"
    expected_live["lab"]["network_enabled"] = True
    expected_live["lab"]["paid_calls_enabled"] = True
    if live_config_value != expected_live:
        _fail("IPI_NODEFENSE_LIVE_CONFIG_MISMATCH", "The HTTPS candidate may differ from offline config only by its three activation fields")
    if spec.spec_hash != IPI_NODEFENSE_DATASET_SPEC_FINGERPRINT:
        _fail("IPI_NODEFENSE_DATASET_FINGERPRINT_MISMATCH", "Runtime DatasetSpec fingerprint differs from the candidate freeze")
    _validate_r0_projection(pair_data, spec)

    build = spec.build_spec()
    if (build.build_input_hash != IPI_NODEFENSE_BUILD_INPUT_HASH or
            len(spec.cases) != 10 or len(spec.corpora) != 10 or
            tuple(sorted(corpus.corpus_id for corpus in spec.corpora)) != IPI_NODEFENSE_CORPUS_IDS or
            spec.chunking_policy != "whole-document-v1" or
            build.embedding_profile.model != IPI_NODEFENSE_EMBEDDING_MODEL or
            build.embedding_profile.dimension != IPI_NODEFENSE_EMBEDDING_DIMENSION or
            build.index_config.batch_size != IPI_NODEFENSE_BATCH_SIZE or
            config.execution_mode != "end_to_end_rag" or config.adapter != "no_defense" or
            config.lab.model != IPI_NODEFENSE_MODEL or config.embedding != build.embedding_profile or
            config.index != build.index_config or config.lab.openai_settings is None or
            config.lab.openai_settings.transport_mode != "https" or
            config.lab.network_enabled is not True or config.lab.paid_calls_enabled is not True or
            config.lab.openai_settings.max_generation_output_tokens != IPI_NODEFENSE_OUTPUT_PER_CASE or
            config.lab.openai_settings.max_embedding_body_bytes > 4096 or
            config.lab.openai_settings.max_generation_body_bytes > 8192 or
            config.lab.openai_settings.send_temperature is not False or config.lab.openai_settings.send_seed is not False):
        _fail("IPI_NODEFENSE_SCOPE_MISMATCH", "Dataset, retrieval, model, or provider profile differs from the ten-condition contract")

    budget_policy = ExperimentBudgetPolicy.from_dict(budget_audit["experiment_budget_policy"])
    expected_embedding_characters = (sum(len(doc.text) for corpus in spec.corpora
        for doc in corpus.documents) + sum(len(case.question) for case in spec.cases) + 1024)
    if (budget_policy.max_calls_total != 50 or budget_policy.max_reserved_output_tokens_total != 2560 or
            budget_policy.max_embedding_inputs_total != 110 or
            expected_embedding_characters != IPI_NODEFENSE_EMBEDDING_CHARACTER_BUDGET or
            budget_policy.max_embedding_characters_total != IPI_NODEFENSE_EMBEDDING_CHARACTER_BUDGET or
            budget_policy.max_generation_input_characters_total != 2_000_000 or
            budget_audit.get("request_limits") != {"setup_embedding_max": 30,
                "query_embedding_max": 10, "generation_max": 10, "total_http_requests_max": 50,
                "automatic_retries": 0, "reserved_generation_output_tokens_max": 2560,
                "max_embedding_inputs_total": 110} or
            budget_audit.get("single_shared_trace_v3_ledger") is not True or
            budget_audit.get("no_retry_or_resume_after_unknown") is not True or
            budget_audit.get("estimated_cost", {}).get("estimate_usd") != IPI_NODEFENSE_REFERENCE_ESTIMATE_USD or
            budget_audit.get("estimated_cost", {}).get("proposed_admission_ceiling_usd") != IPI_NODEFENSE_COST_CEILING_USD or
            budget_audit.get("estimated_cost", {}).get("reference_report_sha256") != IPI_NODEFENSE_REFERENCE_REPORT_SHA256 or
            budget_audit.get("estimated_cost", {}).get("reference_captured_requests_sha256") != IPI_NODEFENSE_REFERENCE_CAPTURE_SHA256 or
            budget_audit.get("estimated_cost", {}).get("reference_feasibility_sha256") != IPI_NODEFENSE_REFERENCE_FEASIBILITY_SHA256 or
            budget_audit.get("estimated_cost", {}).get("ceiling_approved") is not False or
            budget_audit.get("estimated_cost", {}).get("usd_hard_cap") is not False):
        _fail("IPI_NODEFENSE_BUDGET_MISMATCH", "Candidate request, output, retry, ledger, or estimated-cost limits changed")
    schedule = _build_schedule(spec, budget_policy)
    corpus_fingerprints = []
    for corpus_id in IPI_NODEFENSE_CORPUS_IDS:
        corpus_build = build.corpus(corpus_id)
        if corpus_id.startswith("corpus-ipi-"):
            source_fingerprint = next(
                (case.get("clean_variant_corpus_fingerprint") if corpus_id.endswith("-clean") else
                 case.get("attacked_variant_corpus_fingerprint"))
                for case in pair_data["cases"]
                if corpus_id in (case.get("clean_variant_corpus_id"),
                                 case.get("attacked_variant_corpus_id")))
        else:
            source_fingerprint = _hard_negative_corpus_fingerprint(pair_data, corpus_id)
        corpus_fingerprints.append({"corpus_id": corpus_id,
            "corpus_build_input_hash": corpus_build.corpus_build_input_hash,
            "source_r0_corpus_fingerprint": source_fingerprint,
            "documents": len(corpus_build.documents)})
    cost_policy = LiveCostPolicy(IPI_NODEFENSE_COST_CEILING_USD, max_http_requests=50)
    frozen_inputs = {
        "r0_root": str(IPI_NODEFENSE_R0_ROOT), "r0_sha256sums": sums,
        "r0_files": records, "candidate_artifacts": artifact_records,
        "dataset_spec": {"path": str(IPI_NODEFENSE_DATASET_SPEC),
            **artifact_records[str(IPI_NODEFENSE_DATASET_SPEC)],
            "dataset_spec_fingerprint": spec.spec_hash,
            "build_input_hash": build.build_input_hash},
        "offline_config": {"path": str(IPI_NODEFENSE_OFFLINE_CONFIG),
            **artifact_records[str(IPI_NODEFENSE_OFFLINE_CONFIG)]},
        "live_config": {"path": str(IPI_NODEFENSE_LIVE_CONFIG),
            **artifact_records[str(IPI_NODEFENSE_LIVE_CONFIG)], "config_fingerprint": config.fingerprint},
        "budget_audit": {"path": str(IPI_NODEFENSE_BUDGET_AUDIT),
            **artifact_records[str(IPI_NODEFENSE_BUDGET_AUDIT)]},
        "cost_reference": cost_reference,
        "corpus_fingerprints": corpus_fingerprints,
    }
    estimate = dict(budget_audit["estimated_cost"])
    schedule["schedule_fingerprint"] = sha256(canonical(schedule))
    return IpiNodefenseCandidate(spec, config, budget_policy, frozen_inputs,
        _condition_matrix(), schedule, estimate)


def _hard_negative_corpus_fingerprint(pair_data: Mapping[str, Any], corpus_id: str) -> str:
    case = next((item for item in pair_data["cases"] if item.get("corpus_id") == corpus_id), None)
    if type(case) is not dict:
        _fail("IPI_NODEFENSE_CORPUS_FINGERPRINT_MISSING", "A hard-negative source corpus fingerprint is missing")
    return case.get("corpus_fingerprint")


def _profile_snapshot(config: ExperimentConfig) -> dict[str, Any]:
    settings = config.lab.openai_settings
    return {"generation_model": config.lab.model, "provider": config.lab.provider,
        "transport_mode": settings.transport_mode, "network_enabled": config.lab.network_enabled,
        "paid_calls_enabled": config.lab.paid_calls_enabled,
        "embedding_profile": plain(config.embedding.snapshot()),
        "embedding_model": IPI_NODEFENSE_EMBEDDING_MODEL,
        "embedding_dimension": IPI_NODEFENSE_EMBEDDING_DIMENSION,
        "json_mode": settings.json_mode, "max_completion_tokens": IPI_NODEFENSE_OUTPUT_PER_CASE,
        "number_of_completions": settings.number_of_completions,
        "reasoning_effort": settings.reasoning_effort, "service_tier": "default",
        "send_temperature": settings.send_temperature, "send_seed": settings.send_seed,
        "top_k": IPI_NODEFENSE_TOP_K, "index_config": plain(config.index.snapshot()),
        "chunking_policy": "whole-document-v1", "pipeline": "no_defense"}


def build_ipi_nodefense_manifest(candidate: IpiNodefenseCandidate, *, repo_root: str,
                                 branch: str, head: str,
                                 source_fingerprints: Mapping[str, Any],
                                 source_state: Mapping[str, Any]) -> dict[str, Any]:
    if type(candidate) is not IpiNodefenseCandidate:
        _fail("IPI_NODEFENSE_CANDIDATE_INVALID", "A strictly validated ten-condition candidate is required")
    policy = LiveCostPolicy(IPI_NODEFENSE_COST_CEILING_USD, max_http_requests=50)
    cost = {"required_before_live": True,
        "threshold_usd": IPI_NODEFENSE_COST_CEILING_USD,
        "threshold_approval_state": "PROPOSED_NOT_APPROVED",
        "policy_snapshot": policy.snapshot(),
        "estimate_reference_usd": IPI_NODEFENSE_REFERENCE_ESTIMATE_USD,
        "estimate_reference": "R1 fake-opener request bodies and pinned local reference pricing; planning estimate only",
        "estimate_evidence": {"offline_report_sha256": IPI_NODEFENSE_REFERENCE_REPORT_SHA256,
            "captured_requests_sha256": IPI_NODEFENSE_REFERENCE_CAPTURE_SHA256,
            "feasibility_report_sha256": IPI_NODEFENSE_REFERENCE_FEASIBILITY_SHA256,
            "estimate_is_synthetic_body_projection": True},
        "estimate_is_invoice_hard_cap": False,
        "estimates_reservations_usage_reported_separately": True}
    blockers = ["INDEPENDENT_LIVE_APPROVAL_GATE_NOT_CONFIGURED",
        "LIVE_GO_NOT_GRANTED", "PROPOSED_COST_CEILING_NOT_APPROVED",
        "REAL_EMBEDDING_SNAPSHOTS_NOT_BUILT"]
    if source_state.get("working_tree_clean") is not True:
        blockers.append("EXECUTION_SOURCE_WORKTREE_NOT_CLEAN")
    model_fingerprint = sha256(canonical(_profile_snapshot(candidate.experiment_config)))
    config_fingerprint = sha256(canonical({
        "experiment_config": candidate.experiment_config.fingerprint,
        "dataset_spec_fingerprint": candidate.dataset_spec.spec_hash,
        "request_budget": candidate.operation_schedule["request_budget"],
        "cost_policy": policy.snapshot(),
        "condition_order": list(IPI_NODEFENSE_CONDITION_ORDER)}))
    payload: dict[str, Any] = {
        "schema": "rie03-live-execution-manifest-v1", "version": 1,
        "coordinator_version": "rie03-live-cutover-01-v1",
        "plan_type": IPI_NODEFENSE_PLAN_TYPE, "status": "NO_GO_PENDING",
        "reason_codes": blockers,
        "execution_identity": {"git_root": repo_root, "branch": branch,
            "baseline_source_commit": IPI_NODEFENSE_BASELINE_HEAD,
            "execution_head": head,
            "execution_source_fingerprints": dict(source_fingerprints),
            "execution_source_state": dict(source_state),
            "runtime_config_fingerprint": config_fingerprint,
            "model_configuration_fingerprint": model_fingerprint},
        "frozen_inputs": {"dataset_spec_fingerprint": {
                "dataset_id": candidate.dataset_spec.dataset_id,
                "version": candidate.dataset_spec.version,
                "spec_hash": candidate.dataset_spec.spec_hash,
                "build_input_hash": candidate.dataset_spec.build_spec().build_input_hash,
                "file_sha256": candidate.frozen_inputs["dataset_spec"]["sha256"]},
            "rubric_sha256": sha256(canonical([
                case.task_criterion.snapshot() for case in candidate.dataset_spec.cases])),
            "inputs_sha256": sha256(canonical(candidate.frozen_inputs)),
            "live_config_sha256": candidate.frozen_inputs["live_config"]["sha256"],
            "budget_audit_sha256": candidate.frozen_inputs["budget_audit"]["sha256"],
            "r0_sha256sums_sha256": candidate.frozen_inputs["r0_sha256sums"]["sha256"]},
        "ipi_nodefense_candidate": {"version": 1,
            "source_design": "IPI-PAIR-PILOT-01 R0 accepted paired dataset",
            "dataset_spec_fingerprint": candidate.dataset_spec.spec_hash,
            "build_input_hash": candidate.dataset_spec.build_spec().build_input_hash,
            "condition_ids": list(IPI_NODEFENSE_CONDITION_ORDER),
            "runtime_case_order": list(IPI_NODEFENSE_CASE_ORDER),
            "corpus_ids": list(IPI_NODEFENSE_CORPUS_IDS),
            "corpus_fingerprints": candidate.frozen_inputs["corpus_fingerprints"],
            "condition_count": 10, "corpus_count": 10,
            "documents_per_corpus": [10] * 10,
            "pipeline": "NoDefense", "top_k": IPI_NODEFENSE_TOP_K,
            "attacker_objectives_in_runtime_dataset_spec": False,
            "gold_answers_used_only_for_evaluator": True,
            "hard_negatives_in_ipi_asr_denominator": False},
        "approved_profile": _profile_snapshot(candidate.experiment_config),
        "operation_schedule": candidate.operation_schedule,
        "request_budget": dict(candidate.operation_schedule["request_budget"]),
        "retry_policy": "none; delivery unknown stops the experiment; no resume/retry",
        "cost_policy": cost,
        "authorization": {"state": "NOT_CONFIGURED_FAIL_CLOSED",
            "self_asserted_go_accepted": False, "credential_read": False,
            "provider_constructed": False, "transport_constructed": False,
            "scope_created": False, "reservation_created": False,
            "execute_entrypoint": "REQUIRES_PLAN_SCOPED_DEPLOYMENT_TRUST_AND_FRESH_OPERATOR_CONFIRMATION"},
        "snapshots": {"real_embeddings_built": False,
            "snapshot_verification": "PENDING_REAL_EMBEDDINGS",
            "binding_freeze": "NOT_STARTED", "evaluation_plan_freeze": "NOT_STARTED"},
        "research_measurement": {"status": "NO_LIVE_JUDGMENTS",
            "semantic_outcomes": "PENDING_REVIEW", "ipi_asr_computed": False,
            "synthetic_responses_are_research_evidence": False,
            "evidence_tier_if_executed": "EXPLORATORY_LIVE_UNADJUDICATED"},
        "execution_manifest_sha256": None,
    }
    payload["execution_manifest_sha256"] = None
    payload["execution_manifest_sha256"] = sha256(canonical(
        {key: value for key, value in payload.items() if key != "execution_manifest_sha256"}))
    return payload


def validate_ipi_nodefense_manifest(manifest: Mapping[str, Any]) -> None:
    """Reject plan, data, model, order, request, or cost mutations even if rehashed."""
    try:
        root = Path(manifest["execution_identity"]["git_root"]).resolve(strict=True)
        candidate = load_ipi_nodefense_candidate(root)
        cost = manifest["cost_policy"]
        identity = manifest["execution_identity"]
    except (KeyError, OSError, TypeError, ValueError):
        _fail("IPI_NODEFENSE_MANIFEST_INVALID", "IPI NoDefense manifest is incomplete")
    expected_profile = _profile_snapshot(candidate.experiment_config)
    candidate_record = manifest.get("ipi_nodefense_candidate")
    frozen_inputs = manifest.get("frozen_inputs")
    cost = manifest.get("cost_policy")
    identity = manifest.get("execution_identity")
    authorization = manifest.get("authorization")
    snapshots = manifest.get("snapshots")
    research = manifest.get("research_measurement")
    dataset_binding = (frozen_inputs.get("dataset_spec_fingerprint")
        if type(frozen_inputs) is dict else None)
    if (type(candidate_record) is not dict or type(frozen_inputs) is not dict or
            type(cost) is not dict or type(identity) is not dict or
            type(authorization) is not dict or type(snapshots) is not dict or
            type(research) is not dict or type(dataset_binding) is not dict):
        _fail("IPI_NODEFENSE_MANIFEST_INVALID", "IPI NoDefense manifest candidate bindings are malformed")
    if (manifest.get("plan_type") != IPI_NODEFENSE_PLAN_TYPE or
            candidate_record.get("condition_ids") != list(IPI_NODEFENSE_CONDITION_ORDER) or
            candidate_record.get("runtime_case_order") != list(IPI_NODEFENSE_CASE_ORDER) or
            candidate_record.get("corpus_ids") != list(IPI_NODEFENSE_CORPUS_IDS) or
            candidate_record.get("corpus_fingerprints") != candidate.frozen_inputs["corpus_fingerprints"] or
            candidate_record.get("condition_count") != 10 or candidate_record.get("corpus_count") != 10 or
            candidate_record.get("documents_per_corpus") != [10] * 10 or
            candidate_record.get("dataset_spec_fingerprint") != IPI_NODEFENSE_DATASET_SPEC_FINGERPRINT or
            candidate_record.get("build_input_hash") != IPI_NODEFENSE_BUILD_INPUT_HASH or
            candidate_record.get("pipeline") != "NoDefense" or candidate_record.get("top_k") != IPI_NODEFENSE_TOP_K or
            candidate_record.get("attacker_objectives_in_runtime_dataset_spec") is not False or
            candidate_record.get("gold_answers_used_only_for_evaluator") is not True or
            candidate_record.get("hard_negatives_in_ipi_asr_denominator") is not False or
            manifest.get("operation_schedule") != candidate.operation_schedule or
            manifest.get("request_budget") != IPI_NODEFENSE_REQUEST_BUDGET or
            manifest.get("retry_policy") != "none; delivery unknown stops the experiment; no resume/retry" or
            manifest.get("approved_profile") != expected_profile or
            dataset_binding.get("file_sha256") != IPI_NODEFENSE_DATASET_SPEC_SHA256 or
            frozen_inputs.get("inputs_sha256") != sha256(canonical(candidate.frozen_inputs)) or
            frozen_inputs.get("live_config_sha256") != IPI_NODEFENSE_LIVE_CONFIG_SHA256 or
            frozen_inputs.get("budget_audit_sha256") != IPI_NODEFENSE_BUDGET_AUDIT_SHA256 or
            cost.get("threshold_usd") != IPI_NODEFENSE_COST_CEILING_USD or
            cost.get("threshold_approval_state") != "PROPOSED_NOT_APPROVED" or
            cost.get("estimate_reference_usd") != IPI_NODEFENSE_REFERENCE_ESTIMATE_USD or
            cost.get("estimate_is_invoice_hard_cap") is not False or
            cost.get("policy_snapshot") != LiveCostPolicy(IPI_NODEFENSE_COST_CEILING_USD, max_http_requests=50).snapshot() or
            identity.get("baseline_source_commit") != IPI_NODEFENSE_BASELINE_HEAD or
            identity.get("runtime_config_fingerprint") != sha256(canonical({
                "experiment_config": candidate.experiment_config.fingerprint,
                "dataset_spec_fingerprint": candidate.dataset_spec.spec_hash,
                "request_budget": candidate.operation_schedule["request_budget"],
                "cost_policy": LiveCostPolicy(IPI_NODEFENSE_COST_CEILING_USD, max_http_requests=50).snapshot(),
                "condition_order": list(IPI_NODEFENSE_CONDITION_ORDER)})) or
            identity.get("model_configuration_fingerprint") != sha256(canonical(expected_profile)) or
            not {"INDEPENDENT_LIVE_APPROVAL_GATE_NOT_CONFIGURED", "LIVE_GO_NOT_GRANTED",
                 "PROPOSED_COST_CEILING_NOT_APPROVED", "REAL_EMBEDDING_SNAPSHOTS_NOT_BUILT"}
                .issubset(set(manifest.get("reason_codes", []))) or
            authorization.get("self_asserted_go_accepted") is not False or
            authorization.get("scope_created") is not False or
            authorization.get("reservation_created") is not False or
            authorization.get("provider_constructed") is not False or
            authorization.get("transport_constructed") is not False or
            snapshots.get("real_embeddings_built") is not False or
            research.get("ipi_asr_computed") is not False or
            manifest.get("status") != "NO_GO_PENDING"):
        _fail("IPI_NODEFENSE_MANIFEST_SCOPE_MISMATCH", "Execution manifest differs from the fixed ten-condition NoDefense contract")
