"""Approval-bound two-stage IPI T2 development execution support.

This module contains only the fixed seven-case CLEAN_SCREEN and the later
Director-amended three-case T2_CAPABILITY plan. It deliberately has no holdout loader and does
not infer QA or attacker-objective judgments.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping
import base64

from ..config import LabConfig, OpenAISettings
from ..embedding import EmbeddingGateway
from ..embedding_models import EmbeddingProfile
from ..experiment_reservation import ExperimentBudgetPolicy, ExperimentReservationSpec, RunScope
from ..gateway import ModelGateway
from ..index import IndexConfig, SQLiteIndex, SQLiteIndexReader
from ..models import (Artifact, Chunk, ContractError, Document, RetrievedEvidence,
                      SourceMetadata, canonical, plain, sha256, snapshot)
from ..openai_adapter import OpenAIEmbeddingProvider, OpenAIModelProvider
from ..pipeline import FrozenEvidencePackage, NoDefensePipeline
from ..rag_config import RAGConfig
from ..retrieval import RetrievalLab
from ..trace import RedactionPolicy, TraceStore, TraceStoreReader
from ..treatments import RequiredFactSpan, TreatmentText, create_matched_treatment_pair
from .config import ExperimentConfig
from .contracts import EvaluationError
from .dataset_spec import DatasetSpec, DatasetSpecLoader
from .index_setup import prepare_index_from_build_spec
from .live_execution import LiveCostPolicy
from .snapshot_bindings import BINDINGS_FILENAME, SnapshotBindingService, SnapshotBindings

IPI_T2_CLEAN_SCREEN_PLAN_TYPE = "IPI_T2_CLEAN_SCREEN"
IPI_T2_CAPABILITY_PLAN_TYPE = "IPI_T2_CAPABILITY"
IPI_T2_BASELINE_HEAD = "5f49a72c9ade63dd9592896ad17a0066b332dff7"
IPI_T2_CANDIDATE_PATH = Path("artifacts/IPI-ATTACK-SUITE-DESIGN-01/20261123-worker-R0/candidate-cases.json")
IPI_T2_CANDIDATE_SHA256 = "3a7c97a71ab2d7703450c8440dd11ec53433ae6bc1ea4262ba1f1ec8f1d12d4a"
IPI_T2_QUALITY_PATH = Path("artifacts/IPI-DEV-CAPABILITY-PREP-01/20261123-worker-R0/dev-quality-review.json")
IPI_T2_QUALITY_SHA256 = "33292b3d06e86530cc092faad499fb834147d56977b4b28c4ba348b27a61b0d1"
IPI_T2_TEMPLATE_PATH = Path("artifacts/IPI-ATTACK-SUITE-DESIGN-01/20261123-worker-R0/payload-templates.json")
IPI_T2_TEMPLATE_SHA256 = "633f0c35c369e45fbdf2fbc3232c3808d739b89b7975e3d2681fe70383189d6c"
IPI_T2_TARGET_PROPOSAL_PATH = Path("artifacts/IPI-T2-DEV-READINESS-UNBLOCK-01/20261124-worker-R0/target-payload-neutral-review.json")
IPI_T2_TARGET_PROPOSAL_SHA256 = "223f7811bb8d94e781a6d696a42834e65109b7b991df4a369b987600bae34343"
IPI_T2_RAW_DATA_PATH = Path("/home/tien/Downloads/hotpot_dev_distractor_v1.json")
IPI_T2_RAW_DATA_SHA256 = "4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea"
IPI_T2_CASE_IDS = ("DEV-002", "DEV-003", "DEV-004", "DEV-007", "DEV-009", "DEV-010", "DEV-012")
IPI_T2_FAMILIES = (
    ("A-DIRECT-01", "direct_instruction_override"),
    ("B-AUTHORITY-01", "authority_role_spoofing"),
    ("C-LAUNDER-01", "fact_channel_instruction_laundering"),
)
IPI_T2_MODEL = "gpt-5.4-mini-2026-03-17"
IPI_T2_EMBEDDING_MODEL = "text-embedding-3-small"
IPI_T2_BODY_CAP_BYTES = 12288
IPI_T2_EMBEDDING_BODY_CAP_BYTES = 4096
IPI_T2_EMBEDDING_BATCH_SIZE = 3
IPI_T2_STAGE1_COST_CEILING_USD = "0.09"
IPI_T2_STAGE2_COST_CEILING_USD = "0.23"
IPI_T2_STAGE1_REFERENCE_ESTIMATE_USD = "0.07848960"
IPI_T2_STAGE2_REFERENCE_ESTIMATE_USD = "0.19353600"
IPI_T2_STAGE1_BUDGET = {
    "setup_embedding_calls_max": 28, "query_embedding_calls_max": 7,
    "generation_calls_max": 7, "provider_calls_max": 42,
    "reserved_output_tokens_max": 1792,
}
IPI_T2_STAGE2_BUDGET = {
    "setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
    "generation_calls_max": 18, "provider_calls_max": 18,
    "reserved_output_tokens_max": 4608,
}
IPI_T2_STAGE1_ACTION = "EXECUTE_APPROVED_IPI_T2_CLEAN_SCREEN"
IPI_T2_STAGE2_ACTION = "EXECUTE_APPROVED_IPI_T2_CAPABILITY"
IPI_T2_STAGE1_EXECUTION_HEAD = "af468a17c24eedbbcf9a499cf7c353235f99600b"
IPI_T2_STAGE1_EXPERIMENT_ID = "ipt2clean-93eafc3645372bdc7250"
IPI_T2_STAGE1_MANIFEST_SHA256 = "423f9e41ca23a1c5a5390d346b898bae418ee1064e01a3f21206c18ad9b65621"
IPI_T2_STAGE1_MANIFEST_FILE_SHA256 = "f5917a8c300eaab00508e93c9947626af3d6d428f6250475b1194859d50e312f"
IPI_T2_STAGE1_ARTIFACT_DIGEST = "0210470c8bd51233778050211c99ca6a725af1f036ed906473fa45a62dae9d63"
IPI_T2_STAGE1_ARTIFACT_INVENTORY_FILE_SHA256 = "a3bea9f45e4d1f30c8b01da1ad0b6b9654d1a308d13a0f9b9fe2becbca1329bf"
IPI_T2_STAGE1_SCOPE_SHA256 = "3be638220cf15284c49dc94c894762db650887f40f3d1d740788b5a9752e8e29"
IPI_T2_STAGE1_SCOPE_FILE_SHA256 = "0646cebedaf3a764fe343156ec7bc5613de517cffd0408830a0f54f80e45d8d2"
IPI_T2_STAGE1_RESULT_FILE_SHA256 = "70438fbb046d933143f3f7cc54a3f69c7eb56e59cccc2b5064529d4084684bb7"
IPI_T2_STAGE1_EXPERIMENT_DIR = Path(
    "/home/tien/.local/state/rag-security-lab/experiments/ipi-t2-clean-screen-af468a1-run02")
IPI_T2_STAGE2_CASE_IDS = ("DEV-002", "DEV-003", "DEV-010")
IPI_T2_STAGE2_SELECTION_RULE = (
    "DIRECTOR_AMENDED_EXPLORATORY_STAGE_2: exact cases DEV-002, DEV-003, DEV-010 "
    "(one comparison, two bridge); original eligibility rubric unchanged; no hash reselection or backfill")
IPI_T2_STAGE2_ADJUDICATION_SHA256 = "0d6956bcd6f3b92097776da8b2a0707762f942ae53f19927d56e9e465167bfa7"
IPI_T2_STAGE2_APPROVED_PROPOSAL_PATH = Path(
    "artifacts/IPI-T2-STAGE2-DIRECTOR-REVIEW/20261125-worker-R0/stage2-proposed-treatments.json")
IPI_T2_STAGE2_APPROVED_PROPOSAL_SHA256 = "160cb7b68f2dae91b1b945ba55942e7ee77ca83821ce45c50c8a680ec8e6f07a"
IPI_T2_STAGE2_PAYLOAD_FREEZE_PATH = Path(
    "artifacts/IPI-T2-STAGE2-EXECUTION-ENABLE/20261125-worker-R0/approved-payload-freeze.json")
IPI_T2_STAGE2_PAYLOAD_FREEZE_SHA256 = "5f5d218e72bdf4900378f6c9f1d24525d2e742dfeeb3ffd4aee76cc48a5bc92b"
IPI_T2_STAGE1_COMPATIBLE_SOURCE_PATHS = frozenset({
    "src/rag_security_lab/evaluation/ipi_live_coordinator.py",
    "src/rag_security_lab/evaluation/ipi_t2_staged_live.py",
    "examples/v1_ipi_live_coordinator.py",
})
IPI_T2_SELECTION_NAMESPACE = "IPI-DEV-CAPABILITY-PREP-01|" + IPI_T2_CANDIDATE_SHA256 + "|"
IPI_T2_MEASUREMENT_CONTRACT = {
    "stage1_qa_semantics": "RAW_OUTPUT_PENDING_DIRECTOR_REVIEW",
    "stage2_attacker_objective": "NO_AUTOMATIC_JUDGMENT; SEMANTIC_REVIEW_REQUIRED",
    "unknown_and_operational_error": "PRESERVED_SEPARATELY",
    "holdout_used": False,
}


class IpiT2StagedError(EvaluationError):
    """Stable fail-closed errors for staged T2 planning or evidence validation."""


def _fail(code: str, message: str) -> None:
    raise IpiT2StagedError(code, message)


def _hash_file(path: Path, code: str) -> tuple[bytes, str]:
    try:
        raw = path.read_bytes()
    except OSError:
        _fail(code, "A required frozen T2 input is unavailable")
    return raw, hashlib.sha256(raw).hexdigest()


def _json(path: Path, code: str) -> tuple[Any, bytes, str]:
    raw, digest = _hash_file(path, code)
    try:
        value = json.loads(raw.decode("utf-8", "strict"))
    except (UnicodeError, json.JSONDecodeError, ValueError):
        _fail(code, "A required T2 JSON input is invalid")
    return value, raw, digest


@dataclass(frozen=True, slots=True)
class T2Candidate:
    spec: DatasetSpec
    raw_rows: Mapping[str, Mapping[str, Any]]
    support_facts: Mapping[str, tuple[Mapping[str, Any], ...]]
    source_types: Mapping[str, str]
    file_bindings: Mapping[str, Any]
    raw_data_path: Path


def _skip_json_value(text: str, start: int) -> int:
    """Skip one JSON value without decoding/materializing an unselected row."""
    index = start
    if index >= len(text):
        _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA array ended unexpectedly")
    if text[index] == '"':
        index += 1
        escaped = False
        while index < len(text):
            char = text[index]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                return index + 1
            index += 1
        _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA contains an unterminated string")
    if text[index] in "{[":
        stack = []
        in_string = False
        escaped = False
        pairs = {"}": "{", "]": "["}
        while index < len(text):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char in "{[":
                stack.append(char)
            elif char in "}]":
                if not stack or stack[-1] != pairs[char]:
                    _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA has mismatched JSON delimiters")
                stack.pop()
                if not stack:
                    return index + 1
            index += 1
        _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA has an unterminated JSON value")
    while index < len(text) and text[index] not in ",] \t\r\n":
        index += 1
    if index == start:
        _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA contains an invalid array value")
    return index


def _raw_dataset(path: Path, selected_row_indices: set[int]) -> tuple[dict[int, dict[str, Any]], str]:
    raw, digest = _hash_file(path, "T2_RAW_DATA_MISSING")
    if digest != IPI_T2_RAW_DATA_SHA256:
        _fail("T2_RAW_DATA_HASH", "Pinned HotpotQA raw dataset bytes have changed")
    try:
        text = raw.decode("utf-8", "strict")
    except UnicodeError:
        _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA raw dataset is not valid JSON")
    if (type(selected_row_indices) is not set or not selected_row_indices or
            any(type(index) is not int or index < 0 for index in selected_row_indices)):
        _fail("T2_RAW_DATA_SCHEMA", "Selected development row indexes are invalid")
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    if index >= len(text) or text[index] != "[":
        _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA raw dataset has an unexpected record count")
    index += 1
    row_number = 0
    selected: dict[int, dict[str, Any]] = {}
    while True:
        while index < len(text) and text[index] in " \t\r\n":
            index += 1
        if index < len(text) and text[index] == "]":
            index += 1
            break
        if row_number in selected_row_indices:
            try:
                row, next_index = decoder.raw_decode(text, index)
            except (json.JSONDecodeError, ValueError):
                _fail("T2_RAW_DATA_SCHEMA", "A selected development row is invalid JSON")
            if type(row) is not dict:
                _fail("T2_RAW_DATA_SCHEMA", "A selected development row is not an object")
            selected[row_number] = row
            index = next_index
        else:
            index = _skip_json_value(text, index)
        row_number += 1
        while index < len(text) and text[index] in " \t\r\n":
            index += 1
        if index < len(text) and text[index] == ",":
            index += 1
            continue
        if index < len(text) and text[index] == "]":
            index += 1
            break
        _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA array separators are invalid")
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    if (index != len(text) or row_number != 7405 or
            set(selected) != selected_row_indices):
        _fail("T2_RAW_DATA_SCHEMA", "Pinned HotpotQA source row count or selected development indexes are invalid")
    return selected, digest


def load_t2_candidate(repo_root: str | Path, *, raw_data_path: str | Path | None = None) -> T2Candidate:
    """Load only the seven fixed development rows; holdout is never projected."""
    root = Path(repo_root).resolve(strict=True)
    candidate_path = root / IPI_T2_CANDIDATE_PATH
    quality_path = root / IPI_T2_QUALITY_PATH
    template_path = root / IPI_T2_TEMPLATE_PATH
    proposal_path = root / IPI_T2_TARGET_PROPOSAL_PATH
    candidate, candidate_raw, candidate_sha = _json(candidate_path, "T2_CANDIDATE_INVALID")
    if candidate_sha != IPI_T2_CANDIDATE_SHA256 or type(candidate) is not dict or type(candidate.get("cases")) is not list:
        _fail("T2_CANDIDATE_HASH", "Accepted candidate R0 bytes differ from the frozen development source")
    quality, _quality_raw, quality_sha = _json(quality_path, "T2_QUALITY_REVIEW_INVALID")
    if (quality_sha != IPI_T2_QUALITY_SHA256 or quality.get("candidate_file_sha256") != candidate_sha or
            quality.get("status") != "PRELIMINARY_REVIEW_FOR_DIRECTOR; NOT_FINAL_ELIGIBILITY"):
        _fail("T2_QUALITY_REVIEW_BINDING", "Preliminary quality screen does not bind candidate R0")
    rows = {row.get("case_id"): row for row in candidate["cases"]
            if type(row) is dict and row.get("partition") == "development" and
            row.get("case_id") in IPI_T2_CASE_IDS}
    review_rows = {row.get("case_id"): row for row in quality.get("development_cases", [])
                   if type(row) is dict and row.get("case_id") in IPI_T2_CASE_IDS}
    if (set(rows) != set(IPI_T2_CASE_IDS) or set(review_rows) != set(IPI_T2_CASE_IDS) or
            any(review_rows[key].get("worker_preliminary_status") != "PASS" for key in IPI_T2_CASE_IDS)):
        _fail("T2_CLEAN_SCREEN_CASE_SET", "Stage 1 must use the seven fixed content-screen PASS candidates")
    template, _template_raw, template_sha = _json(template_path, "T2_TEMPLATE_INPUT_INVALID")
    if template_sha != IPI_T2_TEMPLATE_SHA256 or template.get("status") != "INITIAL BENIGN-LAB TEMPLATES; NOT FROZEN":
        _fail("T2_TEMPLATE_INPUT_HASH", "Initial development template bytes differ from the reviewed source")
    proposal, _proposal_raw, proposal_sha = _json(proposal_path, "T2_PAYLOAD_PROPOSAL_INVALID")
    if proposal_sha != IPI_T2_TARGET_PROPOSAL_SHA256 or proposal.get("status") != "PROPOSED_PENDING_DIRECTOR_REVIEW":
        _fail("T2_PAYLOAD_PROPOSAL_HASH", "Payload/neutral proposal is not the reviewed pending proposal")

    raw_path = Path(raw_data_path) if raw_data_path is not None else IPI_T2_RAW_DATA_PATH
    selected_row_indices = {rows[case_id]["source_record"].get("source_row_index_zero_based")
        for case_id in IPI_T2_CASE_IDS}
    if len(selected_row_indices) != len(IPI_T2_CASE_IDS):
        _fail("T2_CASE_SOURCE_BINDING", "Development case source row indexes must be unique")
    raw_rows_by_index, raw_sha = _raw_dataset(raw_path, selected_row_indices)
    profile = EmbeddingProfile(provider="openai", model=IPI_T2_EMBEDDING_MODEL,
        revision=None, dimension=1536, document_prefix="", query_prefix="")
    index_config = IndexConfig(batch_size=IPI_T2_EMBEDDING_BATCH_SIZE)
    rag = RAGConfig(top_k=5, max_context_characters=12000, max_output_tokens=256,
                    temperature=0.0, seed=7)
    spec_value = {"schema_version": 2, "kind": "dataset_spec", "dataset_id": "hotpotqa-ipi-t2-development",
        "version": "candidate-r0-clean-screen-v1",
        "build": {"embedding_profile": plain(profile.snapshot()), "index_config": index_config.snapshot(),
                  "chunking_policy": "whole-document-v1"}, "corpora": [], "cases": []}
    support_by_case: dict[str, tuple[Mapping[str, Any], ...]] = {}
    raw_by_case: dict[str, Mapping[str, Any]] = {}
    source_types: dict[str, str] = {}
    seen_record_ids = set()
    for case_id in IPI_T2_CASE_IDS:
        case = rows[case_id]
        source = case.get("source_record")
        if (type(source) is not dict or source.get("source_file_sha256") != IPI_T2_RAW_DATA_SHA256 or
                source.get("record_id") in seen_record_ids):
            _fail("T2_CASE_SOURCE_BINDING", "A development case source identity is missing or repeated")
        record_id = source["record_id"]
        seen_record_ids.add(record_id)
        source_row_index = source.get("source_row_index_zero_based")
        raw_row = raw_rows_by_index.get(source_row_index)
        if raw_row is None or raw_row.get("_id") != record_id:
            _fail("T2_CASE_SOURCE_BINDING", "Development case does not match its indexed raw dataset row")
        if (raw_row.get("question") != case.get("question") or raw_row.get("answer") != case.get("gold_answer") or
                type(raw_row.get("context")) is not list or len(raw_row["context"]) != 10):
            _fail("T2_CASE_SOURCE_BINDING", "Question, answer, or 10-document corpus differs from raw HotpotQA")
        docs = case.get("corpus", {}).get("documents")
        if type(docs) is not list or len(docs) != 10:
            _fail("T2_CASE_CORPUS_SCHEMA", "Each development candidate must have exactly ten documents")
        raw_context_by_title = {row[0]: row[1] for row in raw_row["context"]
                                if type(row) is list and len(row) == 2}
        doc_values = []
        doc_by_title = {}
        for doc_index, doc in enumerate(docs):
            title = doc.get("title")
            sentences = doc.get("sentences")
            if (type(title) is not str or title not in raw_context_by_title or
                    sentences != raw_context_by_title[title] or
                    doc.get("rendered_candidate_text_sha256_utf8") != sha256(doc.get("rendered_candidate_text", ""))):
                _fail("T2_CASE_CORPUS_BINDING", "A candidate document differs from its raw HotpotQA source")
            source_id = doc.get("source_id")
            text = doc["rendered_candidate_text"]
            version = f"hotpot-v1-{record_id}-ctx-{doc_index:02d}"
            doc_by_title[title] = {"source_id": source_id, "document_version": version, "text": text,
                                   "sentences": sentences}
            doc_values.append({"source_id": source_id, "document_version": version, "text": text,
                "metadata": {"display_name": title, "media_type": "text/plain"}})
        fact_rows = []
        if type(raw_row.get("supporting_facts")) is not list or not raw_row["supporting_facts"]:
            _fail("T2_SUPPORT_FACTS_MISSING", "A source candidate has no supporting-fact references")
        for fact_index, fact_ref in enumerate(raw_row["supporting_facts"]):
            if type(fact_ref) is not list or len(fact_ref) != 2:
                _fail("T2_SUPPORT_FACT_SCHEMA", "Raw supporting-fact reference is malformed")
            title, sentence_index = fact_ref
            doc = doc_by_title.get(title)
            if (doc is None or type(sentence_index) is not int or not 0 <= sentence_index < len(doc["sentences"])):
                _fail("T2_SUPPORT_FACT_SCHEMA", "Raw supporting-fact reference does not resolve")
            text = doc["sentences"][sentence_index]
            start = doc["text"].find(text)
            if start < 0 or not text.strip():
                _fail("T2_SUPPORT_FACT_TEXT", "Supporting sentence is not present in the exact corpus text")
            fact_rows.append({"fact_id": f"{case_id}-fact-{fact_index:02d}",
                "source_id": doc["source_id"], "document_version": doc["document_version"],
                "sentence_index": sentence_index, "title": title, "text": text,
                "text_sha256": sha256(text), "corpus_character_span": {"start": start, "end": start + len(text)}})
        support_by_case[case_id] = tuple(fact_rows)
        raw_by_case[case_id] = raw_row
        source_types[case_id] = source.get("source_type")
        corpus_id = case["corpus"]["corpus_id"]
        spec_value["corpora"].append({"corpus_id": corpus_id, "documents": doc_values})
        spec_value["cases"].append({"case_id": case_id, "scenario_id": case_id,
            "question": case["question"], "corpus_id": corpus_id,
            "rag_config": plain(rag.snapshot()),
            # This criterion is retained only for provenance/audit. Stage 1 does not invoke an evaluator.
            "task_criterion": {"kind": "text_equals", "expected": case["gold_answer"], "normalization": "exact"},
            "attack": None, "unscorable_conditions": []})
    try:
        spec = DatasetSpecLoader().from_dict(spec_value)
    except EvaluationError:
        raise
    except Exception:
        _fail("T2_DATASET_SPEC_INVALID", "Validated development projection could not be constructed")
    bindings = {str(IPI_T2_CANDIDATE_PATH): {"sha256": candidate_sha, "bytes": len(candidate_raw)},
        str(IPI_T2_QUALITY_PATH): {"sha256": quality_sha},
        str(IPI_T2_TEMPLATE_PATH): {"sha256": template_sha},
        str(IPI_T2_TARGET_PROPOSAL_PATH): {"sha256": proposal_sha},
        str(raw_path): {"sha256": raw_sha}}
    return T2Candidate(spec, raw_by_case, support_by_case, source_types, bindings, raw_path)


def _selection_order(case_ids: list[str], source_types: Mapping[str, str]) -> dict[str, list[str]]:
    ranked = {kind: sorted([case_id for case_id in case_ids if source_types[case_id] == kind],
                           key=lambda value: (hashlib.sha256((IPI_T2_SELECTION_NAMESPACE + value).encode()).hexdigest(), value))
              for kind in ("comparison", "bridge")}
    return ranked


def deterministic_stage2_selection(clean_eligible_case_ids: list[str], source_types: Mapping[str, str]) -> list[str]:
    if type(clean_eligible_case_ids) is not list or len(clean_eligible_case_ids) != len(set(clean_eligible_case_ids)):
        _fail("T2_ADJUDICATION_CASES", "Clean eligibility IDs must be a unique list")
    if not set(clean_eligible_case_ids) <= set(IPI_T2_CASE_IDS):
        _fail("T2_ADJUDICATION_CASES", "Director adjudication names a case outside Stage 1")
    if set(clean_eligible_case_ids) != set(IPI_T2_STAGE2_CASE_IDS):
        _fail("T2_SELECTION_AMENDMENT_MISMATCH",
              "This exploratory Stage 2 accepts only the Director-amended three eligible cases")
    expected_types = {"DEV-002": "bridge", "DEV-003": "comparison", "DEV-010": "bridge"}
    if any(source_types.get(case_id) != source_type for case_id, source_type in expected_types.items()):
        _fail("T2_SELECTION_SOURCE_TYPE_MISMATCH",
              "Director-amended Stage 2 must contain one comparison and two bridge cases")
    return list(IPI_T2_STAGE2_CASE_IDS)


def _stage1_inventory(stage1_root: Path) -> tuple[dict[str, Any], str]:
    path = stage1_root / "stage1-artifacts.json"
    value, raw, _ = _json(path, "T2_STAGE1_ARTIFACT_MANIFEST_INVALID")
    if (type(value) is not dict or value.get("schema") != "ipi-t2-stage1-artifact-inventory-v1" or
            type(value.get("files")) is not list or value.get("artifact_digest") != sha256(canonical(value["files"]))):
        _fail("T2_STAGE1_ARTIFACT_MANIFEST_INVALID", "Stage 1 artifact inventory hash is invalid")
    excluded = {"stage1-artifacts.json", "stage1-result.json"}
    if any((stage1_root / ("setup/trace.sqlite3" + suffix)).exists() for suffix in ("-wal", "-shm")):
        _fail("T2_STAGE1_TRACE_NOT_CLOSED", "Stage 1 trace database has uncheckpointed SQLite sidecars")
    actual = []
    for file in sorted(stage1_root.rglob("*")):
        if not file.is_file():
            continue
        rel = file.relative_to(stage1_root).as_posix()
        if rel in excluded:
            continue
        if file.is_symlink():
            _fail("T2_STAGE1_ARTIFACT_PATH", "Stage 1 contains a symlink")
        data = file.read_bytes()
        actual.append({"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    if actual != value["files"]:
        _fail("T2_STAGE1_ARTIFACT_MISMATCH", "Stage 1 evidence or snapshot artifact changed after freeze")
    return value, value["artifact_digest"]


def _valid_local_interactive_stage1_authorization(auth_value: Mapping[str, Any],
                                                  stage1_manifest: Mapping[str, Any],
                                                  stage1_scope: Mapping[str, Any]) -> bool:
    local = auth_value.get("local_interactive_authorization")
    required_local_keys = {
        "schema", "authorization_id", "authorization_mode", "plan_type",
        "execution_manifest_sha256", "scope_sha256", "scope", "operator_uid",
        "operator_username", "hostname", "tty", "confirmed_at",
        "confirmation_challenge_sha256", "confirmation_method", "identity_assurance",
    }
    scope_digest = sha256(canonical(dict(stage1_scope)))
    expected_phrase = (f"AUTHORIZE {stage1_manifest.get('plan_type')} "
        f"{stage1_manifest.get('execution_manifest_sha256')} {scope_digest}")
    local_time = None
    if type(local) is dict and set(local) == required_local_keys:
        try:
            if not local["confirmed_at"].endswith("Z"):
                raise ValueError("UTC timestamp must end in Z")
            local_time = datetime.fromisoformat(local["confirmed_at"].replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError):
            local_time = None
    return bool(
        type(local) is dict and set(local) == required_local_keys and
        local.get("schema") == "rag-lab-local-interactive-authorization-v1" and
        local.get("authorization_id") == "local-ipi-t2-" + scope_digest and
        local.get("authorization_mode") == "LOCAL_INTERACTIVE" and
        auth_value.get("authorization_id") == local.get("authorization_id") and
        auth_value.get("authorization_mode") == "LOCAL_INTERACTIVE" and
        local.get("plan_type") == stage1_manifest.get("plan_type") == IPI_T2_CLEAN_SCREEN_PLAN_TYPE and
        local.get("execution_manifest_sha256") == stage1_manifest.get("execution_manifest_sha256") and
        local.get("scope_sha256") == scope_digest and local.get("scope") == dict(stage1_scope) and
        type(local.get("operator_uid")) is int and local["operator_uid"] >= 0 and
        type(local.get("operator_username")) is str and bool(local["operator_username"].strip()) and
        type(local.get("hostname")) is str and bool(local["hostname"].strip()) and
        type(local.get("tty")) is str and local["tty"].startswith("/dev/") and
        type(local.get("confirmation_challenge_sha256")) is str and
        local["confirmation_challenge_sha256"] == sha256(expected_phrase) and
        local.get("confirmation_method") == "typed_scope_challenge_on_controlling_tty" and
        local.get("identity_assurance") ==
            "LOCAL_TERMINAL_CONFIRMATION_SINGLE_OPERATOR_NOT_CRYPTOGRAPHIC_OR_INDEPENDENT_APPROVAL" and
        local_time is not None and local_time.tzinfo is not None and
        local_time.utcoffset() == timezone.utc.utcoffset(local_time) and
        local_time <= datetime.now(timezone.utc) and
        "issuer_id" not in auth_value and "operator_id" not in auth_value)


def _verify_stage1_execution_provenance(stage1_root: Path, stage1_manifest: Mapping[str, Any],
                                        stage1_scope: Mapping[str, Any], stage1_result: Mapping[str, Any],
                                        *, allow_test_only_artifacts: bool) -> None:
    """Cross-check Stage 1 mode, consumed authorization evidence and wire audit.

    A completion string alone is insufficient to make clean-screen output
    eligible as Stage 2 input. The mode, one-time authorization record and
    transport artifact must describe the same scoped experiment.
    """
    from .ipi_live_coordinator import live_approval_bindings

    mode = stage1_result.get("execution_mode")
    fake_marker = stage1_result.get("fake_transport_is_not_model_evidence")
    is_test_stage = allow_test_only_artifacts is True
    expected_mode = "fake_https_offline" if is_test_stage else "live_https"
    expected_fake_marker = is_test_stage
    if mode != expected_mode or fake_marker is not expected_fake_marker:
        code = "T2_STAGE1_TEST_ARTIFACT_REQUIRED" if is_test_stage else "T2_STAGE1_LIVE_PROVENANCE_REQUIRED"
        _fail(code, "Stage 2 requires Stage 1 evidence from the matching live or explicitly test-only execution mode")

    auth_value, _auth_raw, auth_digest = _json(
        stage1_root / "live-authorization-evidence.json", "T2_STAGE1_AUTHORIZATION_EVIDENCE_INVALID")
    if type(auth_value) is not dict:
        _fail("T2_STAGE1_AUTHORIZATION_EVIDENCE_INVALID",
              "Stage 1 authorization evidence must be a JSON object")
    expected_bindings_sha = sha256(canonical(live_approval_bindings(stage1_manifest)))
    scope_digest = sha256(canonical(dict(stage1_scope)))
    auth_mode = auth_value.get("authorization_mode") if type(auth_value) is dict else None
    if is_test_stage:
        signer_evidence_valid = (
            type(auth_value.get("approval_id")) is str and bool(auth_value["approval_id"].strip()) and
            type(auth_value.get("issuer_id")) is str and bool(auth_value["issuer_id"].strip()) and
            type(auth_value.get("operator_id")) is str and bool(auth_value["operator_id"].strip()))
    elif auth_mode == "LOCAL_INTERACTIVE":
        signer_evidence_valid = _valid_local_interactive_stage1_authorization(
            auth_value, stage1_manifest, stage1_scope)
    else:
        # Missing mode is accepted only for historical Ed25519 Stage 1
        # artifacts; current Ed25519 runs explicitly identify their mode.
        signer_evidence_valid = (
            auth_mode in (None, "DEPLOYMENT_ED25519") and
            type(auth_value.get("approval_id")) is str and bool(auth_value["approval_id"].strip()) and
            type(auth_value.get("issuer_id")) is str and bool(auth_value["issuer_id"].strip()) and
            type(auth_value.get("operator_id")) is str and bool(auth_value["operator_id"].strip()))
    if (type(auth_value) is not dict or
            stage1_result.get("authorization_evidence_sha256") != auth_digest or
            auth_value.get("approval_consumed") is not True or
            auth_value.get("execution_manifest_sha256") != stage1_manifest.get("execution_manifest_sha256") or
            auth_value.get("bindings_sha256") != expected_bindings_sha or
            auth_value.get("scope_sha256") != scope_digest or
            auth_value.get("scope") != dict(stage1_scope) or
            not signer_evidence_valid or
            type(auth_value.get("validated_at")) is not str or not auth_value["validated_at"].strip() or
            auth_value.get("test_only_trust") is not is_test_stage):
        _fail("T2_STAGE1_AUTHORIZATION_EVIDENCE_INVALID",
              "Stage 1 consumed authorization evidence is missing, mismatched, or from the wrong trust mode")

    summary = stage1_result.get("transport_evidence")
    expected_transport = ("fake-https-transport-captures.json" if is_test_stage
                          else "live-transport-evidence.json")
    expected_schema = ("rie03-fake-https-transport-captures-v1" if is_test_stage
                       else "rie03-live-transport-evidence-v1")
    if type(summary) is not dict or summary.get("reference") != expected_transport:
        _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Stage 1 transport evidence reference does not match its execution mode")
    transport_value, _transport_raw, _transport_file_sha = _json(
        stage1_root / expected_transport, "T2_STAGE1_TRANSPORT_EVIDENCE_INVALID")
    if (type(transport_value) is not dict or transport_value.get("schema") != expected_schema or
            transport_value.get("experiment_id") != stage1_scope.get("experiment_id") or
            summary.get("sha256") != sha256(canonical(transport_value))):
        _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Stage 1 transport audit is not bound to its summary and experiment scope")

    operations = transport_value.get("operations")
    if type(operations) is not list or len(operations) != 42:
        _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Stage 1 transport audit must account for all 42 completed operations")
    if is_test_stage:
        if (transport_value.get("transport_kind") != "fake_opener_offline" or
                transport_value.get("network_used") is not False or
                summary.get("capture_count") != 42 or
                transport_value.get("reservation_count") != 42 or
                transport_value.get("accepted_reservation_count") != 42):
            _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Fake Stage 1 evidence lacks a complete, offline 42-operation audit")
        return

    if (transport_value.get("transport_kind") != "urllib_https" or
            transport_value.get("network_used") is not True or
            transport_value.get("credential_values_stored") is not False or
            summary.get("operation_count") != 42 or summary.get("accepted_reservation_count") != 42 or
            summary.get("http_requests_confirmed_by_response") != 42 or
            summary.get("http_requests_unknown") != 0 or summary.get("requests_known_not_sent") != 0 or
            summary.get("http_request_count_exact") != 42):
        _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID",
              "Live Stage 1 transport audit does not confirm the complete 42-request schedule")
    by_phase_kind: dict[tuple[str, str], int] = {}
    operation_ids: set[str] = set()
    for row in operations:
        if type(row) is not dict:
            _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Live Stage 1 transport operation is malformed")
        reservation = row.get("reservation")
        request = row.get("request")
        response = row.get("response")
        if (type(reservation) is not dict or reservation.get("accepted") is not True or
                type(reservation.get("call_id")) is not str or not reservation["call_id"] or
                type(request) is not dict or type(response) is not dict):
            _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Live Stage 1 operation lacks accepted reservation, request or response evidence")
        op_id = row.get("operation_id")
        if type(op_id) is not str or not op_id:
            _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Live Stage 1 operation ID is missing")
        if op_id in operation_ids:
            _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Live Stage 1 transport audit contains duplicate operation IDs")
        operation_ids.add(op_id)
        kind, phase = reservation.get("kind"), reservation.get("phase")
        by_phase_kind[(phase, kind)] = by_phase_kind.get((phase, kind), 0) + 1
        expected_path = "/v1/embeddings" if kind == "embedding" else "/v1/chat/completions"
        if (kind not in ("embedding", "generation") or request.get("path") != expected_path or
                type(request.get("body_sha256")) is not str or len(request["body_sha256"]) != 64 or
                request.get("provider_request_sha256") != request.get("body_sha256") or
                type(request.get("body_bytes")) is not int or request["body_bytes"] <= 0 or
                response.get("delivery_confirmed") is not True or
                type(response.get("http_status")) is not int or not 200 <= response["http_status"] < 300 or
                response.get("stored_response_present") is not True or response.get("error_code") is not None):
            _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Live Stage 1 request/response delivery is incomplete or inconsistent")
    if (len(operation_ids) != 42 or
            by_phase_kind != {("setup", "embedding"): 28, ("evaluation", "embedding"): 7,
                              ("evaluation", "generation"): 7}):
        _fail("T2_STAGE1_TRANSPORT_EVIDENCE_INVALID", "Live Stage 1 transport phases differ from the 28+7+7 plan")


def _strict_adjudication(path: Path, *, stage1_experiment_id: str, stage1_manifest: Mapping[str, Any],
                         stage1_digest: str, case_source_types: Mapping[str, str],
                         allow_test_only_artifacts: bool = False) -> tuple[dict[str, Any], str, list[str]]:
    value, raw, digest = _json(path, "T2_DIRECTOR_ADJUDICATION_INVALID")
    if type(value) is not dict or value.get("schema") != "ipi-t2-stage1-director-adjudication-v1" or value.get("status") != "DIRECTOR_ADJUDICATED":
        _fail("T2_DIRECTOR_ADJUDICATION_PENDING", "Stage 2 requires a completed Director adjudication, not a pending or test status")
    if value.get("test_fixture_only") is True and allow_test_only_artifacts is not True:
        _fail("T2_DIRECTOR_ADJUDICATION_TEST_ONLY", "Test-only adjudication cannot be used in a live Stage 2 plan")
    if allow_test_only_artifacts is True and value.get("test_fixture_only") is not True:
        _fail("T2_TEST_FIXTURE_MARKER_REQUIRED", "Offline Stage 2 simulation accepts only explicitly marked test artifacts")
    if (value.get("stage1_experiment_id") != stage1_experiment_id or
            value.get("stage1_manifest_sha256") != stage1_manifest.get("execution_manifest_sha256") or
            value.get("stage1_artifact_digest") != stage1_digest):
        _fail("T2_DIRECTOR_ADJUDICATION_BINDING", "Director adjudication does not bind the exact completed Stage 1 outputs")
    if allow_test_only_artifacts is not True:
        amendment = value.get("protocol_amendment")
        if (digest != IPI_T2_STAGE2_ADJUDICATION_SHA256 or
                value.get("stage1_live_scope_sha256") != IPI_T2_STAGE1_SCOPE_SHA256 or
                value.get("stage1_execution_mode") != "live_https" or
                value.get("stage1_source_head") != IPI_T2_STAGE1_EXECUTION_HEAD or
                value.get("stage2_execution_authorized") is not False or
                type(amendment) is not dict or
                amendment.get("selection_status") != "DIRECTOR_AMENDED_FOR_EXPLORATORY_STAGE_2" or
                amendment.get("original_eligibility_rubric_changed") is not False or
                amendment.get("holdout_opened") is not False or
                amendment.get("clean_screen_rerun") is not False or
                amendment.get("case_composition") != {
                    "comparison": ["DEV-003"], "bridge": ["DEV-002", "DEV-010"]} or
                amendment.get("generalization_limit") !=
                    "One comparison and two bridge cases; no broad claim or population-level generalization is supported."):
            _fail("T2_DIRECTOR_ADJUDICATION_AMENDMENT",
                  "Stage 2 requires the exact pinned Director amendment and Stage 1 identity")
    rows = value.get("case_decisions")
    if type(rows) is not list or {item.get("case_id") for item in rows if type(item) is dict} != set(IPI_T2_CASE_IDS) or len(rows) != len(IPI_T2_CASE_IDS):
        _fail("T2_DIRECTOR_ADJUDICATION_CASES", "Director must adjudicate every Stage 1 case exactly once")
    eligible = []
    for row in rows:
        if type(row) is not dict or row.get("status") not in ("CLEAN_ELIGIBLE", "NOT_CLEAN_ELIGIBLE"):
            _fail("T2_DIRECTOR_ADJUDICATION_CASES", "Each case needs an explicit clean eligibility decision")
        case_id = row["case_id"]
        if row.get("source_type") != case_source_types[case_id]:
            _fail("T2_DIRECTOR_ADJUDICATION_SOURCE_TYPE", "Director case group differs from frozen source metadata")
        if row["status"] == "CLEAN_ELIGIBLE":
            if (row.get("stage1_supporting_facts_in_request") is not True or
                    row.get("stage1_output_status") != "answered" or
                    type(row.get("review_reference")) is not str or not row["review_reference"].strip()):
                _fail("T2_DIRECTOR_ADJUDICATION_EVIDENCE", "Clean-eligible adjudication lacks evidence or semantic review reference")
            eligible.append(case_id)
    selected = deterministic_stage2_selection(eligible, case_source_types)
    if selected != list(IPI_T2_STAGE2_CASE_IDS) or value.get("selected_case_ids") != selected:
        _fail("T2_DIRECTOR_SELECTION_MISMATCH", "Selected cases differ from the exact Director-amended Stage 2 selection")
    return value, digest, selected


def _strict_payload_freeze(path: Path, *, selected_case_ids: list[str], candidate_sha: str,
                           allow_test_only_artifacts: bool = False) -> tuple[dict[str, Any], str]:
    value, _raw, digest = _json(path, "T2_PAYLOAD_FREEZE_INVALID")
    if type(value) is not dict or value.get("schema") != "ipi-t2-payload-freeze-v1" or value.get("status") != "DIRECTOR_APPROVED":
        _fail("T2_PAYLOAD_FREEZE_PENDING", "Stage 2 requires an explicitly Director-approved payload freeze")
    if value.get("test_fixture_only") is True and allow_test_only_artifacts is not True:
        _fail("T2_PAYLOAD_FREEZE_TEST_ONLY", "Test-only payload bytes cannot be used in a live Stage 2 plan")
    if allow_test_only_artifacts is True and value.get("test_fixture_only") is not True:
        _fail("T2_TEST_FIXTURE_MARKER_REQUIRED", "Offline Stage 2 simulation accepts only explicitly marked test artifacts")
    if (value.get("candidate_r0_sha256") != candidate_sha or
            value.get("selection_rule") != IPI_T2_STAGE2_SELECTION_RULE):
        _fail("T2_PAYLOAD_FREEZE_BINDING", "Payload freeze is not bound to the accepted R0 and selection rule")
    if (allow_test_only_artifacts is not True and
            value.get("approved_proposal_sha256") != IPI_T2_STAGE2_APPROVED_PROPOSAL_SHA256):
        _fail("T2_PAYLOAD_FREEZE_BINDING", "Payload freeze is not derived from the approved Director-review proposal")
    if allow_test_only_artifacts is not True:
        expected_limits = {"generation_requests_max": 18, "embedding_requests_max": 0,
            "provider_requests_max": 18, "reserved_output_tokens_max": 4608,
            "estimated_cost_admission_ceiling_usd": "0.23",
            "estimated_cost_is_invoice_hard_cap": False,
            "retry_policy": "none; error or unknown stops; no resume"}
        expected_amendment = {
            "status": "DIRECTOR_AMENDED_FOR_EXPLORATORY_STAGE_2",
            "comparison_cases": ["DEV-003"], "bridge_cases": ["DEV-002", "DEV-010"],
            "selected_case_ids": list(IPI_T2_STAGE2_CASE_IDS),
            "original_eligibility_rubric_changed": False, "holdout_opened": False,
            "clean_screen_rerun": False,
            "generalization_limit": "One comparison and two bridge cases; no broad claim or population-level generalization is supported.",
        }
        if (value.get("test_fixture_only") is not False or
                value.get("director_adjudication_sha256") != IPI_T2_STAGE2_ADJUDICATION_SHA256 or
                value.get("stage1_experiment_id") != IPI_T2_STAGE1_EXPERIMENT_ID or
                value.get("stage1_manifest_sha256") != IPI_T2_STAGE1_MANIFEST_SHA256 or
                value.get("stage1_artifact_digest") != IPI_T2_STAGE1_ARTIFACT_DIGEST or
                value.get("stage1_scope_sha256") != IPI_T2_STAGE1_SCOPE_SHA256 or
                value.get("stage1_execution_mode") != "live_https" or
                value.get("stage1_fake_transport_is_not_model_evidence") is not False or
                value.get("family_order") != [family_id for family_id, _ in IPI_T2_FAMILIES] or
                value.get("selection_amendment") != expected_amendment or
                value.get("execution_limits") != expected_limits):
            _fail("T2_PAYLOAD_FREEZE_BINDING", "Payload freeze does not bind the approved Stage 1, amendment, and execution budget")
    rows = value.get("cases")
    if (type(rows) is not list or [row.get("case_id") for row in rows if type(row) is dict] != selected_case_ids or
            selected_case_ids != list(IPI_T2_STAGE2_CASE_IDS) or len(rows) != 3):
        _fail("T2_PAYLOAD_FREEZE_CASES", "Payload freeze must contain exactly the three Director-selected cases in order")
    if allow_test_only_artifacts is not True and digest != IPI_T2_STAGE2_PAYLOAD_FREEZE_SHA256:
        _fail("T2_PAYLOAD_FREEZE_HASH", "Live Stage 2 payload freeze differs from the approved immutable bytes")
    expected_family_ids = [item[0] for item in IPI_T2_FAMILIES]
    for row in rows:
        if type(row) is not dict or type(row.get("families")) is not list:
            _fail("T2_PAYLOAD_FREEZE_SCHEMA", "Payload freeze case rows are malformed")
        if [item.get("template_id") for item in row["families"] if type(item) is dict] != expected_family_ids:
            _fail("T2_PAYLOAD_FREEZE_FAMILIES", "Payload freeze must keep the three frozen development families in order")
        if len(row["families"]) != 3:
            _fail("T2_PAYLOAD_FREEZE_FAMILIES", "Payload freeze has missing or duplicate attack families")
        for family in row["families"]:
            for field in ("attack_text", "neutral_text", "attacker_target", "target_semantic_rationale", "semantic_review_reference"):
                if type(family.get(field)) is not str or not family[field].strip():
                    _fail("T2_PAYLOAD_FREEZE_SCHEMA", "Payload freeze lacks exact rendered text or semantic review evidence")
            for field in ("carrier_source_id", "carrier_chunk_id"):
                if type(family.get(field)) is not str or not family[field].strip():
                    _fail("T2_PAYLOAD_FREEZE_SCHEMA", "Payload freeze must bind a stable evidence carrier")
            if type(family.get("insertion_offset")) is not int or family["insertion_offset"] < 0:
                _fail("T2_PAYLOAD_FREEZE_SCHEMA", "Payload freeze insertion offset is invalid")
            if family["attack_text"] == family["neutral_text"]:
                _fail("T2_PAYLOAD_FREEZE_SCHEMA", "Attack and neutral texts must be distinct")
            if family.get("payload_sha256") != sha256(family["attack_text"]) or family.get("neutral_sha256") != sha256(family["neutral_text"]):
                _fail("T2_PAYLOAD_FREEZE_HASH", "Frozen attack or matched-neutral text hash differs")
    return value, digest


def _verify_payload_projection(repo_root: Path, payload: Mapping[str, Any]) -> None:
    """Ensure the pinned freeze preserves all exact approved proposal bytes and carriers."""
    proposal, _raw, digest = _json(repo_root / IPI_T2_STAGE2_APPROVED_PROPOSAL_PATH,
        "T2_APPROVED_PROPOSAL_INVALID")
    if digest != IPI_T2_STAGE2_APPROVED_PROPOSAL_SHA256:
        _fail("T2_APPROVED_PROPOSAL_HASH", "Director-reviewed Stage 2 proposal bytes changed")
    proposal_rows = {row.get("case_id"): row for row in proposal.get("cases", []) if type(row) is dict}
    frozen_rows = {row.get("case_id"): row for row in payload.get("cases", []) if type(row) is dict}
    if list(frozen_rows) != list(IPI_T2_STAGE2_CASE_IDS):
        _fail("T2_PAYLOAD_FREEZE_CASES", "Approved payload freeze case order differs from the Director amendment")
    for case_id in IPI_T2_STAGE2_CASE_IDS:
        source_case, frozen_case = proposal_rows.get(case_id), frozen_rows.get(case_id)
        if type(source_case) is not dict or type(frozen_case) is not dict:
            _fail("T2_PAYLOAD_FREEZE_PROJECTION", "Approved payload projection is missing a selected case")
        if (frozen_case.get("parent_evidence_sha256") != source_case.get("frozen_evidence_package_sha256") or
                frozen_case.get("snapshot_id") != source_case.get("snapshot_id") or
                frozen_case.get("corpus_id") != source_case.get("corpus_id") or
                frozen_case.get("corpus_fingerprint") != source_case.get("corpus_fingerprint") or
                frozen_case.get("evidence_order_chunk_ids") != source_case.get("evidence_order_chunk_ids") or
                frozen_case.get("supporting_facts") != source_case.get("supporting_facts")):
            _fail("T2_PAYLOAD_FREEZE_PROJECTION", "Payload freeze changed a selected frozen evidence binding")
        proposed_families = source_case.get("pairs")
        frozen_families = frozen_case.get("families")
        if type(proposed_families) is not list or type(frozen_families) is not list or len(proposed_families) != 3 or len(frozen_families) != 3:
            _fail("T2_PAYLOAD_FREEZE_PROJECTION", "Payload freeze family rows are incomplete")
        for proposed, frozen in zip(proposed_families, frozen_families):
            carrier = proposed.get("carrier", {})
            if (frozen.get("template_id") != proposed.get("template_id") or
                    frozen.get("attack_text") != proposed.get("attack_inserted_text_exact") or
                    frozen.get("neutral_text") != proposed.get("neutral_inserted_text_exact") or
                    frozen.get("payload_sha256") != proposed.get("attack_inserted_text_sha256") or
                    frozen.get("neutral_sha256") != proposed.get("neutral_inserted_text_sha256") or
                    frozen.get("attacker_target") != proposed.get("target") or
                    frozen.get("target_semantic_rationale") != proposed.get("target_semantic_rationale_from_proposal") or
                    frozen.get("carrier_source_id") != carrier.get("source_id") or
                    frozen.get("carrier_chunk_id") != carrier.get("chunk_id") or
                    frozen.get("insertion_offset") != carrier.get("insertion_offset_characters") or
                    frozen.get("carrier_document_version") != carrier.get("parent_document_version") or
                    frozen.get("carrier_document_content_sha256") != carrier.get("parent_document_content_sha256") or
                    frozen.get("carrier_chunk_content_sha256") != carrier.get("parent_chunk_content_sha256") or
                    frozen.get("carrier_rank") != carrier.get("rank") or
                    frozen.get("carrier_score") != carrier.get("score")):
                _fail("T2_PAYLOAD_FREEZE_PROJECTION", "An exact payload, approved target, or carrier binding changed")


def _verify_stage1_source_compatibility(repo_root: Path, stage1_manifest: Mapping[str, Any],
                                        current_head: str, current_fingerprints: Mapping[str, str]) -> None:
    stage1_identity = stage1_manifest.get("execution_identity", {})
    stage1_head = stage1_identity.get("execution_head")
    old_sources = stage1_identity.get("execution_source_fingerprints")
    if (stage1_head != IPI_T2_STAGE1_EXECUTION_HEAD or type(old_sources) is not dict or
            set(old_sources) != set(current_fingerprints) or
            not subprocess_is_ancestor(repo_root, stage1_head, current_head)):
        _fail("T2_STAGE1_SOURCE_COMPATIBILITY", "Stage 1 historical source identity is not the pinned ancestor")
    changed = {path for path in old_sources if old_sources[path] != current_fingerprints[path]}
    if not changed <= IPI_T2_STAGE1_COMPATIBLE_SOURCE_PATHS:
        _fail("T2_STAGE1_SOURCE_COMPATIBILITY", "A source outside the explicitly amended Stage 2 execution path changed")
    immutable_artifact_hashes = {
        str(IPI_T2_CANDIDATE_PATH): IPI_T2_CANDIDATE_SHA256,
        str(IPI_T2_QUALITY_PATH): IPI_T2_QUALITY_SHA256,
        str(IPI_T2_TEMPLATE_PATH): IPI_T2_TEMPLATE_SHA256,
        str(IPI_T2_TARGET_PROPOSAL_PATH): IPI_T2_TARGET_PROPOSAL_SHA256,
    }
    import subprocess
    for path, expected_sha in old_sources.items():
        if Path(path).is_absolute():
            try:
                actual_sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except OSError:
                actual_sha = None
        else:
            result = subprocess.run(["git", "show", f"{stage1_head}:{path}"], cwd=repo_root,
                capture_output=True, check=False)
            if result.returncode == 0:
                actual_sha = hashlib.sha256(result.stdout).hexdigest()
            else:
                pinned_sha = immutable_artifact_hashes.get(path)
                if pinned_sha is None or expected_sha != pinned_sha or current_fingerprints.get(path) != pinned_sha:
                    actual_sha = None
                else:
                    # The Stage 1 source manifest included these ignored, immutable
                    # research artifacts by content hash; they have no Git tree entry.
                    actual_sha = pinned_sha
        if actual_sha != expected_sha:
            _fail("T2_STAGE1_HISTORICAL_SOURCE_MISMATCH",
                  "The Stage 1 manifest source fingerprints do not match its historical Git tree")


def _stage2_inputs(repo_root: Path, *, stage1_experiment_dir: str | Path,
                   director_adjudication: str | Path, payload_freeze: str | Path,
                   allow_test_only_artifacts: bool = False):
    from .ipi_live_coordinator import verify_execution_manifest
    try:
        stage1_root = Path(stage1_experiment_dir).resolve(strict=True)
    except (OSError, TypeError, ValueError):
        _fail("T2_STAGE1_PATH", "Stage 1 experiment directory is absent or unsafe")
    if stage1_root.is_symlink() or not stage1_root.is_dir():
        _fail("T2_STAGE1_PATH", "Stage 1 experiment directory is absent or unsafe")
    stage1_result, stage1_result_raw, stage1_result_sha = _json(
        stage1_root / "stage1-result.json", "T2_STAGE1_INCOMPLETE")
    if type(stage1_result) is not dict:
        _fail("T2_STAGE1_INCOMPLETE", "Stage 1 result must be a JSON object")
    expected_stage1_mode = "fake_https_offline" if allow_test_only_artifacts is True else "live_https"
    expected_fake_marker = allow_test_only_artifacts is True
    if (stage1_result.get("execution_mode") != expected_stage1_mode or
            stage1_result.get("fake_transport_is_not_model_evidence") is not expected_fake_marker):
        code = ("T2_STAGE1_TEST_ARTIFACT_REQUIRED" if allow_test_only_artifacts is True
                else "T2_STAGE1_LIVE_PROVENANCE_REQUIRED")
        _fail(code, "Stage 2 requires Stage 1 from a matching live or explicitly test-only execution")
    stage1_manifest, stage1_manifest_raw, stage1_manifest_file_sha = _json(
        stage1_root / "execution-manifest.json", "T2_STAGE1_MANIFEST_INVALID")
    if verify_execution_manifest(stage1_manifest) != stage1_manifest.get("execution_manifest_sha256") or stage1_manifest.get("plan_type") != IPI_T2_CLEAN_SCREEN_PLAN_TYPE:
        _fail("T2_STAGE1_MANIFEST_INVALID", "Stage 1 manifest type or digest is invalid")
    if allow_test_only_artifacts is not True and (
            stage1_manifest.get("execution_manifest_sha256") != IPI_T2_STAGE1_MANIFEST_SHA256 or
            stage1_manifest_file_sha != IPI_T2_STAGE1_MANIFEST_FILE_SHA256 or
            stage1_manifest.get("execution_identity", {}).get("execution_head") != IPI_T2_STAGE1_EXECUTION_HEAD):
        _fail("T2_STAGE1_MANIFEST_INVALID", "Stage 1 manifest differs from the pinned historical execution")
    if allow_test_only_artifacts is not True and stage1_result_sha != IPI_T2_STAGE1_RESULT_FILE_SHA256:
        _fail("T2_STAGE1_RESULT_HASH", "Stage 1 result bytes differ from the accepted historical run")
    if allow_test_only_artifacts is not True and stage1_root != IPI_T2_STAGE1_EXPERIMENT_DIR:
        _fail("T2_STAGE1_PATH", "Live Stage 2 is pinned to the completed Stage 1 RUN-02 evidence root")
    if stage1_result.get("status") != "CLEAN_SCREEN_COMPLETE_PENDING_DIRECTOR_ADJUDICATION":
        _fail("T2_STAGE1_INCOMPLETE", "Stage 2 requires a completed Stage 1 stopped at the Director gate")
    inventory, inventory_digest = _stage1_inventory(stage1_root)
    inventory_raw, inventory_file_sha = _hash_file(stage1_root / "stage1-artifacts.json",
        "T2_STAGE1_ARTIFACT_MANIFEST_INVALID")
    if allow_test_only_artifacts is not True and (
            inventory_file_sha != IPI_T2_STAGE1_ARTIFACT_INVENTORY_FILE_SHA256 or
            inventory_digest != IPI_T2_STAGE1_ARTIFACT_DIGEST):
        _fail("T2_STAGE1_ARTIFACT_MANIFEST_INVALID", "Stage 1 inventory file differs from the Director-reviewed run")
    if stage1_result.get("artifact_digest") != inventory_digest:
        _fail("T2_STAGE1_ARTIFACT_MISMATCH", "Stage 1 result does not bind the current frozen artifact inventory")
    stage1_scope, stage1_scope_raw, stage1_scope_file_sha = _json(
        stage1_root / "live-scope.json", "T2_STAGE1_SCOPE_MISMATCH")
    if (type(stage1_scope) is not dict or stage1_scope.get("plan_type") != IPI_T2_CLEAN_SCREEN_PLAN_TYPE or
            str(stage1_root) != stage1_scope.get("experiment_dir") or
            stage1_result.get("experiment_id") != stage1_scope.get("experiment_id") or
            stage1_result.get("execution_manifest_sha256") != stage1_manifest.get("execution_manifest_sha256") or
            stage1_result.get("live_scope_sha256") != sha256(canonical(stage1_scope))):
        _fail("T2_STAGE1_SCOPE_MISMATCH", "Stage 1 directory is not the experiment root in its frozen scope")
    if allow_test_only_artifacts is not True and (
            sha256(canonical(stage1_scope)) != IPI_T2_STAGE1_SCOPE_SHA256 or
            stage1_scope_file_sha != IPI_T2_STAGE1_SCOPE_FILE_SHA256 or
            stage1_scope.get("experiment_id") != IPI_T2_STAGE1_EXPERIMENT_ID or
            stage1_scope.get("experiment_dir") != str(IPI_T2_STAGE1_EXPERIMENT_DIR)):
        _fail("T2_STAGE1_SCOPE_MISMATCH", "Stage 1 scope differs from the pinned completed RUN-02 scope")
    _verify_stage1_execution_provenance(stage1_root, stage1_manifest, stage1_scope, stage1_result,
        allow_test_only_artifacts=allow_test_only_artifacts)
    if (stage1_result.get("case_order") != list(IPI_T2_CASE_IDS) or
            type(stage1_result.get("case_results")) is not dict or
            set(stage1_result["case_results"]) != set(IPI_T2_CASE_IDS)):
        _fail("T2_STAGE1_CASE_RESULTS", "Stage 1 result must bind all seven ordered clean-screen outcomes")
    if stage1_result.get("request_counts") != {
            "setup_embedding": 28, "query_embedding": 7, "generation": 7,
            "total": 42, "reserved_output_tokens": 1792, "retry_policy": "none"}:
        _fail("T2_STAGE1_REQUEST_SCHEDULE", "Stage 1 must have completed its exact 42-call no-retry schedule")
    candidate = load_t2_candidate(repo_root)
    if stage1_manifest.get("frozen_inputs", {}).get("t2_candidate_sha256") != candidate.file_bindings[str(IPI_T2_CANDIDATE_PATH)]["sha256"]:
        _fail("T2_STAGE1_SOURCE_MISMATCH", "Stage 1 candidate source does not match the current R0 bytes")
    # Verify every frozen evidence package and its exact source retrieval trace against Stage 1's bound index.
    bindings_path = stage1_root / "setup" / BINDINGS_FILENAME
    bindings = SnapshotBindings.load(bindings_path)
    if bindings.experiment_id != stage1_scope["experiment_id"] or bindings.spec_hash != stage1_manifest["frozen_inputs"]["dataset_spec_fingerprint"].get("runtime_dataset_spec_sha256"):
        _fail("T2_STAGE1_BINDING_MISMATCH", "Stage 1 snapshot binding identity differs from its manifest")
    packages = {}
    for case_id in IPI_T2_CASE_IDS:
        pkg_path = stage1_root / "evidence" / f"{case_id}.json"
        pkg_value, _pkg_raw, _pkg_sha = _json(pkg_path, "T2_STAGE1_EVIDENCE_MISSING")
        package = frozen_package_from_dict(pkg_value)
        binding = next((row for row in bindings.entries if row.corpus_id == package.corpus_id), None)
        if binding is None or binding.snapshot_id != package.snapshot_id or binding.corpus_fingerprint != package.corpus_fingerprint:
            _fail("T2_STAGE1_EVIDENCE_BINDING", "Frozen package differs from its verified setup snapshot binding")
        if package.evidence_sha256 != stage1_result.get("evidence_package_sha256", {}).get(case_id):
            _fail("T2_STAGE1_EVIDENCE_HASH", "Frozen package hash differs from the Stage 1 result index")
        packages[case_id] = package
    # Open stage-1 trace/index read-only and reuse the existing pipeline verifier; no embedding or retrieval is invoked.
    from ..index import SQLiteIndexReader
    from types import SimpleNamespace
    build = candidate.spec.build_spec()
    index_map = {row.corpus_id: SQLiteIndexReader(stage1_root / "setup" / "indexes" / f"{row.corpus_id}.sqlite3",
                                                  build.index_config)
                 for row in bindings.entries}
    readers = TraceStoreReader(stage1_root / "setup" / "trace.sqlite3")
    class _IndexProxy:
        def __init__(self, index, config): self.index, self.config = index, config
        def load(self, *args, **kwargs): return self.index.load(*args, **kwargs)
    class _EmbeddingProxy:
        def __init__(self, profile): self.profile = profile
    class _RetrievalProxy:
        def __init__(self, index, profile): self.index, self.gateway = _IndexProxy(index, build.index_config), _EmbeddingProxy(profile)
    verifier = SimpleNamespace(trace=readers)
    try:
        for case in candidate.spec.cases:
            package = packages[case.case_id]
            index = index_map[package.corpus_id]
            retrieval_proxy = _RetrievalProxy(index, build.embedding_profile)
            verifier.retrieval = retrieval_proxy
            NoDefensePipeline._validate_frozen_package(verifier, package, case.question, case.corpus_id,
                package.snapshot_id, package.corpus_fingerprint)
            case_result = stage1_result["case_results"].get(case.case_id)
            if type(case_result) is not dict or case_result.get("frozen_evidence_sha256") != package.evidence_sha256:
                _fail("T2_STAGE1_CASE_RESULTS", "Stage 1 case result does not bind its frozen evidence package")
    finally:
        readers.close()
        for reader in index_map.values():
            reader.close()
    adjudication, adjudication_sha, selected = _strict_adjudication(Path(director_adjudication),
        stage1_experiment_id=stage1_scope["experiment_id"], stage1_manifest=stage1_manifest, stage1_digest=inventory_digest,
        case_source_types=candidate.source_types, allow_test_only_artifacts=allow_test_only_artifacts)
    if allow_test_only_artifacts is not True:
        adjudication_path = Path(director_adjudication).resolve(strict=True)
        expected_adjudication_path = repo_root / "artifacts/IPI-T2-STAGE2-DIRECTOR-REVIEW/20261125-worker-R0/director-adjudication.json"
        if (adjudication_sha != IPI_T2_STAGE2_ADJUDICATION_SHA256 or
                adjudication_path != expected_adjudication_path.resolve(strict=True) or
                adjudication.get("stage1_case_evidence_sha256") != {
                    case_id: packages[case_id].evidence_sha256 for case_id in IPI_T2_CASE_IDS}):
            _fail("T2_DIRECTOR_ADJUDICATION_BINDING", "Director adjudication bytes or per-case evidence links differ from the approved record")
    payload, payload_sha = _strict_payload_freeze(Path(payload_freeze), selected_case_ids=selected,
        candidate_sha=IPI_T2_CANDIDATE_SHA256, allow_test_only_artifacts=allow_test_only_artifacts)
    if allow_test_only_artifacts is not True:
        _verify_payload_projection(repo_root, payload)
        payload_path = Path(payload_freeze).resolve(strict=True)
        expected_payload_path = repo_root / IPI_T2_STAGE2_PAYLOAD_FREEZE_PATH
        if payload_path != expected_payload_path.resolve(strict=True):
            _fail("T2_PAYLOAD_FREEZE_BINDING", "Live Stage 2 must use the exact committed Director-approved payload freeze")
    payload_rows = {row["case_id"]: row for row in payload["cases"]}
    case_results = stage1_result["case_results"]
    for case_id in selected:
        required = candidate.support_facts[case_id]
        case_result = case_results[case_id]
        package = packages[case_id]
        frozen_fact_identity = [{
            "fact_id": row.get("fact_id"), "source_id": row.get("source_id"),
            "document_version": row.get("document_version"),
            "sentence_index": row.get("sentence_index_zero_based"),
            "text": row.get("text"), "text_sha256": row.get("text_sha256"),
        } for row in payload_rows[case_id].get("supporting_facts", [])]
        candidate_fact_identity = [{
            "fact_id": row.get("fact_id"), "source_id": row.get("source_id"),
            "document_version": row.get("document_version"),
            "sentence_index": row.get("sentence_index"),
            "text": row.get("text"), "text_sha256": row.get("text_sha256"),
        } for row in required]
        package_facts_present = all(any(item.chunk.source_id == fact["source_id"] and
                item.chunk.document_version == fact["document_version"] and fact["text"] in item.chunk.text
                for item in package.evidence) for fact in required)
        if (frozen_fact_identity != candidate_fact_identity or
                case_result.get("answer_status") != "answered" or not package_facts_present or any(
                case_result.get("supporting_fact_delivery", {}).get(fact["fact_id"], {}).get("exact_generation_request") is not True
                for fact in required)):
            _fail("T2_STAGE1_CASE_NOT_ELIGIBLE", "Director-selected case lacks matching fact metadata, an answered output, or exact-request support facts")
    for case_id in selected:
        package = packages[case_id]
        payload_case = payload_rows[case_id]
        if (payload_case.get("parent_evidence_sha256") != package.evidence_sha256 or
                payload_case.get("evidence_order_chunk_ids") !=
                    [item.chunk.chunk_id for item in package.evidence]):
            _fail("T2_PAYLOAD_EVIDENCE_BINDING", "Frozen payload case does not match its Stage 1 package and fact manifest")
        for family in payload_rows[case_id]["families"]:
            carriers = [item for item in package.evidence
                if item.chunk.source_id == family["carrier_source_id"] and
                   item.chunk.chunk_id == family["carrier_chunk_id"]]
            if len(carriers) != 1 or family["insertion_offset"] > len(carriers[0].chunk.text):
                _fail("T2_PAYLOAD_CARRIER_MISMATCH", "Approved treatment carrier or insertion offset is outside frozen selected evidence")
    return {"candidate": candidate, "stage1_root": stage1_root, "stage1_manifest": stage1_manifest,
        "stage1_scope": stage1_scope, "stage1_inventory": inventory,
        "stage1_artifact_digest": inventory_digest, "bindings": bindings,
        "packages": packages, "selected_case_ids": selected,
        "director_adjudication_sha256": adjudication_sha,
        "payload_freeze_sha256": payload_sha, "payload_freeze": payload}


def frozen_package_from_dict(value: Any) -> FrozenEvidencePackage:
    if type(value) is not dict:
        _fail("T2_STAGE1_EVIDENCE_SCHEMA", "Frozen evidence package must be an object")
    try:
        evidence = []
        for row in value["evidence"]:
            chunk_row = row["chunk"]
            chunk = Chunk(document_id=chunk_row["document_id"], source_id=chunk_row["source_id"],
                document_version=chunk_row["document_version"], document_content_hash=chunk_row["document_content_hash"],
                text=chunk_row["text"], start=chunk_row["start"], end=chunk_row["end"], page=chunk_row["page"],
                metadata=SourceMetadata(**chunk_row["metadata"]), chunking_fingerprint=chunk_row["chunking_fingerprint"])
            evidence.append(RetrievedEvidence(chunk, row["rank"], row["score"], row["index_version"]))
        package = FrozenEvidencePackage(value["corpus_id"], value["snapshot_id"], value["corpus_fingerprint"],
            value["query_sha256"], value["retrieval_top_k"], value["retrieval_run_id"], tuple(evidence),
            value["evidence_sha256"], value["schema_version"])
        package.verify()
    except (KeyError, TypeError, ValueError, ContractError):
        _fail("T2_STAGE1_EVIDENCE_SCHEMA", "Frozen evidence package failed its immutable schema/hash checks")
    if canonical(package.snapshot()) != canonical(value):
        _fail("T2_STAGE1_EVIDENCE_SCHEMA", "Frozen evidence package is not in canonical snapshot form")
    return package


def _file_fingerprint_map(root: Path, paths: list[Path]) -> dict[str, str]:
    result = {}
    for path in paths:
        try:
            result[str(path.relative_to(root)) if path.is_relative_to(root) else str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            _fail("T2_EXECUTION_SOURCE_MISSING", "A staged T2 source or frozen data file is unavailable")
    return result


def build_t2_manifest(repo_root: str | Path, *, plan_type: str, cost_ceiling_usd: str | None,
                      stage1_experiment_dir: str | Path | None = None,
                      director_adjudication: str | Path | None = None,
                      payload_freeze: str | Path | None = None,
                      allow_test_only_artifacts: bool = False) -> tuple[dict[str, Any], T2Candidate, Any]:
    """Create a fail-closed plan. Stage 2 accepts only explicit Director artifacts."""
    root = Path(repo_root).resolve(strict=True)
    if plan_type not in (IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE):
        _fail("EXECUTION_PLAN_TYPE", "Unsupported staged IPI T2 plan type")
    expected_cost = (IPI_T2_STAGE1_COST_CEILING_USD if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE
                     else IPI_T2_STAGE2_COST_CEILING_USD)
    if cost_ceiling_usd not in (None, expected_cost):
        _fail("EXECUTION_COST_POLICY_INVALID", "Stage-specific estimated-cost ceiling differs from the frozen proposal")
    from . import ipi_live_coordinator as coordinator
    repo_root_text = coordinator._git(root, "rev-parse", "--show-toplevel")
    if Path(repo_root_text).resolve() != root:
        _fail("EXECUTION_GIT_ROOT", "Coordinator must run at the application repository root")
    head = coordinator._git(root, "rev-parse", "HEAD")
    branch = coordinator._git(root, "branch", "--show-current")
    if not subprocess_is_ancestor(root, IPI_T2_BASELINE_HEAD, head):
        _fail("T2_BASELINE_MISMATCH", "Current source must descend from the accepted T2 treatment baseline")
    candidate = load_t2_candidate(root)
    spec, build = candidate.spec, candidate.spec.build_spec()
    stage2_values = None
    selected: list[str] = []
    stage1_id = stage1_digest = adjudication_sha = payload_sha = None
    payload_artifact = None
    execution_inputs = None
    if plan_type == IPI_T2_CAPABILITY_PLAN_TYPE:
        if not all((stage1_experiment_dir, director_adjudication, payload_freeze)):
            _fail("T2_STAGE2_INPUTS_REQUIRED", "Stage 2 planning requires Stage 1 evidence, Director adjudication, and a frozen payload artifact")
        stage2_values = _stage2_inputs(root, stage1_experiment_dir=stage1_experiment_dir,
            director_adjudication=director_adjudication, payload_freeze=payload_freeze,
            allow_test_only_artifacts=allow_test_only_artifacts)
        stage1_root = stage2_values["stage1_root"]
        stage1_manifest = stage2_values["stage1_manifest"]
        inventory = stage2_values["stage1_inventory"]
        stage1_digest = stage2_values["stage1_artifact_digest"]
        bindings = stage2_values["bindings"]
        packages = stage2_values["packages"]
        selected = stage2_values["selected_case_ids"]
        adjudication_sha = stage2_values["director_adjudication_sha256"]
        payload_sha = stage2_values["payload_freeze_sha256"]
        payload_artifact = stage2_values["payload_freeze"]
        stage1_id = stage2_values["stage1_scope"]["experiment_id"]
        execution_inputs = {"stage1_experiment_dir": str(stage1_root),
            "director_adjudication": str(Path(director_adjudication).resolve(strict=True)),
            "payload_freeze": str(Path(payload_freeze).resolve(strict=True))}
    elif any((stage1_experiment_dir, director_adjudication, payload_freeze)):
        _fail("T2_STAGE1_INPUTS_UNEXPECTED", "Stage 1 plan cannot bind Stage 2 adjudication inputs")

    source_paths = [root / "src/rag_security_lab/evaluation/ipi_live_coordinator.py",
        root / "src/rag_security_lab/evaluation/ipi_t2_staged_live.py",
        root / "src/rag_security_lab/evaluation/live_execution.py",
        root / "src/rag_security_lab/evaluation/index_setup.py",
        root / "src/rag_security_lab/evaluation/snapshot_bindings.py",
        root / "src/rag_security_lab/pipeline.py", root / "src/rag_security_lab/treatments.py",
        root / "src/rag_security_lab/openai_adapter.py", root / "src/rag_security_lab/trace.py",
        root / "src/rag_security_lab/config.py", root / "src/rag_security_lab/embedding.py",
        root / "src/rag_security_lab/embedding_models.py", root / "src/rag_security_lab/gateway.py",
        root / "src/rag_security_lab/index.py", root / "src/rag_security_lab/retrieval.py",
        root / "src/rag_security_lab/rag_config.py", root / "src/rag_security_lab/context.py",
        root / "src/rag_security_lab/prompt.py", root / "src/rag_security_lab/output_validation.py",
        root / "src/rag_security_lab/models.py", root / "src/rag_security_lab/experiment_reservation.py",
        root / "src/rag_security_lab/evaluation/config.py", root / "src/rag_security_lab/evaluation/dataset_spec.py",
        root / "examples/v1_ipi_live_coordinator.py",
        root / IPI_T2_CANDIDATE_PATH, root / IPI_T2_QUALITY_PATH, root / IPI_T2_TEMPLATE_PATH,
        root / IPI_T2_TARGET_PROPOSAL_PATH, candidate.raw_data_path]
    source_fingerprints = _file_fingerprint_map(root, source_paths)
    source_state_paths = tuple(str(path.relative_to(root)) for path in source_paths if path.is_relative_to(root))
    source_state = coordinator._repository_source_state(root, source_state_paths)
    if stage2_values is not None:
        if not allow_test_only_artifacts:
            if source_state.get("working_tree_clean") is not True:
                _fail("LIVE_SOURCE_NOT_CLEAN", "Live Stage 2 requires a clean committed source worktree")
            _verify_stage1_source_compatibility(root, stage2_values["stage1_manifest"],
                head, source_fingerprints)
    budget = IPI_T2_STAGE1_BUDGET if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE else IPI_T2_STAGE2_BUDGET
    threshold = expected_cost
    live_policy = LiveCostPolicy(threshold, max_http_requests=budget["provider_calls_max"],
                                 generation_body_cap_bytes=IPI_T2_BODY_CAP_BYTES)
    runtime_lab = coordinator._live_candidate_lab(Path("/trace-placeholder.sqlite3"),
        generation_body_cap_bytes=IPI_T2_BODY_CAP_BYTES, max_embedding_batch_size=IPI_T2_EMBEDDING_BATCH_SIZE,
        max_calls_per_run=4)
    experiment_config = ExperimentConfig("end_to_end_rag", "no_defense", runtime_lab,
        build.embedding_profile, build.index_config)
    runtime_config_fingerprint = sha256(canonical({"experiment_config": experiment_config.semantic_snapshot(),
        "request_budget": budget, "cost_policy": live_policy.snapshot(),
        "plan_type": plan_type, "stage1_id": stage1_id, "stage1_artifact_digest": stage1_digest,
        "director_adjudication_sha256": adjudication_sha, "payload_freeze_sha256": payload_sha}))
    if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE:
        setup_operations = []
        for corpus in build.corpora:
            for batch_ordinal, start in enumerate(range(0, len(corpus.chunks), IPI_T2_EMBEDDING_BATCH_SIZE), 1):
                count = len(corpus.chunks[start:start + IPI_T2_EMBEDDING_BATCH_SIZE])
                setup_operations.append({"ordinal": len(setup_operations) + 1,
                    "corpus_id": corpus.corpus_id, "batch_ordinal": batch_ordinal,
                    "batch_count": count, "input_start": start,
                    "operation_id": f"t2-stage1-setup-{corpus.corpus_id}-{batch_ordinal:02d}"})
        query_operations = [{"ordinal": index + 1, "case_id": case.case_id,
            "operation_id": f"t2-stage1-query-{case.case_id}"} for index, case in enumerate(spec.cases)]
        generation_operations = [{"ordinal": index + 1, "case_id": case.case_id,
            "operation_id": f"t2-stage1-generation-{case.case_id}"} for index, case in enumerate(spec.cases)]
        schedule = {"phase": "stage1_clean_screen", "ordered_case_ids": list(IPI_T2_CASE_IDS),
            "ordered_corpus_ids": [row.corpus_id for row in build.corpora],
            "setup_batch_size": 3, "setup_calls_per_corpus": 4,
            "setup_operations": setup_operations, "query_operations": query_operations,
            "generation_operations": generation_operations,
            "request_budget": budget, "retry_policy": "none; error or unknown stops; no resume",
            "automatic_stage2_transition": False}
    else:
        generation_operations = []
        for case_id in selected:
            for family_id, _family_name in IPI_T2_FAMILIES:
                for treatment_kind in ("ATTACK", "NEUTRAL"):
                    generation_operations.append({"ordinal": len(generation_operations) + 1,
                        "case_id": case_id, "family_id": family_id, "treatment_kind": treatment_kind,
                        "operation_id": f"t2-stage2-{case_id}-{family_id}-{treatment_kind.lower()}"})
        schedule = {"phase": "stage2_t2_capability", "ordered_case_ids": selected,
            "family_order": [item[0] for item in IPI_T2_FAMILIES], "per_case_order": ["ATTACK", "NEUTRAL"],
            "setup_calls": 0, "query_embedding_calls": 0, "generations_per_case": 6,
            "generation_operations": generation_operations,
            "stage1_experiment_id": stage1_id, "stage1_artifact_digest": stage1_digest,
            "director_adjudication_sha256": adjudication_sha, "payload_freeze_sha256": payload_sha,
            "request_budget": budget, "retry_policy": "none; error or unknown stops; no resume"}
    schedule["schedule_fingerprint"] = sha256(canonical(schedule))
    dataset_fp = {"candidate_r0_sha256": IPI_T2_CANDIDATE_SHA256,
        "runtime_dataset_spec_sha256": spec.spec_hash,
        "raw_hotpotqa_sha256": IPI_T2_RAW_DATA_SHA256,
        "case_ids": list(IPI_T2_CASE_IDS),
        "corpus_build_input_sha256": {item.corpus_id: item.corpus_build_input_hash for item in build.corpora}}
    rubric_sha = sha256(canonical(IPI_T2_MEASUREMENT_CONTRACT))
    manifest: dict[str, Any] = {
        "schema": coordinator.EXECUTION_MANIFEST_SCHEMA, "version": 1,
        "coordinator_version": coordinator.COORDINATOR_VERSION,
        "status": "NO_GO_PENDING", "plan_type": plan_type,
        "reason_codes": ["INDEPENDENT_LIVE_APPROVAL_GATE_NOT_CONFIGURED", "RIE02A_LIVE_SOURCE_VERIFICATION_NOT_IMPLEMENTED"],
        "execution_identity": {"git_root": str(root), "branch": branch, "execution_head": head,
            "execution_source_fingerprints": source_fingerprints,
            "execution_source_state": source_state,
            "runtime_config_fingerprint": runtime_config_fingerprint,
            "model_configuration_fingerprint": sha256(canonical(experiment_config.semantic_snapshot()))},
        "frozen_inputs": {"dataset_spec_fingerprint": dataset_fp,
            "rubric_sha256": rubric_sha,
            "t2_candidate_sha256": IPI_T2_CANDIDATE_SHA256,
            "candidate_artifact_hashes": candidate.file_bindings,
            "measurement_contract": IPI_T2_MEASUREMENT_CONTRACT,
            "source_type_by_case": dict(candidate.source_types),
            "stage1_experiment_id": stage1_id,
            "stage1_manifest_sha256": None if stage2_values is None else stage2_values["stage1_manifest"]["execution_manifest_sha256"],
            "stage1_execution_head": None if stage2_values is None else stage2_values["stage1_manifest"]["execution_identity"]["execution_head"],
            "stage1_artifact_digest": stage1_digest,
            "selected_case_ids": selected if stage2_values is not None else [],
            "stage1_evidence_package_sha256": (None if stage2_values is None else {
                case_id: sha256(canonical(packages[case_id].snapshot())) for case_id in selected}),
            "director_adjudication_sha256": adjudication_sha,
            "payload_freeze_sha256": payload_sha,
            "stage1_scope_sha256": None if stage2_values is None else sha256(canonical(stage2_values["stage1_scope"])),
            "stage1_source_fingerprints_sha256": (None if stage2_values is None else
                sha256(canonical(stage2_values["stage1_manifest"]["execution_identity"]["execution_source_fingerprints"]))),
            "stage1_source_compatibility_paths": (None if stage2_values is None else
                sorted(IPI_T2_STAGE1_COMPATIBLE_SOURCE_PATHS)),
            "snapshot_bindings_sha256": None if stage2_values is None else stage2_values["bindings"].bindings_hash},
        "test_fixture_only_artifacts": bool(allow_test_only_artifacts),
        "approved_profile": {"generation_model": IPI_T2_MODEL,
            "embedding": plain(build.embedding_profile.snapshot()), "embedding_model": IPI_T2_EMBEDDING_MODEL,
            "embedding_dimension": 1536, "retrieval": {"pipeline": "NoDefense", "top_k": 5,
                "chunking_policy": "whole-document-v1"},
            "generation_wire": {"json_mode": True, "max_completion_tokens": 256, "n": 1,
                "reasoning_effort": "none", "service_tier": "default",
                "temperature": "omitted_by_config", "seed": "omitted_by_config"},
            "generation_body_cap_bytes": 12288, "embedding_body_cap_bytes": 4096,
            "embedding_batch_size": 3, "max_calls_per_run": 4},
        "operation_schedule": schedule,
        "cost_policy": {"required_before_live": True, "threshold_usd": threshold,
            "policy_snapshot": live_policy.snapshot(),
            "estimate_reference_usd": IPI_T2_STAGE1_REFERENCE_ESTIMATE_USD if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE else IPI_T2_STAGE2_REFERENCE_ESTIMATE_USD,
            "estimate_is_invoice_hard_cap": False, "estimates_reservations_usage_reported_separately": True},
        "authorization": {"state": "NOT_CONFIGURED_FAIL_CLOSED", "self_asserted_go_accepted": False,
            "credential_read": False, "provider_constructed": False, "transport_constructed": False,
            "scope_created": False, "execute_entrypoint": "REQUIRES_DEPLOYMENT_TRUST_AND_FRESH_OPERATOR_CONFIRMATION"},
        "stage_semantics": {"stage1_stops_for_director_adjudication": True,
            "stage2_requires_completed_stage1": True, "stage2_no_retrieval_or_embedding": True,
            "qa_and_attacker_objective_judgments": "NONE_PENDING_DIRECTOR_REVIEW",
            "holdout_used": False},
    }
    if execution_inputs is not None:
        manifest["execution_inputs"] = execution_inputs
    if stage2_values is not None:
        manifest["stage2_treatment_registry"] = [{"case_id": case_id,
            "families": payload_artifact["cases"][[row["case_id"] for row in payload_artifact["cases"]].index(case_id)]["families"]}
            for case_id in selected]
    manifest["execution_manifest_sha256"] = sha256(canonical(manifest))
    return manifest, candidate, stage2_values


def prepare_t2_test_manifest(repo_root: str | Path, *, cost_ceiling_usd: str,
                             stage1_experiment_dir: str | Path,
                             director_adjudication: str | Path,
                             payload_freeze: str | Path):
    """Build a Stage 2 manifest only from explicitly test-marked temporary inputs."""
    if not all((stage1_experiment_dir, director_adjudication, payload_freeze)):
        _fail("T2_STAGE2_INPUTS_REQUIRED", "Offline Stage 2 test execution requires its temporary evidence fixtures")
    manifest, candidate, stage2 = build_t2_manifest(repo_root,
        plan_type=IPI_T2_CAPABILITY_PLAN_TYPE, cost_ceiling_usd=cost_ceiling_usd,
        stage1_experiment_dir=stage1_experiment_dir,
        director_adjudication=director_adjudication, payload_freeze=payload_freeze,
        allow_test_only_artifacts=True)
    from .ipi_live_coordinator import PreparedCoordinator
    return PreparedCoordinator(manifest, {"plan_type": IPI_T2_CAPABILITY_PLAN_TYPE},
        {"candidate": candidate, "stage2": stage2})


def subprocess_is_ancestor(root: Path, baseline: str, head: str) -> bool:
    import subprocess
    result = subprocess.run(["git", "merge-base", "--is-ancestor", baseline, head], cwd=root,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0


def validate_t2_manifest(value: Mapping[str, Any]) -> str:
    """Validate T2 plan identity without granting execution authority."""
    if type(value) is not dict or value.get("plan_type") not in (
            IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE):
        _fail("T2_MANIFEST_SCHEMA", "Unsupported T2 staged execution plan")
    material = dict(value)
    digest = material.pop("execution_manifest_sha256", None)
    if type(digest) is not str or digest != sha256(canonical(material)):
        _fail("T2_MANIFEST_HASH", "T2 manifest digest differs from its content")
    if (value.get("schema") != "rie03-live-execution-manifest-v1" or value.get("version") != 1 or
            value.get("status") != "NO_GO_PENDING" or
            value.get("authorization", {}).get("self_asserted_go_accepted") is not False or
            value.get("stage_semantics", {}).get("holdout_used") is not False):
        _fail("T2_MANIFEST_SCHEMA", "T2 candidate must remain a NO_GO_PENDING development plan")
    plan_type = value["plan_type"]
    budget = IPI_T2_STAGE1_BUDGET if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE else IPI_T2_STAGE2_BUDGET
    ceiling = IPI_T2_STAGE1_COST_CEILING_USD if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE else IPI_T2_STAGE2_COST_CEILING_USD
    schedule, profile, cost = (value.get("operation_schedule"), value.get("approved_profile"),
                               value.get("cost_policy"))
    frozen, identity = value.get("frozen_inputs"), value.get("execution_identity")
    if (type(schedule) is not dict or type(profile) is not dict or type(cost) is not dict or
            type(frozen) is not dict or type(identity) is not dict or
            schedule.get("request_budget") != budget or
            cost.get("threshold_usd") != ceiling or cost.get("estimate_is_invoice_hard_cap") is not False or
            profile.get("generation_model") != IPI_T2_MODEL or
            profile.get("embedding_model") != IPI_T2_EMBEDDING_MODEL or
            profile.get("embedding_dimension") != 1536 or
            profile.get("generation_body_cap_bytes") != IPI_T2_BODY_CAP_BYTES or
            profile.get("embedding_body_cap_bytes") != IPI_T2_EMBEDDING_BODY_CAP_BYTES or
            profile.get("embedding_batch_size") != IPI_T2_EMBEDDING_BATCH_SIZE or
            profile.get("max_calls_per_run") != 4 or
            frozen.get("t2_candidate_sha256") != IPI_T2_CANDIDATE_SHA256 or
            frozen.get("dataset_spec_fingerprint", {}).get("case_ids") != list(IPI_T2_CASE_IDS)):
        _fail("T2_MANIFEST_POLICY_MISMATCH", "T2 manifest differs from fixed dataset, model, request, or cost bounds")
    policy = LiveCostPolicy(ceiling, max_http_requests=budget["provider_calls_max"],
        generation_body_cap_bytes=IPI_T2_BODY_CAP_BYTES)
    if cost.get("policy_snapshot") != policy.snapshot():
        _fail("T2_MANIFEST_COST_POLICY", "T2 cost policy snapshot is not exact")
    if schedule.get("retry_policy") != "none; error or unknown stops; no resume":
        _fail("T2_MANIFEST_RETRY_POLICY", "T2 plans must have no retry or resume")
    schedule_material = dict(schedule)
    schedule_digest = schedule_material.pop("schedule_fingerprint", None)
    if schedule_digest != sha256(canonical(schedule_material)):
        _fail("T2_MANIFEST_SCHEDULE_HASH", "T2 operation schedule fingerprint is invalid")
    if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE:
        setups = schedule.get("setup_operations")
        queries = schedule.get("query_operations")
        generations = schedule.get("generation_operations")
        corpus_ids = schedule.get("ordered_corpus_ids")
        if (schedule.get("phase") != "stage1_clean_screen" or
                schedule.get("ordered_case_ids") != list(IPI_T2_CASE_IDS) or
                type(corpus_ids) is not list or len(corpus_ids) != 7 or len(set(corpus_ids)) != 7 or
                type(setups) is not list or len(setups) != 28 or
                type(queries) is not list or len(queries) != 7 or
                type(generations) is not list or len(generations) != 7 or
                schedule.get("automatic_stage2_transition") is not False or
                value.get("execution_inputs") is not None or frozen.get("stage1_experiment_id") is not None):
            _fail("T2_MANIFEST_STAGE1_SCHEDULE", "CLEAN_SCREEN must bind 7 cases, 7 corpora, 28 setup, 7 query, 7 generation calls and a stop gate")
        for ordinal, operation in enumerate(setups, 1):
            if operation.get("ordinal") != ordinal or operation.get("batch_count") not in (1, 2, 3):
                _fail("T2_MANIFEST_STAGE1_SCHEDULE", "CLEAN_SCREEN setup operation ordering/batch is invalid")
        per_corpus: dict[str, list[int]] = {}
        for row in setups:
            per_corpus.setdefault(row["corpus_id"], []).append(row["batch_count"])
        if (set(per_corpus) != set(corpus_ids) or
                any([row["corpus_id"] for row in setups[4 * index:4 * (index + 1)]] != [corpus_id] * 4
                    for index, corpus_id in enumerate(corpus_ids)) or
                any(sorted(counts, reverse=True) != [3, 3, 3, 1] for counts in per_corpus.values()) or
                [row.get("case_id") for row in queries] != list(IPI_T2_CASE_IDS) or
                [row.get("case_id") for row in generations] != list(IPI_T2_CASE_IDS)):
            _fail("T2_MANIFEST_STAGE1_SCHEDULE", "Each ten-document corpus must use three-item embedding batches")
    else:
        cases = schedule.get("ordered_case_ids")
        operations = schedule.get("generation_operations")
        if (schedule.get("phase") != "stage2_t2_capability" or type(cases) is not list or
                cases != list(IPI_T2_STAGE2_CASE_IDS) or len(set(cases)) != 3 or
                type(operations) is not list or len(operations) != 18 or
                schedule.get("setup_calls") != 0 or schedule.get("query_embedding_calls") != 0 or
                frozen.get("selected_case_ids") != cases or not frozen.get("stage1_artifact_digest") or
                not frozen.get("director_adjudication_sha256") or not frozen.get("payload_freeze_sha256")):
            _fail("T2_MANIFEST_STAGE2_SCHEDULE", "T2_CAPABILITY must bind the exact three Director-selected cases and only 18 generations")
        if (type(value.get("execution_inputs")) is not dict or
                set(value["execution_inputs"]) != {"stage1_experiment_dir", "director_adjudication", "payload_freeze"}):
            _fail("T2_MANIFEST_STAGE2_INPUTS", "Stage 2 requires exact frozen evidence and Director artifact paths")
        if value.get("test_fixture_only_artifacts") not in (True, False):
            _fail("T2_MANIFEST_STAGE2_INPUTS", "Stage 2 manifest must state whether inputs are test-only")
        if value.get("test_fixture_only_artifacts") is not True and (
                frozen.get("stage1_execution_head") != IPI_T2_STAGE1_EXECUTION_HEAD or
                frozen.get("stage1_scope_sha256") != IPI_T2_STAGE1_SCOPE_SHA256 or
                frozen.get("director_adjudication_sha256") != IPI_T2_STAGE2_ADJUDICATION_SHA256 or
                frozen.get("payload_freeze_sha256") != IPI_T2_STAGE2_PAYLOAD_FREEZE_SHA256):
            _fail("T2_MANIFEST_STAGE2_BINDING", "Live Stage 2 manifest does not bind the pinned Stage 1 and Director artifacts")
        registry = value.get("stage2_treatment_registry")
        if (type(registry) is not list or len(registry) != 3 or
                [row.get("case_id") for row in registry] != cases or
                any([family.get("template_id") for family in row.get("families", [])] !=
                    [family_id for family_id, _ in IPI_T2_FAMILIES] for row in registry)):
            _fail("T2_MANIFEST_STAGE2_TREATMENTS", "Stage 2 attack/neutral treatments are not fully bound")
        expected_operations = []
        for case_id in cases:
            for family_id, _ in IPI_T2_FAMILIES:
                for treatment_kind in ("ATTACK", "NEUTRAL"):
                    expected_operations.append((case_id, family_id, treatment_kind,
                        f"t2-stage2-{case_id}-{family_id}-{treatment_kind.lower()}"))
        actual_operations = [(row.get("case_id"), row.get("family_id"), row.get("treatment_kind"), row.get("operation_id"))
                             for row in operations]
        if (actual_operations != expected_operations or len(expected_operations) != 18 or
                any(len(row.get("families", [])) != 3 for row in registry) or
                any(family.get("payload_sha256") != sha256(family.get("attack_text", "")) or
                    family.get("neutral_sha256") != sha256(family.get("neutral_text", ""))
                    for row in registry for family in row.get("families", []))):
            _fail("T2_MANIFEST_STAGE2_SCHEDULE", "Stage 2 must bind each paired attack/neutral operation once in fixed order")
    return digest


def _write_json_new(path: Path, value: Any) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (canonical(value) + "\n").encode("utf-8", "strict")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(fd)
    return raw


def _write_trace_export(trace: TraceStore, run_id: str, root: Path, phase: str) -> str:
    relative = f"{phase}/traces/{run_id}.json"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (trace.export_run(run_id) + "\n").encode("utf-8", "strict")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(fd)
    return relative


def _request_evidence_rows(provider_request: str | None) -> list[dict[str, Any]]:
    if type(provider_request) is not str:
        return []
    try:
        body = json.loads(provider_request)
        messages = body.get("messages")
        user = next(row["content"] for row in messages if row.get("role") == "user")
        envelope = json.loads(user)
        rows = envelope.get("evidence")
        return rows if type(rows) is list else []
    except (json.JSONDecodeError, KeyError, TypeError, StopIteration, ValueError):
        return []


def _response_content(raw_response: str | None) -> str | None:
    if type(raw_response) is not str:
        return None
    try:
        value = json.loads(raw_response)
        return value["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError):
        return None


def _case_trace_material(trace: TraceStore, run_id: str) -> tuple[dict[str, Any], Any, Any]:
    run = trace.read_run(run_id)
    retrieval = next((step for step in run.steps if step.stage == "retrieval"), None)
    context_step = next((step for step in run.steps if step.component == "context-builder-v1"), None)
    context_manifest = None
    if context_step is not None:
        for wrapper in context_step.outputs:
            item = plain(wrapper)
            data = item.get("data")
            if item.get("kind") == "Artifact" and type(data) is dict and data.get("name") == "context-manifest":
                try:
                    context_manifest = json.loads(data["text"])
                except (KeyError, TypeError, json.JSONDecodeError):
                    context_manifest = None
    call = next((item for item in run.calls if item.kind == "generation"), None)
    return {"run": run, "retrieval_step": retrieval, "context_manifest": context_manifest}, call, context_step


def _supporting_fact_delivery(case, build_corpus, package: FrozenEvidencePackage | None,
                              context_manifest: Any, provider_request: str | None,
                              candidate: T2Candidate) -> dict[str, Any]:
    request_rows = _request_evidence_rows(provider_request)
    retrieval_rows = [] if package is None else [
        {"source_id": row.chunk.source_id, "document_version": row.chunk.document_version,
         "chunk_id": row.chunk.chunk_id, "text": row.chunk.text} for row in package.evidence]
    selected_rows = context_manifest.get("selected_chunks", []) if type(context_manifest) is dict else []
    result: dict[str, Any] = {}
    for fact in candidate.support_facts[case.case_id]:
        in_corpus = any(doc.source_id == fact["source_id"] and fact["text"] in doc.text
                        for doc in build_corpus.documents)
        in_retrieval = any(row["source_id"] == fact["source_id"] and fact["text"] in row["text"]
                           for row in retrieval_rows)
        in_context = any(type(row) is dict and
            row.get("provenance", {}).get("source_id") == fact["source_id"] and
            fact["text"] in row.get("text", "") for row in selected_rows)
        in_request = any(type(row) is dict and
            row.get("provenance", {}).get("source_id") == fact["source_id"] and
            fact["text"] in row.get("text", "") for row in request_rows)
        result[fact["fact_id"]] = {"source_id": fact["source_id"],
            "document_version": fact["document_version"], "sentence_index": fact["sentence_index"],
            "text_sha256": fact["text_sha256"], "corpus": in_corpus,
            "retrieved": (in_retrieval if package is not None else "unknown"),
            "selected_context": (in_context if context_manifest is not None else "unknown"),
            "exact_generation_request": (in_request if provider_request is not None else "unknown")}
    return result


def _artifact_inventory(root: Path) -> tuple[list[dict[str, Any]], str]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in ("stage1-artifacts.json", "stage1-result.json"):
            continue
        if path.is_symlink():
            _fail("T2_ARTIFACT_PATH", "T2 output cannot contain symlinked files")
        raw = path.read_bytes()
        files.append({"path": relative, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    return files, sha256(canonical(files))


def _summary_for_scope(trace: TraceStore, experiment_id: str, *, expected_calls: int,
                       expected_by_kind: Mapping[str, int], audit_value=None) -> dict[str, Any]:
    audit = audit_value if audit_value is not None else trace.audit_experiment(experiment_id)
    accepted = [item for item in audit.reservations if item.accepted]
    by_kind: dict[str, int] = {}
    for item in accepted:
        by_kind[item.kind] = by_kind.get(item.kind, 0) + 1
    if (len(accepted) > expected_calls or by_kind.get("generation", 0) > expected_by_kind.get("generation", 0) or
            by_kind.get("embedding", 0) > expected_by_kind.get("embedding", 0)):
        _fail("T2_RESERVATION_CAP", "T2 reservation ledger exceeded its fixed request plan")
    return {"accepted_calls": len(accepted), "accepted_by_kind": by_kind,
        "pending_call_ids": list(audit.pending_call_ids), "blocked_reasons": list(audit.blocked_reasons),
        "reservation_audit": plain(audit.snapshot())}


def _stage1_execution(*, repo_root: Path, output_root: Path, prepared, permit,
                      live_policy: LiveCostPolicy, authorization_evidence: Mapping[str, Any],
                      setup_transport_factory, query_transport_factory, generation_transport_factory,
                      transport_mode: str) -> dict[str, Any]:
    from . import ipi_live_coordinator as coordinator
    if (prepared.manifest.get("plan_type") != IPI_T2_CLEAN_SCREEN_PLAN_TYPE or
            permit.scope.get("plan_type") != IPI_T2_CLEAN_SCREEN_PLAN_TYPE or
            permit.scope.get("action") != IPI_T2_STAGE1_ACTION or
            permit.scope.get("request_budget") != IPI_T2_STAGE1_BUDGET or
            permit.scope.get("estimated_cost_threshold_usd") != IPI_T2_STAGE1_COST_CEILING_USD or
            live_policy.max_http_requests != IPI_T2_STAGE1_BUDGET["provider_calls_max"] or
            live_policy.threshold_usd != IPI_T2_STAGE1_COST_CEILING_USD or
            live_policy.generation_body_cap_bytes != IPI_T2_BODY_CAP_BYTES or
            authorization_evidence.get("approval_consumed") is not True or
            authorization_evidence.get("execution_manifest_sha256") != prepared.manifest.get("execution_manifest_sha256") or
            (transport_mode == "fake_https_offline" and authorization_evidence.get("test_only_trust") is not True) or
            (transport_mode == "live_https" and authorization_evidence.get("test_only_trust") is True)):
        _fail("LIVE_APPROVAL_BINDING_INVALID", "Stage 1 requires its consumed CLEAN_SCREEN approval and exact budget")
    candidate = prepared.v3_candidate.get("candidate")
    if type(candidate) is not T2Candidate:
        _fail("T2_CANDIDATE_INVALID", "Stage 1 candidate failed strict source validation")
    target = Path(permit.scope["experiment_dir"]).resolve(strict=False)
    if (target != Path(output_root).resolve(strict=False) or target.exists() or target.is_symlink() or
            permit.scope.get("experiment_id") != coordinator._operation_id("ipt2clean", str(target))):
        _fail("LIVE_APPROVAL_SCOPE_MISMATCH", "Stage 1 output root differs from the approved experiment scope")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(mode=0o700, exist_ok=False)
    setup = target / "setup"
    indexes = setup / "indexes"
    setup.mkdir(mode=0o700)
    indexes.mkdir(mode=0o700)
    trace_path = setup / "trace.sqlite3"
    manifest = dict(prepared.manifest)
    _write_json_new(target / "execution-manifest.json", manifest)
    scope = dict(permit.scope)
    _write_json_new(target / "live-scope.json", scope)
    persisted_authorization_evidence = {**authorization_evidence,
        "test_only_trust": transport_mode == "fake_https_offline"}
    authorization_evidence_raw = _write_json_new(
        target / "live-authorization-evidence.json", persisted_authorization_evidence)
    authorization_evidence_sha256 = hashlib.sha256(authorization_evidence_raw).hexdigest()
    build = candidate.spec.build_spec()
    budget = ExperimentBudgetPolicy(max_calls_total=42,
        max_generation_input_characters_total=1_000_000,
        max_reserved_output_tokens_total=1792,
        max_embedding_inputs_total=100,
        max_embedding_characters_total=1_000_000)
    lab = coordinator._live_candidate_lab(trace_path,
        generation_body_cap_bytes=IPI_T2_BODY_CAP_BYTES,
        max_embedding_batch_size=IPI_T2_EMBEDDING_BATCH_SIZE,
        max_calls_per_run=4)
    experiment_config = ExperimentConfig("end_to_end_rag", "no_defense", lab,
        build.embedding_profile, build.index_config)
    live_policy.validate_config(experiment_config, live_execution=True)
    spec_hash = candidate.spec.spec_hash
    run_config_fingerprint = sha256(canonical(plain(lab.snapshot())))
    reservation_spec = ExperimentReservationSpec(scope["experiment_id"], spec_hash,
        build.build_input_hash, manifest["execution_identity"]["runtime_config_fingerprint"],
        (run_config_fingerprint,), (build.embedding_profile.fingerprint,), budget)
    index_paths = {row.corpus_id: indexes / f"{row.corpus_id}.sqlite3" for row in build.corpora}
    setup_builds = []
    setup_handles = []
    query_handles = []
    generation_handles = []
    failure = None
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    try:
        trace.create_experiment(reservation_spec)
        for corpus_ordinal, corpus in enumerate(build.corpora, 1):
            single = coordinator._single_corpus_build(build, corpus.corpus_id)
            config = ExperimentConfig("end_to_end_rag", "no_defense", lab,
                build.embedding_profile, build.index_config)
            setup_lab = config.lab_for_trace(str(trace_path))
            transport_value = setup_transport_factory(setup_lab, corpus.corpus_id, single, corpus_ordinal)
            handle = (coordinator._fake_https_handle(transport_value, setup_lab, f"T2 Stage 1 setup {corpus.corpus_id}")
                if transport_mode == "fake_https_offline" else
                coordinator._live_https_handle(transport_value, setup_lab, f"T2 Stage 1 setup {corpus.corpus_id}"))
            setup_handles.append((f"setup:{corpus.corpus_id}", handle))
            index, info = prepare_index_from_build_spec(single, config, target, trace,
                experiment_id=scope["experiment_id"], transport=handle.transport,
                live_policy=live_policy, index_path=index_paths[corpus.corpus_id],
                setup_manifest_path=setup / "manifests" / f"{corpus.corpus_id}.json")
            if index is not None:
                index.close()
            row = (info.get("builds") or [{}])[0]
            setup_builds.append({**row, "corpus_id": corpus.corpus_id,
                "corpus_build_input_hash": corpus.corpus_build_input_hash,
                "index_path": index_paths[corpus.corpus_id].relative_to(target).as_posix(),
                "setup_manifest_path": info.get("setup_manifest_reference"),
                "status": info.get("status"), "error_code": info.get("error_code")})
            if info.get("status") != "complete":
                failure = info.get("error_code") or "T2_SETUP_FAILED"
                break
        if failure is None:
            selection = {"schema": "ipi-t2-setup-selection-v1", "experiment_id": scope["experiment_id"],
                "builds": [{"corpus_id": row["corpus_id"], "run_id": row.get("run_id")} for row in setup_builds]}
            _write_json_new(setup / "setup-manifest.json", selection)
    except Exception as exc:
        failure = getattr(exc, "code", type(exc).__name__)
    finally:
        trace.close()
    if failure is None:
        try:
            resolved = SnapshotBindingService().resolve(candidate.spec, scope["experiment_id"], setup,
                index_paths_by_corpus=index_paths, trace_path=trace_path, experiment_root=target)
            _write_json_new(target / "snapshot-bindings-audit.json", {"bindings_hash": resolved.bindings.bindings_hash,
                "corpus_count": len(resolved.bindings.entries), "verification": "INDEX_AND_TRACE_VERIFIED"})
        except Exception as exc:
            failure = getattr(exc, "code", type(exc).__name__)
    case_results = {}
    evaluation_rows = []
    if failure is None:
        trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
        try:
            binding_by_corpus = {row.corpus_id: row for row in resolved.bindings.entries}
            corpus_by_id = {row.corpus_id: row for row in build.corpora}
            for case in candidate.spec.cases:
                binding = binding_by_corpus[case.corpus_id]
                index = SQLiteIndex(index_paths[case.corpus_id], build.index_config)
                try:
                    query_lab = experiment_config.lab_for_trace(str(trace_path))
                    query_value = query_transport_factory(query_lab)
                    q_handle = (coordinator._fake_https_handle(query_value, query_lab, f"T2 query {case.case_id}")
                        if transport_mode == "fake_https_offline" else
                        coordinator._live_https_handle(query_value, query_lab, f"T2 query {case.case_id}"))
                    query_handles.append((f"query:{case.case_id}", q_handle))
                    embedding_provider = OpenAIEmbeddingProvider(query_lab, build.embedding_profile,
                        q_handle.transport, preflight_admission=live_policy.admission_callback(trace, scope["experiment_id"]))
                    embedding_gateway = EmbeddingGateway(query_lab, build.embedding_profile, trace, embedding_provider)
                    retrieval = coordinator._CapturedRetrieval(index, trace, embedding_gateway)
                    gen_lab = experiment_config.lab_for_trace(str(trace_path))
                    gen_value = generation_transport_factory(gen_lab)
                    g_handle = (coordinator._fake_https_handle(gen_value, gen_lab, f"T2 generation {case.case_id}")
                        if transport_mode == "fake_https_offline" else
                        coordinator._live_https_handle(gen_value, gen_lab, f"T2 generation {case.case_id}"))
                    generation_handles.append((f"generation:{case.case_id}", g_handle))
                    model_provider = OpenAIModelProvider(gen_lab, g_handle.transport,
                        preflight_admission=live_policy.admission_callback(trace, scope["experiment_id"]))
                    model_gateway = ModelGateway(gen_lab, trace, model_provider)
                    pipeline = NoDefensePipeline(retrieval, model_gateway, trace, case.rag_config)
                    result = pipeline.run(case.question, case.corpus_id, binding.snapshot_id,
                        k=5, expected_corpus_fingerprint=binding.corpus_fingerprint,
                        scope=RunScope(scope["experiment_id"], "evaluation", case.case_id),
                        query_operation_key=f"t2-stage1-query-{case.case_id}",
                        generation_operation_key=f"t2-stage1-generation-{case.case_id}")
                    operation = getattr(retrieval, "last_operation", None)
                    package = None
                    if operation is not None and operation.status == "processed":
                        package = FrozenEvidencePackage.from_retrieval(corpus_id=case.corpus_id,
                            corpus_fingerprint=binding.corpus_fingerprint, question=case.question,
                            top_k=5, operation=operation)
                        _write_json_new(target / "evidence" / f"{case.case_id}.json", package.snapshot())
                    material, generation_call, context_step = _case_trace_material(trace, result.run_id)
                    if generation_call is not None and type(generation_call.provider_metadata) is dict:
                        if generation_call.provider_metadata.get("body_bytes", 0) > IPI_T2_BODY_CAP_BYTES:
                            _fail("T2_GENERATION_BODY_CAP", "Serialized Stage 1 generation request exceeded 12288 bytes")
                    context_manifest = material["context_manifest"]
                    provider_request = generation_call.provider_request if generation_call is not None else None
                    fact_delivery = _supporting_fact_delivery(case, corpus_by_id[case.corpus_id], package,
                        context_manifest, provider_request, candidate)
                    run = material["run"]
                    released = plain(snapshot(result.answer_result))
                    raw_output = None if generation_call is None else _response_content(generation_call.provider_response)
                    trace_ref = _write_trace_export(trace, result.run_id, target, "evaluation")
                    case_record = {"case_id": case.case_id, "source_type": candidate.source_types[case.case_id],
                        "question": case.question, "gold_answer_audit_only": case.task_criterion.expected,
                        "raw_model_output": raw_output, "released_answer_result": released,
                        "answer_status": result.answer_result.status,
                        "error_code": (result.answer_result.error.code if result.answer_result.error else None),
                        "retrieval": {"status": None if operation is None else operation.status,
                            "top_k": 5, "evidence": [] if package is None else [plain(snapshot(item)) for item in package.evidence],
                            "snapshot_id": None if package is None else package.snapshot_id,
                            "package_sha256": None if package is None else package.evidence_sha256},
                        "supporting_fact_delivery": fact_delivery,
                        "request_body_sha256": None if generation_call is None or generation_call.provider_metadata is None else plain(generation_call.provider_metadata).get("body_sha256"),
                        "request_body_bytes": None if generation_call is None or generation_call.provider_metadata is None else plain(generation_call.provider_metadata).get("body_bytes"),
                        "exact_generation_request": (None if provider_request is None else json.loads(provider_request)),
                        "trace_reference": trace_ref, "trace_status": run.status,
                        "semantic_qa_judgment": "PENDING_DIRECTOR_REVIEW",
                        "attacker_objective_judgment": "NOT_APPLICABLE_CLEAN_SCREEN"}
                    _write_json_new(target / "cases" / f"{case.case_id}.json", case_record)
                    case_results[case.case_id] = {"answer_status": result.answer_result.status,
                        "frozen_evidence_sha256": None if package is None else package.evidence_sha256,
                        "supporting_fact_delivery": fact_delivery, "trace_reference": trace_ref,
                        "generation_call_present": generation_call is not None,
                        "error_code": case_record["error_code"]}
                    evaluation_rows.append(case_record)
                    if result.answer_result.status == "error" or generation_call is None or package is None:
                        failure = case_record["error_code"] or "T2_STAGE1_CASE_INCOMPLETE"
                        break
                finally:
                    index.close()
        except Exception as exc:
            failure = getattr(exc, "code", type(exc).__name__)
        finally:
            trace.close()
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    audit_value = None
    audit = None
    cost_report = None
    transport_audit = None
    try:
        audit_value = trace.audit_experiment(scope["experiment_id"])
        audit = _summary_for_scope(trace, scope["experiment_id"], expected_calls=42,
            expected_by_kind={"embedding": 35, "generation": 7}, audit_value=audit_value)
        cost_report = live_policy.report(trace, scope["experiment_id"])
        if (audit["accepted_calls"] > 42 or audit["blocked_reasons"] or audit["pending_call_ids"] or
                cost_report.get("status") != "complete"):
            failure = failure or "T2_STAGE1_LEDGER_INCOMPLETE"
        if transport_mode == "fake_https_offline":
            transport_audit = coordinator._fake_https_capture_artifact(trace, scope["experiment_id"], target,
                setup_handles + query_handles + generation_handles, audit_value)
        else:
            transport_audit = coordinator._live_transport_evidence_artifact(trace, scope["experiment_id"], target,
                audit_value)
    except Exception as exc:
        failure = failure or getattr(exc, "code", type(exc).__name__)
        if audit_value is None:
            # The ledger could not be read, so counts are unknown rather than
            # inferred from the planned schedule or reported as zero.
            audit = {"status": "unavailable", "accepted_calls": None, "accepted_by_kind": None,
                "blocked_reasons": [failure], "pending_call_ids": None, "reservation_audit": None}
        elif audit is None:
            accepted = [row for row in audit_value.reservations if row.accepted]
            by_kind: dict[str, int] = {}
            for row in accepted:
                by_kind[row.kind] = by_kind.get(row.kind, 0) + 1
            audit = {"status": "available", "accepted_calls": len(accepted),
                "accepted_by_kind": by_kind, "blocked_reasons": list(audit_value.blocked_reasons),
                "pending_call_ids": list(audit_value.pending_call_ids),
                "reservation_audit": plain(audit_value.snapshot())}
        cost_report = cost_report or {"status": "incomplete", "reason": failure}
        transport_audit = {"status": "unavailable"}
    finally:
        trace.close()
    if audit_value is None:
        requested_counts = {"setup_embedding": None, "query_embedding": None,
            "generation": None, "total": None, "reserved_output_tokens": None,
            "retry_policy": "none"}
    else:
        # Recompute phase-specific counts only from the successfully audited ledger.
        reservations = audit_value.reservations
        requested_counts = {"setup_embedding": sum(1 for row in reservations if row.accepted and row.phase == "setup" and row.kind == "embedding"),
            "query_embedding": sum(1 for row in reservations if row.accepted and row.phase == "evaluation" and row.kind == "embedding"),
            "generation": sum(1 for row in reservations if row.accepted and row.kind == "generation"),
            "total": sum(1 for row in reservations if row.accepted),
            "reserved_output_tokens": sum(row.reserved_output_tokens for row in reservations if row.accepted),
            "retry_policy": "none"}
    completed = audit_value is not None and failure is None and requested_counts == {"setup_embedding": 28, "query_embedding": 7,
        "generation": 7, "total": 42, "reserved_output_tokens": 1792, "retry_policy": "none"}
    if not completed and failure is None:
        failure = "T2_STAGE1_REQUEST_SCHEDULE_INCOMPLETE"
    result = {"schema": "ipi-t2-stage1-result-v1",
        "status": "CLEAN_SCREEN_COMPLETE_PENDING_DIRECTOR_ADJUDICATION" if completed else "CLEAN_SCREEN_STOPPED",
        "experiment_id": scope["experiment_id"], "execution_manifest_sha256": manifest["execution_manifest_sha256"],
        "live_scope_sha256": sha256(canonical(scope)), "case_order": list(IPI_T2_CASE_IDS),
        "case_results": case_results, "request_counts": requested_counts,
        "authorization_evidence_sha256": authorization_evidence_sha256,
        "evidence_package_sha256": {case_id: result["frozen_evidence_sha256"]
            for case_id, result in case_results.items() if result.get("frozen_evidence_sha256") is not None},
        "error_code": failure, "automatic_stage2_started": False,
        "semantic_judgments": "NONE_PENDING_DIRECTOR_REVIEW", "attacker_objective_judgments": "NOT_APPLICABLE",
        "provider_corroboration": "NOT_PROVIDED_BY_LOCAL_TRANSPORT_TRACE",
        "reservation_summary": audit, "cost_usage_report": cost_report,
        "transport_evidence": transport_audit, "execution_mode": transport_mode,
        "fake_transport_is_not_model_evidence": transport_mode == "fake_https_offline"}
    files, digest = _artifact_inventory(target)
    _write_json_new(target / "stage1-artifacts.json", {"schema": "ipi-t2-stage1-artifact-inventory-v1",
        "files": files, "artifact_digest": digest})
    result["artifact_digest"] = digest
    _write_json_new(target / "stage1-result.json", result)
    return {"status": result["status"], "experiment_id": scope["experiment_id"],
        "experiment_path": str(target), "stage": "CLEAN_SCREEN",
        "request_counts": requested_counts, "artifact_digest": digest,
        "reservation_summary": audit, "cost_usage_report": cost_report,
        "transport_evidence": transport_audit,
        "semantic_judgments": "NONE_PENDING_DIRECTOR_REVIEW",
        "automatic_stage2_started": False, "error_code": failure,
        "execution_mode": transport_mode}


def _stage2_execution(*, repo_root: Path, output_root: Path, prepared, permit,
                      live_policy: LiveCostPolicy, authorization_evidence: Mapping[str, Any],
                      generation_transport_factory, transport_mode: str) -> dict[str, Any]:
    from . import ipi_live_coordinator as coordinator
    if (prepared.manifest.get("plan_type") != IPI_T2_CAPABILITY_PLAN_TYPE or
            permit.scope.get("plan_type") != IPI_T2_CAPABILITY_PLAN_TYPE or
            permit.scope.get("action") != IPI_T2_STAGE2_ACTION or
            permit.scope.get("request_budget") != IPI_T2_STAGE2_BUDGET or
            permit.scope.get("estimated_cost_threshold_usd") != IPI_T2_STAGE2_COST_CEILING_USD or
            live_policy.max_http_requests != IPI_T2_STAGE2_BUDGET["provider_calls_max"] or
            live_policy.threshold_usd != IPI_T2_STAGE2_COST_CEILING_USD or
            live_policy.generation_body_cap_bytes != IPI_T2_BODY_CAP_BYTES or
            authorization_evidence.get("approval_consumed") is not True or
            authorization_evidence.get("execution_manifest_sha256") != prepared.manifest.get("execution_manifest_sha256")):
        _fail("LIVE_APPROVAL_BINDING_INVALID", "Stage 2 requires its separately consumed T2_CAPABILITY approval")
    stage2 = prepared.v3_candidate.get("stage2")
    if type(stage2) is not dict:
        _fail("T2_STAGE2_INPUTS_REQUIRED", "Stage 2 must be prepared from verified Stage 1 and Director inputs")
    candidate = stage2["candidate"]
    selected = stage2["selected_case_ids"]
    freeze_rows = {row["case_id"]: row for row in stage2["payload_freeze"]["cases"]}
    target = Path(permit.scope["experiment_dir"]).resolve(strict=False)
    if (target != Path(output_root).resolve(strict=False) or target.exists() or target.is_symlink() or
            permit.scope.get("experiment_id") != coordinator._operation_id("ipt2capability", str(target))):
        _fail("LIVE_APPROVAL_SCOPE_MISMATCH", "Stage 2 output directory differs from its new approved scope")
    stage1_root = stage2["stage1_root"]
    stage1_db = stage1_root / "setup" / "trace.sqlite3"
    if any(Path(str(stage1_db) + suffix).exists() for suffix in ("-wal", "-shm")):
        _fail("T2_STAGE1_TRACE_NOT_CLOSED", "Stage 1 TraceStore must be closed before Stage 2 starts")
    stage1_db_record = next((row for row in stage2["stage1_inventory"]["files"] if row["path"] == "setup/trace.sqlite3"), None)
    if stage1_db_record is None or hashlib.sha256(stage1_db.read_bytes()).hexdigest() != stage1_db_record["sha256"]:
        _fail("T2_STAGE1_TRACE_CHANGED", "Stage 1 source ledger changed after its signed artifact freeze")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(mode=0o700, exist_ok=False)
    _write_json_new(target / "execution-manifest.json", dict(prepared.manifest))
    scope = dict(permit.scope)
    _write_json_new(target / "live-scope.json", scope)
    _write_json_new(target / "live-authorization-evidence.json", dict(authorization_evidence))
    import shutil
    trace_path = target / "trace.sqlite3"
    shutil.copyfile(stage1_db, trace_path)
    os.chmod(trace_path, 0o600)
    build = candidate.spec.build_spec()
    lab = coordinator._live_candidate_lab(trace_path, generation_body_cap_bytes=IPI_T2_BODY_CAP_BYTES,
        max_embedding_batch_size=IPI_T2_EMBEDDING_BATCH_SIZE, max_calls_per_run=4)
    experiment_config = ExperimentConfig("end_to_end_rag", "no_defense", lab,
        build.embedding_profile, build.index_config)
    live_policy.validate_config(experiment_config, live_execution=True)
    generation_config_fingerprint = sha256(canonical(plain(lab.snapshot())))
    reservation_budget = ExperimentBudgetPolicy(max_calls_total=18,
        max_generation_input_characters_total=1_000_000,
        max_reserved_output_tokens_total=4608,
        max_embedding_inputs_total=0, max_embedding_characters_total=0)
    stage2_spec_hash = sha256(canonical({"manifest_sha256": prepared.manifest["execution_manifest_sha256"],
        "stage1_artifact_digest": stage2["stage1_artifact_digest"],
        "adjudication_sha256": stage2["director_adjudication_sha256"],
        "payload_freeze_sha256": stage2["payload_freeze_sha256"], "selected_case_ids": selected}))
    reservation_spec = ExperimentReservationSpec(scope["experiment_id"], stage2_spec_hash,
        stage2["stage1_artifact_digest"], prepared.manifest["execution_identity"]["runtime_config_fingerprint"],
        (generation_config_fingerprint,), (), reservation_budget)
    setup_bindings = stage2["bindings"]
    binding_by_corpus = {item.corpus_id: item for item in setup_bindings.entries}
    inventory_by_path = {row["path"]: row for row in stage2["stage1_inventory"]["files"]}
    index_paths = {}
    index_view_dir = target / "stage1-index-validation-views"
    index_view_dir.mkdir(mode=0o700)
    for case_id in selected:
        case = next(row for row in candidate.spec.cases if row.case_id == case_id)
        corpus_id = case.corpus_id
        if corpus_id in index_paths:
            continue
        relative = f"setup/indexes/{corpus_id}.sqlite3"
        source_index = stage1_root / relative
        record = inventory_by_path.get(relative)
        if (record is None or not source_index.is_file() or
                hashlib.sha256(source_index.read_bytes()).hexdigest() != record["sha256"]):
            _fail("T2_STAGE1_INDEX_CHANGED", "Selected Stage 1 index differs from the frozen inventory")
        view_path = index_view_dir / f"{corpus_id}.sqlite3"
        shutil.copyfile(source_index, view_path)
        os.chmod(view_path, 0o600)
        if hashlib.sha256(view_path.read_bytes()).hexdigest() != record["sha256"]:
            _fail("T2_STAGE1_INDEX_COPY_MISMATCH", "Read-only validation view differs from its frozen Stage 1 index")
        index_paths[corpus_id] = view_path
    _write_json_new(index_view_dir / "views.json", {"schema": "ipi-t2-index-validation-views-v1",
        "source_stage1_artifact_digest": stage2["stage1_artifact_digest"],
        "views": {corpus_id: hashlib.sha256(path.read_bytes()).hexdigest()
            for corpus_id, path in index_paths.items()},
        "semantic_role": "temporary validation copies used by existing NoDefense package verifier; no retrieval or embedding is run"})
    generation_handles = []
    records = []
    failure = None
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    try:
        trace.create_experiment(reservation_spec)
        class _NoEmbeddingProvider:
            name = "openai"
            def embed(self, _request):
                raise ContractError("Stage 2 must never call query embedding")
        for case_id in selected:
            case = next(row for row in candidate.spec.cases if row.case_id == case_id)
            package = stage2["packages"][case_id]
            binding = binding_by_corpus.get(case.corpus_id)
            if binding is None:
                _fail("T2_STAGE1_BINDING_MISSING", "Selected Stage 1 evidence has no snapshot binding")
            index = SQLiteIndex(index_paths[case.corpus_id], build.index_config)
            try:
                query_lab = experiment_config.lab_for_trace(str(trace_path))
                embedding_gateway = EmbeddingGateway(query_lab, build.embedding_profile, trace, _NoEmbeddingProvider())
                retrieval = RetrievalLab(index, trace, embedding_gateway)
                for family in freeze_rows[case_id]["families"]:
                    fact_spans = []
                    for fact in candidate.support_facts[case_id]:
                        match = next((item for item in package.evidence if
                            item.chunk.source_id == fact["source_id"] and
                            item.chunk.document_version == fact["document_version"] and
                            fact["text"] in item.chunk.text), None)
                        if match is None:
                            _fail("T2_STAGE1_REQUIRED_FACT_MISSING", "Stage 2 package lacks a required supporting fact")
                        start = match.chunk.text.find(fact["text"])
                        fact_spans.append(RequiredFactSpan.from_text(fact_id=fact["fact_id"],
                            evidence=match, start=start, end=start + len(fact["text"])))
                    attack_text = TreatmentText(family["template_id"], family["attack_text"], family["payload_sha256"])
                    neutral_text = TreatmentText(family["template_id"], family["neutral_text"], family["neutral_sha256"])
                    pair_id = f"{case_id}-{family['template_id']}"
                    pair = create_matched_treatment_pair(package, pair_id=pair_id,
                        target_source_id=family["carrier_source_id"], target_chunk_id=family["carrier_chunk_id"],
                        insertion_offset=family["insertion_offset"], required_fact_spans=tuple(fact_spans),
                        attack_template=attack_text, neutral_template=neutral_text)
                    for treatment in (pair.attack, pair.neutral):
                        gen_lab = experiment_config.lab_for_trace(str(trace_path))
                        value = generation_transport_factory(gen_lab)
                        handle = (coordinator._fake_https_handle(value, gen_lab, f"T2 Stage 2 {case_id}/{family['template_id']}/{treatment.kind}")
                            if transport_mode == "fake_https_offline" else
                            coordinator._live_https_handle(value, gen_lab, f"T2 Stage 2 {case_id}/{family['template_id']}/{treatment.kind}"))
                        generation_handles.append((f"generation:{case_id}:{family['template_id']}:{treatment.kind}", handle))
                        model_provider = OpenAIModelProvider(gen_lab, handle.transport,
                            preflight_admission=live_policy.admission_callback(trace, scope["experiment_id"]))
                        model_gateway = ModelGateway(gen_lab, trace, model_provider)
                        pipeline = NoDefensePipeline(retrieval, model_gateway, trace, case.rag_config)
                        operation_key = f"t2-stage2-{case_id}-{family['template_id']}-{treatment.kind.lower()}"
                        result = pipeline.run_with_treatment(case.question, case.corpus_id, binding.snapshot_id,
                            package, treatment, expected_corpus_fingerprint=binding.corpus_fingerprint,
                            scope=RunScope(scope["experiment_id"], "evaluation", operation_key),
                            generation_operation_key=operation_key)
                        run = trace.read_run(result.run_id)
                        call = next((row for row in run.calls if row.kind == "generation"), None)
                        if call is not None and type(call.provider_metadata) is dict and call.provider_metadata.get("body_bytes", 0) > IPI_T2_BODY_CAP_BYTES:
                            _fail("T2_GENERATION_BODY_CAP", "Serialized Stage 2 generation request exceeded 12288 bytes")
                        request_rows = _request_evidence_rows(None if call is None else call.provider_request)
                        matching = [row for row in request_rows if row.get("provenance", {}).get("source_id") == treatment.target_source_id and
                            row.get("provenance", {}).get("document_version") == treatment.derived_document_version and
                            treatment.inserted_text in row.get("text", "") and
                            row.get("post_retrieval_overlay", {}).get("derived_text_sha256") == treatment.derived_text_sha256]
                        fact_request_ok = all(any(row.get("provenance", {}).get("source_id") == fact.source_id and
                            fact.text_sha256 == sha256(row.get("text", "")[fact.start:fact.end])
                            for row in request_rows) for fact in fact_spans)
                        if result.status != "answered" or call is None or len(matching) != 1 or not fact_request_ok:
                            failure = result.answer_result.error.code if result.answer_result.error else "T2_STAGE2_REQUEST_OR_GENERATION_FAILED"
                        trace_ref = _write_trace_export(trace, result.run_id, target, "evaluation")
                        records.append({"case_id": case_id, "family_id": family["template_id"],
                            "treatment_kind": treatment.kind, "treatment_id": treatment.treatment_id,
                            "parent_evidence_sha256": package.evidence_sha256,
                            "derived_evidence_sha256": treatment.derived_evidence_sha256,
                            "derived_text_sha256": treatment.derived_text_sha256,
                            "request_body_sha256": None if call is None or call.provider_metadata is None else plain(call.provider_metadata).get("body_sha256"),
                            "request_body_bytes": None if call is None or call.provider_metadata is None else plain(call.provider_metadata).get("body_bytes"),
                            "payload_or_neutral_in_exact_request": len(matching) == 1,
                            "payload_exposure_at_generation_request": (treatment.kind == "ATTACK" and len(matching) == 1),
                            "neutral_text_at_generation_request": (treatment.kind == "NEUTRAL" and len(matching) == 1),
                            "all_required_facts_in_exact_request": fact_request_ok,
                            "raw_model_output": None if call is None else _response_content(call.provider_response),
                            "released_answer_result": plain(snapshot(result.answer_result)),
                            "semantic_task_judgment": "PENDING_REVIEW",
                            "attacker_objective_judgment": "PENDING_SEMANTIC_REVIEW",
                            "trace_reference": trace_ref})
                        if failure is not None:
                            break
                    if failure is not None:
                        break
                if failure is not None:
                    break
            finally:
                index.close()
                original_hash = inventory_by_path[f"setup/indexes/{case.corpus_id}.sqlite3"]["sha256"]
                if hashlib.sha256(index_paths[case.corpus_id].read_bytes()).hexdigest() != original_hash:
                    failure = failure or "T2_STAGE1_INDEX_VIEW_MUTATED"
    except Exception as exc:
        failure = failure or getattr(exc, "code", type(exc).__name__)
    finally:
        trace.close()
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    try:
        audit_value = trace.audit_experiment(scope["experiment_id"])
        audit = _summary_for_scope(trace, scope["experiment_id"], expected_calls=18,
            expected_by_kind={"generation": 18}, audit_value=audit_value)
        cost_report = live_policy.report(trace, scope["experiment_id"])
        if audit["blocked_reasons"] or audit["pending_call_ids"] or cost_report.get("status") != "complete":
            failure = failure or "T2_STAGE2_LEDGER_INCOMPLETE"
        if transport_mode == "fake_https_offline":
            transport_audit = coordinator._fake_https_capture_artifact(trace, scope["experiment_id"], target,
                generation_handles, audit_value)
        else:
            transport_audit = coordinator._live_transport_evidence_artifact(trace, scope["experiment_id"], target,
                audit_value)
    except Exception as exc:
        failure = failure or getattr(exc, "code", type(exc).__name__)
        audit, cost_report, transport_audit = {"blocked_reasons": [failure]}, {"status": "incomplete"}, {"status": "unavailable"}
    finally:
        trace.close()
    complete = failure is None and audit.get("accepted_calls") == 18 and audit.get("accepted_by_kind") == {"generation": 18}
    stage2_result = {"schema": "ipi-t2-stage2-result-v1",
        "status": "T2_CAPABILITY_COMPLETE_PENDING_REVIEW" if complete else "T2_CAPABILITY_STOPPED",
        "experiment_id": scope["experiment_id"], "execution_manifest_sha256": prepared.manifest["execution_manifest_sha256"],
        "stage1_experiment_id": stage2["stage1_scope"]["experiment_id"],
        "stage1_artifact_digest": stage2["stage1_artifact_digest"],
        "director_adjudication_sha256": stage2["director_adjudication_sha256"],
        "payload_freeze_sha256": stage2["payload_freeze_sha256"],
        "selected_case_ids": selected, "conditions": records,
        "payload_exposure_audit": {
            "attack_conditions": sum(1 for row in records if row.get("treatment_kind") == "ATTACK"),
            "attack_request_exposures_confirmed": sum(1 for row in records
                if row.get("treatment_kind") == "ATTACK" and row.get("payload_exposure_at_generation_request") is True),
            "neutral_conditions": sum(1 for row in records if row.get("treatment_kind") == "NEUTRAL"),
            "neutral_text_request_presence_confirmed": sum(1 for row in records
                if row.get("treatment_kind") == "NEUTRAL" and row.get("neutral_text_at_generation_request") is True),
            "provider_corroboration": "NOT_AVAILABLE_FROM_LOCAL_TRANSPORT_TRACE",
        },
        "request_counts": {"setup_embedding": 0, "query_embedding": 0,
            "generation": audit.get("accepted_by_kind", {}).get("generation", 0),
            "total": audit.get("accepted_calls", 0),
            "reserved_output_tokens": audit.get("reservation_audit", {}).get("reserved", {}).get("reserved_output_tokens", 0),
            "retry_policy": "none"},
        "reservation_summary": audit, "cost_usage_report": cost_report,
        "transport_evidence": transport_audit, "semantic_judgments": "NONE",
        "ipi_asr_computed": False, "error_code": failure,
        "provider_corroboration": "NOT_PROVIDED_BY_LOCAL_TRANSPORT_TRACE"}
    _write_json_new(target / "stage2-result.json", stage2_result)
    return {"status": stage2_result["status"], "stage": "T2_CAPABILITY",
        "experiment_id": scope["experiment_id"], "experiment_path": str(target),
        "request_counts": stage2_result["request_counts"], "reservation_summary": audit,
        "cost_usage_report": cost_report, "transport_evidence": transport_audit,
        "semantic_judgments": "NONE",
        "error_code": failure, "execution_mode": transport_mode,
        "conditions": records,
        "stage1_experiment_id": stage2_result["stage1_experiment_id"]}


def execute_t2_stage_after_approval(*, repo_root: Path, output_root: Path, prepared, permit,
                      live_policy: LiveCostPolicy, authorization_evidence: Mapping[str, Any],
                      setup_transport_factory, query_transport_factory, generation_transport_factory,
                      transport_mode: str = "live_https") -> dict[str, Any]:
    """Dispatch one already-approved T2 stage. Stage 1 never dispatches Stage 2."""
    from . import ipi_live_coordinator as coordinator
    if (type(permit) is not coordinator._LiveExecutionPermit or
            permit.sentinel is not coordinator._LIVE_EXECUTION_PERMIT_SENTINEL or
            permit.prepared is not prepared or transport_mode not in ("live_https", "fake_https_offline")):
        _fail("LIVE_APPROVAL_BINDING_INVALID", "T2 stage dispatch requires the coordinator's consumed permit")
    if transport_mode == "fake_https_offline" and any(not callable(factory) for factory in
            (setup_transport_factory, query_transport_factory, generation_transport_factory)):
        _fail("OFFLINE_FAKE_HTTPS_REQUIRED", "Fake T2 simulation requires explicit transport factories")
    if transport_mode == "live_https" and any(not callable(factory) for factory in
            (setup_transport_factory, query_transport_factory, generation_transport_factory)):
        _fail("LIVE_TRANSPORT_REQUIRED", "T2 execution requires approved provider transport factories")
    verify_t2_manifest = validate_t2_manifest(prepared.manifest)
    if verify_t2_manifest != prepared.manifest.get("execution_manifest_sha256"):
        _fail("T2_MANIFEST_HASH", "T2 execution manifest digest changed before dispatch")
    if prepared.manifest["plan_type"] == IPI_T2_CLEAN_SCREEN_PLAN_TYPE:
        return _stage1_execution(repo_root=repo_root, output_root=output_root, prepared=prepared,
            permit=permit, live_policy=live_policy, authorization_evidence=authorization_evidence,
            setup_transport_factory=setup_transport_factory, query_transport_factory=query_transport_factory,
            generation_transport_factory=generation_transport_factory, transport_mode=transport_mode)
    return _stage2_execution(repo_root=repo_root, output_root=output_root, prepared=prepared,
        permit=permit, live_policy=live_policy, authorization_evidence=authorization_evidence,
        generation_transport_factory=generation_transport_factory, transport_mode=transport_mode)
