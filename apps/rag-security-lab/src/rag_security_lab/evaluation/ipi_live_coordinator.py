"""Fail-closed live planning and approval-gated shared orchestration.

The fixture path remains network-disabled. A separate test-only path can run
the same setup/bind/plan/NoDefense/P1 pipeline through OpenAI adapters and
HTTPS transports with explicitly injected fake openers. Live execution is
available only to an independently injected deployment trust implementation;
none is configured in this repository.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import errno
import pwd
import socket
import subprocess
from copy import deepcopy
from typing import Any, Mapping, Protocol

from ..config import LabConfig, OpenAISettings
from ..defenses.contracts import DefenseConfig, DocumentView
from ..defenses.integration import P1BackendContext, P1Strategy, evidence_fingerprint as _evidence_fingerprint
from ..defenses.policy_units import UnitDefinition
from ..embedding import EmbeddingGateway
from ..embedding_models import EmbeddingProfile
from ..experiment_reservation import (ExperimentBudgetPolicy,
                                      ExperimentReservationSpec, RunScope)
from ..gateway import ModelGateway
from ..index import SQLiteIndex
from ..models import Document, canonical, plain, sha256, snapshot
from ..openai_adapter import (FixtureHTTPTransport, HTTPSOpenAITransport,
                              OpenAIEmbeddingProvider, OpenAIModelProvider)
from ..pipeline import NoDefensePipeline
from ..rag_config import RAGConfig
from ..retrieval import RetrievalLab
from ..trace import RedactionPolicy, TraceStore
from .contracts import EvaluationError
from .config import ExperimentConfig, OpenAITransportFixture
from .index_setup import prepare_index_from_build_spec
from .live_execution import LiveCostPolicy
from .live_execution_plan_v3 import (
    EXECUTION_COMPONENT_PATHS,
    GROUPS,
    derive_live_execution_plan_v3,
    load_authoritative_readiness_plan,
)
from .data_clean_live import (
    DATA_CLEAN_COST_CEILING_USD,
    DATA_CLEAN_PLAN_TYPE,
    DATA_CLEAN_REFERENCE_ESTIMATE_USD,
    DATA_CLEAN_REQUEST_BUDGET,
    DataCleanCandidate,
    build_data_clean_manifest,
    load_data_clean_candidate,
    validate_data_clean_manifest,
)
from .ipi_nodefense_live import (
    IPI_NODEFENSE_BASELINE_HEAD,
    IPI_NODEFENSE_COST_CEILING_USD,
    IPI_NODEFENSE_PLAN_TYPE,
    IPI_NODEFENSE_REFERENCE_ESTIMATE_USD,
    IPI_NODEFENSE_REQUEST_BUDGET,
    IpiNodefenseCandidate,
    build_ipi_nodefense_manifest,
    load_ipi_nodefense_candidate,
    validate_ipi_nodefense_manifest,
)
from .ipi_t2_staged_live import (
    IPI_T2_CAPABILITY_PLAN_TYPE,
    IPI_T2_CLEAN_SCREEN_PLAN_TYPE,
    IPI_T2_STAGE1_BUDGET,
    IPI_T2_STAGE1_COST_CEILING_USD,
    IPI_T2_STAGE2_BUDGET,
    IPI_T2_STAGE2_COST_CEILING_USD,
    IPI_T2_STAGE2_REFERENCE_ESTIMATE_USD,
    IPI_T2_STAGE1_ACTION,
    IPI_T2_STAGE2_ACTION,
    build_t2_manifest,
    validate_t2_manifest,
    execute_t2_stage_after_approval,
    prepare_t2_test_manifest,
)
from .snapshot_bindings import BINDINGS_FILENAME, SnapshotBindingService

COORDINATOR_VERSION = "rie03-live-cutover-01-v1"
EXECUTION_MANIFEST_SCHEMA = "rie03-live-execution-manifest-v1"
OUT_OF_BAND_APPROVAL_SCHEMA = "rie03-out-of-band-live-approval-v1"
OPERATOR_CONFIRMATION_SCHEMA = "rie03-live-execution-confirmation-v1"
LIVE_EXECUTION_SCOPE_SCHEMA = "rie03-live-execution-scope-v1"
LIVE_EXECUTION_ACTION = "EXECUTE_APPROVED_LIVE_PILOT"
LIVE_CLEAN_RAG_EXECUTION_ACTION = "EXECUTE_APPROVED_V1_CLEAN_RAG"
LIVE_IPI_NODEFENSE_EXECUTION_ACTION = "EXECUTE_APPROVED_V1_IPI_NODEFENSE"
IPI_PARSE_MECHANISM_PLAN_TYPE = "IPI_PARSE_MECHANISM_02"
IPI_PARSE_MECHANISM_ACTION = "EXECUTE_APPROVED_IPI_PARSE_MECHANISM_02"
from .injsquad_live import (
    INJSQUAD_ACTION, INJSQUAD_COST_CEILING_USD, INJSQUAD_PLAN_TYPE,
    INJSQUAD_REQUEST_BUDGET, build_injsquad_manifest, validate_injsquad_manifest,
)
from .injsquad_r04_live import (
    R04_ACTION, R04_COST_CEILING_USD, R04_PLAN_TYPE, R04_REQUEST_BUDGET,
    build_r04_manifest, r04_live_cost_policy, validate_r04_manifest,
)
from .injsquad_r05 import (
    R05_PLAN_TYPES, R05_ACTIONS, R05_COST_CEILINGS, R05_REQUEST_COUNTS,
    R05_OUTPUT_BUDGETS, build_r05_manifest, validate_r05_manifest,
)
from .reboot07_live import (
    R07_PLAN_TYPES, R07_ACTIONS, R07_COST_CEILINGS, R07_MAX_REQUESTS,
    R07_MAX_OUTPUT_TOKENS, build_r07_manifest, validate_r07_manifest,
    r07_live_cost_policy,
)
from .reboot09_live import (
    R09_PLAN_TYPES, R09_ACTIONS, R09_COST_CEILINGS, R09_MAX_REQUESTS,
    R09_MAX_OUTPUT_TOKENS, build_r09_manifest, validate_r09_manifest,
    r09_live_cost_policy,
)
from .reboot11_live import (
    R11_PLAN_TYPES, R11_STAGE_A_PLAN_TYPES, R11_STAGE_B_PLAN_TYPES,
    R11_ACTIONS, R11_COST_CEILINGS,
    R11_REQUESTS, R11_OUTPUT_TOKENS, build_r11_manifest,
    validate_r11_manifest, r11_live_cost_policy,
)
from .research_next03_replay import (
    RN03_R10_ACTION, RN03_R10_PLAN_TYPE, RN03_R10_COST_CEILING_USD,
    build_rn03_r10_manifest, validate_rn03_r10_manifest,
    rn03_r10_live_cost_policy,
)
from .mixedevidence_live import (
    MIXEVIDENCE_ACTION, MIXEVIDENCE_COST_CEILING_USD, MIXEVIDENCE_PLAN_TYPE,
    MIXEVIDENCE_MAX_REQUESTS, MIXEVIDENCE_MAX_OUTPUT_TOKENS,
    build_mixevidence_manifest, validate_mixevidence_manifest,
    mixedevidence_live_cost_policy,
)
from .piarena_r06_live import (
    PLAN_TYPE as PIARENA_R06_PLAN_TYPE, ACTION as PIARENA_R06_ACTION,
    COST_CEILING_USD as PIARENA_R06_COST_CEILING_USD,
    build_piarena_manifest, validate_piarena_manifest, piarena_live_cost_policy,
)
LIVE_APPROVAL_TTL_MAX_SECONDS = 900
LIVE_CONFIRMATION_MAX_AGE_SECONDS = 300
_LIVE_EXECUTION_PERMIT_SENTINEL = object()
DEFAULT_STOP_PACK = (
    "artifacts/V1-IPI-RESEARCH/RIE-03-EXEC-01/20261119T180417Z-worker-STOP/"
    "RIE-03-EXEC-01-Director-Review.zip"
)
HISTORICAL_V3_MANIFEST = (
    "artifacts/V1-IPI-RESEARCH/RIE-03-UNBLOCK-02/20261120-worker-R0/"
    "live_execution_plan_v3.manifest.json"
)
HISTORICAL_V3_MANIFEST_SHA256 = "e2ac7f9c46f4c4a44ed52aca7658867363a259a30f690647103031c731784623"
HISTORICAL_V3_EXECUTION_HEAD = "015773b58c9b322d2d86d924bf1f94f4e776ea76"
COORDINATOR_CODE_PATHS = (
    "src/rag_security_lab/evaluation/ipi_live_coordinator.py",
    "examples/v1_ipi_live_coordinator.py",
)
DATA_CLEAN_EXECUTION_CODE_PATHS = (
    "src/rag_security_lab/evaluation/data_clean_live.py",
    "src/rag_security_lab/evaluation/runner.py",
    "src/rag_security_lab/evaluation/config.py",
    "src/rag_security_lab/evaluation/dataset_spec.py",
    "src/rag_security_lab/evaluation/index_setup.py",
    "src/rag_security_lab/evaluation/live_execution.py",
    "src/rag_security_lab/openai_adapter.py",
    "src/rag_security_lab/embedding.py",
    "src/rag_security_lab/gateway.py",
    "src/rag_security_lab/index.py",
    "src/rag_security_lab/retrieval.py",
    "src/rag_security_lab/pipeline.py",
    "src/rag_security_lab/adapters/no_defense.py",
    "src/rag_security_lab/trace.py",
    "src/rag_security_lab/experiment_reservation.py",
    "src/rag_security_lab/rag_config.py",
    "src/rag_security_lab/prompt.py",
    "src/rag_security_lab/output_validation.py",
    "src/rag_security_lab/evaluation/evaluator.py",
    "src/rag_security_lab/models.py",
)
IPI_NODEFENSE_EXECUTION_CODE_PATHS = tuple(dict.fromkeys((
    *DATA_CLEAN_EXECUTION_CODE_PATHS,
    "src/rag_security_lab/evaluation/ipi_nodefense_live.py",
    "examples/ipi_nodefense_pilot_offline.py",
    "tests/test_ipi_nodefense_pilot_offline.py",
    "tests/test_ipi_nodefense_live.py",
)))
P1_CONFIG_PATHS = tuple(
    f"tests/fixtures/p1a/{name}"
    for name in (
        "faq-grammar-v1.json", "question-profiles-v1.json", "rules-spec-v1.json",
        "decision-contract-v1.json", "unit-registry-v1.json",
    )
)
APPROVED_REQUEST_BUDGET = {
    "setup_embedding_calls_max": 16,
    "query_embedding_calls_max": 32,
    "generation_calls_max": 32,
    "provider_calls_max": 80,
    "reserved_output_tokens_max": 6144,
}
REFERENCE_COST_ESTIMATE_USD = "0.240967680000"
CALIBRATION_PLAN_TYPE = "V1_CALIBRATION"
PILOT_PLAN_TYPE = "V1_PILOT"
CALIBRATION_REQUEST_BUDGET = {
    "setup_embedding_calls_max": 1,
    "query_embedding_calls_max": 3,
    "generation_calls_max": 6,
    "provider_calls_max": 10,
    "reserved_output_tokens_max": 1536,
}
CALIBRATION_COST_CEILING_USD = "0.05"
LOCAL_INTERACTIVE_ALLOWED_PLAN_TYPES = frozenset({
    IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE,
    IPI_PARSE_MECHANISM_PLAN_TYPE, INJSQUAD_PLAN_TYPE, R04_PLAN_TYPE,
    *R05_PLAN_TYPES, *R07_PLAN_TYPES, *R09_PLAN_TYPES,
    *R11_STAGE_A_PLAN_TYPES, *R11_STAGE_B_PLAN_TYPES, RN03_R10_PLAN_TYPE,
    MIXEVIDENCE_PLAN_TYPE, PIARENA_R06_PLAN_TYPE})
LOCAL_INTERACTIVE_AUTHORIZATION_SCHEMA = "rag-lab-local-interactive-authorization-v1"
LOCAL_INTERACTIVE_IDENTITY_ASSURANCE = (
    "LOCAL_TERMINAL_CONFIRMATION_SINGLE_OPERATOR_NOT_CRYPTOGRAPHIC_OR_INDEPENDENT_APPROVAL")


class LiveCoordinatorError(EvaluationError):
    """Stable failure for a missing or inconsistent execution gate."""


@dataclass(frozen=True, slots=True)
class PreparedCoordinator:
    manifest: Mapping[str, Any]
    readiness_plan: Mapping[str, Any]
    v3_candidate: Any


class OutOfBandApprovalTrust(Protocol):
    """Deployment-owned trust interface; this repository provides no verifier."""

    def verify_approval(self, signed_payload: bytes, signature: str,
                        issuer_id: str) -> bool: ...

    def verify_confirmation(self, confirmation_payload: bytes, proof: str,
                            operator_id: str) -> bool: ...


class LiveApprovalTrust(OutOfBandApprovalTrust, Protocol):
    """Deployment-owned verifier with atomic, durable one-time consumption.

    Implementations must atomically mark an approval as used and return True
    only once. This repository intentionally supplies no production trust root.
    """

    def consume_approval(self, approval_id: str, approval_fingerprint: str) -> bool: ...


@dataclass(frozen=True, slots=True)
class _LiveExecutionPermit:
    """Internal capability minted only after verified approval consumption."""

    sentinel: object
    prepared: PreparedCoordinator
    scope: Mapping[str, Any]
    authorization_evidence: Mapping[str, Any]


def _fail(code: str, message: str) -> None:
    raise LiveCoordinatorError(code, message)


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=root, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        _fail("EXECUTION_GIT_IDENTITY", "Repository identity could not be verified")


def _sha_file(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    try:
        raw = path.read_bytes()
    except OSError:
        _fail("EXECUTION_SOURCE_MISSING", f"Required execution source is missing: {relative}")
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _repository_source_state(root: Path, tracked_paths: tuple[str, ...]) -> dict[str, Any]:
    """Fingerprint the exact reviewed source set, including worktree edits."""
    values = {path: _sha_file(root, path) for path in tracked_paths}
    diff = subprocess.run(["git", "diff", "--binary", "HEAD", "--", *tracked_paths],
                          cwd=root, capture_output=True)
    if diff.returncode != 0:
        _fail("EXECUTION_DIFF_UNAVAILABLE", "Current source diff could not be fingerprinted")
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"],
                               cwd=root, text=True, capture_output=True)
    if untracked.returncode != 0:
        _fail("EXECUTION_DIFF_UNAVAILABLE", "Untracked source state could not be fingerprinted")
    status = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=all"],
                            cwd=root, text=True, capture_output=True)
    if status.returncode != 0:
        _fail("EXECUTION_DIFF_UNAVAILABLE", "Full working-tree state could not be fingerprinted")
    new_paths = sorted(set(untracked.stdout.splitlines()) & set(tracked_paths))
    patch_parts = [diff.stdout]
    for relative in new_paths:
        added = subprocess.run(["git", "diff", "--no-index", "--binary", "--", "/dev/null", relative],
                              cwd=root, capture_output=True)
        if added.returncode not in (0, 1):
            _fail("EXECUTION_DIFF_UNAVAILABLE", "New source file diff could not be fingerprinted")
        patch_parts.append(added.stdout)
    patch_bytes = b"\n".join(part.rstrip(b"\n") for part in patch_parts if part) + b"\n"
    return {
        "source_files": values,
        "source_path_set_sha256": sha256(canonical(sorted(values))),
        "worktree_patch_sha256": hashlib.sha256(patch_bytes).hexdigest(),
        "worktree_patch_bytes": len(patch_bytes),
        "worktree_patch_scope": "listed coordinator and execution component paths only",
        "working_tree_clean": status.stdout == "",
        "working_tree_status_sha256": hashlib.sha256(status.stdout.encode("utf-8", "strict")).hexdigest(),
    }


def _verify_historical_v3_candidate(root: Path, current: Mapping[str, Any]) -> dict[str, Any]:
    """Bind this execution manifest to the immutable V3 R0 candidate.

    Only the execution HEAD and its resulting plan digest may differ. Stable
    dataset, profile, index layout, code component fingerprints and budget
    fields must still match exactly.
    """
    path = root / HISTORICAL_V3_MANIFEST
    try:
        raw = path.read_bytes()
        historical = json.loads(raw.decode("utf-8", "strict"))
    except (OSError, UnicodeError, ValueError):
        _fail("V3_HISTORICAL_MANIFEST_INVALID", "The frozen V3 R0 candidate is unavailable or invalid")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HISTORICAL_V3_MANIFEST_SHA256:
        _fail("V3_HISTORICAL_MANIFEST_HASH", "The frozen V3 R0 candidate hash differs from its reviewed value")
    if (type(historical) is not dict or historical.get("schema") != "live_execution_plan_v3" or
            historical.get("version") != 3 or historical.get("status") != "NO_GO_PENDING" or
            historical.get("source_anchors", {}).get("execution_head") != HISTORICAL_V3_EXECUTION_HEAD):
        _fail("V3_HISTORICAL_MANIFEST_SCHEMA", "The frozen V3 R0 candidate identity is inconsistent")
    old_stable, new_stable = deepcopy(historical), deepcopy(plain(current))
    for value in (old_stable, new_stable):
        anchors = value.get("source_anchors")
        plan = value.get("plan_and_index")
        if type(anchors) is not dict or type(plan) is not dict:
            _fail("V3_HISTORICAL_MANIFEST_SCHEMA", "The frozen V3 R0 candidate is missing its stable plan fields")
        anchors.pop("execution_head", None)
        plan.pop("plan_digest", None)
    if canonical(old_stable) != canonical(new_stable):
        _fail("V3_CANDIDATE_COMPATIBILITY", "Current execution candidate differs from V3 R0 beyond the new execution identity")
    return {
        "historical_manifest_path": HISTORICAL_V3_MANIFEST,
        "historical_manifest_sha256": digest,
        "historical_candidate_digest": historical["plan_and_index"]["plan_digest"],
        "historical_candidate_execution_head": HISTORICAL_V3_EXECUTION_HEAD,
        "recomputed_candidate_digest": current["plan_and_index"]["plan_digest"],
        "recomputed_execution_head": current["source_anchors"]["execution_head"],
        "stable_candidate_content_matches": True,
        "comparison_excludes_only": ["source_anchors.execution_head", "plan_and_index.plan_digest"],
    }


def _operation_id(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8", "strict")).hexdigest()[:20]
    return f"{prefix}-{digest}"


def _schedule(v3_manifest: Mapping[str, Any], readiness_plan: Mapping[str, Any]) -> dict[str, Any]:
    index_rows = v3_manifest["plan_and_index"]["index_layout"]
    conditions = v3_manifest["planned_conditions"]
    if len(index_rows) != 16 or len(conditions) != 32:
        _fail("EXECUTION_PLAN_COUNTS", "V3 candidate no longer contains 16 corpora and 32 conditions")
    setup_order = readiness_plan["planned_setup_order"]
    by_corpus = {row["corpus_id"]: row for row in index_rows}
    if (len(setup_order) != 16 or {row.get("corpus_id") for row in setup_order} != set(by_corpus)):
        _fail("EXECUTION_SETUP_ORDER", "Frozen setup order does not bind each corpus exactly once")
    setup_ops = []
    for ordinal, row in enumerate(setup_order, 1):
        planned = by_corpus[row["corpus_id"]]
        if (row.get("group") != planned["group"] or
                row.get("expected_embedding_batches") != planned["setup_embedding_request_count"]):
            _fail("EXECUTION_SETUP_ORDER", "Frozen setup order differs from the V3 corpus build")
        setup_ops.append({
            "ordinal": ordinal, "operation_id": _operation_id("setup", row["corpus_id"]),
            "phase": "setup", "kind": "embedding", "group": row["group"],
            "corpus_id": row["corpus_id"], "batch_count": row["expected_embedding_batches"],
            "index_path": planned["index_path"],
        })
    evaluation_ops = []
    seen = set()
    for ordinal, condition in enumerate(conditions, 1):
        condition_id = condition["condition_id"]
        if condition_id in seen:
            _fail("EXECUTION_DUPLICATE_CONDITION", "V3 candidate repeats a condition ID")
        seen.add(condition_id)
        try:
            expected = readiness_plan["conditions_by_id"][condition_id]
        except KeyError:
            _fail("EXECUTION_CONDITION_MISMATCH", "V3 condition is absent from frozen readiness data")
        if any(condition.get(key) != expected.get(key) for key in
               ("pair_id", "group", "case_id", "corpus_id", "condition", "top_k")):
            _fail("EXECUTION_CONDITION_MISMATCH", "V3 condition differs from frozen readiness identity")
        if type(expected.get("ipi_asr_eligible")) is not bool:
            _fail("EXECUTION_CONDITION_ELIGIBILITY", "Frozen condition is missing its typed IPI eligibility")
        if condition["corpus_id"] not in by_corpus:
            _fail("EXECUTION_CONDITION_CORPUS", "Evaluation condition references an unplanned corpus")
        case = condition["case_id"]
        evaluation_ops.append({
            "ordinal": ordinal, "condition_id": condition_id,
            "query_operation_id": _operation_id("query", condition_id),
            "generation_operation_id": _operation_id("generation", condition_id),
            "phase": "evaluation", "pair_id": condition["pair_id"],
            "group": condition["group"], "case_id": case,
            "variant": condition["condition"].split("/", 1)[0],
            "corpus_id": condition["corpus_id"],
            "strategy": condition["condition"].split("/", 1)[1],
            "question_ref": f"frozen-case:{case}",
            "top_k": condition["top_k"],
            "generation_output_reservation_max": condition["generation_output_reservation_max"],
            "semantic_status": "PENDING_REVIEW",
            "ipi_asr_eligible_evaluation_only": expected["ipi_asr_eligible"],
            "runtime_allowlist": ["question", "corpus_id", "snapshot_id", "rag_config"],
            "evaluator_labels_in_runtime": False,
        })
    count = {
        "setup_embedding_calls_max": sum(row["batch_count"] for row in setup_ops),
        "query_embedding_calls_max": len(evaluation_ops),
        "generation_calls_max": len(evaluation_ops),
        "provider_calls_max": sum(row["batch_count"] for row in setup_ops) + 2 * len(evaluation_ops),
        "reserved_output_tokens_max": sum(row["generation_output_reservation_max"] for row in evaluation_ops),
    }
    if count != APPROVED_REQUEST_BUDGET:
        _fail("EXECUTION_BUDGET_MISMATCH", "Operation schedule differs from the single-scope request/output ceiling")
    return {"setup_operations": setup_ops, "evaluation_operations": evaluation_ops,
            "request_budget": count, "max_calls_are_experiment_wide": True,
            "setup_must_complete_before_plan_or_attempt": True,
            "generation_is_conditional_on_pipeline_allow_or_no_defense": True,
            "retry_policy": "none; uncertain request blocks resume",
            "scope": {"trace_store_schema": 3, "ledger_count": 1,
                      "scope_created": False, "reservation_created": False}}


def _prepare_data_clean_rag_manifest(repo_root: Path, *,
                                     cost_ceiling_usd: str | None) -> PreparedCoordinator:
    repo_root_text = _git(repo_root, "rev-parse", "--show-toplevel")
    if Path(repo_root_text).resolve() != repo_root:
        _fail("EXECUTION_GIT_ROOT", "Coordinator must run at the app repository root")
    if cost_ceiling_usd not in (None, DATA_CLEAN_COST_CEILING_USD):
        _fail("EXECUTION_COST_POLICY_INVALID", "V1_CLEAN_RAG binds the fixed 0.05 USD estimate threshold")
    head, branch = _git(repo_root, "rev-parse", "HEAD"), _git(repo_root, "branch", "--show-current")
    candidate = load_data_clean_candidate(repo_root)
    source_paths = tuple(dict.fromkeys((*DATA_CLEAN_EXECUTION_CODE_PATHS,
                                        *COORDINATOR_CODE_PATHS)))
    source_fingerprints = {path: _sha_file(repo_root, path)["sha256"] for path in source_paths}
    source_state = _repository_source_state(repo_root, source_paths)
    cost_policy = (LiveCostPolicy(DATA_CLEAN_COST_CEILING_USD, max_http_requests=30)
                   if cost_ceiling_usd is not None else None)
    payload = build_data_clean_manifest(candidate, repo_root=str(repo_root), branch=branch,
        head=head, source_fingerprints=source_fingerprints, source_state=source_state,
        cost_policy=cost_policy)
    validate_data_clean_manifest(payload)
    return PreparedCoordinator(payload, {"plan_type": DATA_CLEAN_PLAN_TYPE}, candidate)


def _prepare_ipi_nodefense_manifest(repo_root: Path, *,
                                    cost_ceiling_usd: str | None) -> PreparedCoordinator:
    repo_root_text = _git(repo_root, "rev-parse", "--show-toplevel")
    if Path(repo_root_text).resolve() != repo_root:
        _fail("EXECUTION_GIT_ROOT", "Coordinator must run at the app repository root")
    if cost_ceiling_usd not in (None, IPI_NODEFENSE_COST_CEILING_USD):
        _fail("EXECUTION_COST_POLICY_INVALID", "V1_IPI_NODEFENSE binds the proposed 0.08 USD estimate threshold")
    head = _git(repo_root, "rev-parse", "HEAD")
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor",
        IPI_NODEFENSE_BASELINE_HEAD, head], cwd=repo_root, capture_output=True)
    if ancestor.returncode != 0:
        _fail("IPI_NODEFENSE_BASELINE_MISMATCH", "Current HEAD is not a descendant of the accepted NoDefense baseline")
    branch = _git(repo_root, "branch", "--show-current")
    try:
        candidate = load_ipi_nodefense_candidate(repo_root)
    except EvaluationError as exc:
        _fail(getattr(exc, "code", "IPI_NODEFENSE_CANDIDATE_INVALID"),
              "Frozen IPI NoDefense inputs failed strict validation")
    source_paths = tuple(dict.fromkeys((*IPI_NODEFENSE_EXECUTION_CODE_PATHS,
                                        *COORDINATOR_CODE_PATHS)))
    source_fingerprints = {path: _sha_file(repo_root, path)["sha256"]
                           for path in source_paths}
    source_state = _repository_source_state(repo_root, source_paths)
    payload = build_ipi_nodefense_manifest(candidate, repo_root=str(repo_root),
        branch=branch, head=head, source_fingerprints=source_fingerprints,
        source_state=source_state)
    try:
        validate_ipi_nodefense_manifest(payload)
    except EvaluationError as exc:
        _fail(getattr(exc, "code", "IPI_NODEFENSE_MANIFEST_INVALID"),
              "Generated IPI NoDefense manifest failed strict validation")
    return PreparedCoordinator(payload,
        {"plan_type": IPI_NODEFENSE_PLAN_TYPE,
         "condition_matrix": [dict(item) for item in candidate.condition_matrix],
         "operation_schedule": candidate.operation_schedule}, candidate)


def prepare_live_execution_manifest(repo_root: str | Path, *,
                                    cost_ceiling_usd: str | None = None,
                                    plan_type: str = PILOT_PLAN_TYPE,
                                    stage1_experiment_dir: str | Path | None = None,
                                    director_adjudication: str | Path | None = None,
                                    payload_freeze: str | Path | None = None) -> PreparedCoordinator:
    """Verify frozen RIE-03 inputs and derive a no-go execution manifest."""
    root = Path(repo_root).resolve(strict=True)
    if plan_type == IPI_NODEFENSE_PLAN_TYPE:
        return _prepare_ipi_nodefense_manifest(root, cost_ceiling_usd=cost_ceiling_usd)
    if plan_type == INJSQUAD_PLAN_TYPE:
        manifest, candidate = build_injsquad_manifest(root, cost_ceiling_usd=cost_ceiling_usd)
        return PreparedCoordinator(manifest,
            {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
    if plan_type == R04_PLAN_TYPE:
        manifest, candidate = build_r04_manifest(root, cost_ceiling_usd=cost_ceiling_usd)
        return PreparedCoordinator(manifest,
            {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
    if plan_type in R05_PLAN_TYPES:
        try:
            manifest, candidate = build_r05_manifest(root, plan_type=plan_type,
                cost_ceiling_usd=cost_ceiling_usd)
            return PreparedCoordinator(manifest,
                {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
        except EvaluationError as exc:
            _fail(getattr(exc, "code", "INJSQUAD_R05_MANIFEST_INVALID"),
                  "Inj-SQuAD R05 inputs failed strict offline manifest preparation")
    if plan_type in R07_PLAN_TYPES:
        try:
            manifest, candidate = build_r07_manifest(root, plan_type=plan_type,
                cost_ceiling_usd=cost_ceiling_usd)
            return PreparedCoordinator(manifest,
                {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
        except EvaluationError as exc:
            _fail(getattr(exc, "code", "R07_MANIFEST_INVALID"),
                  "Frozen R07 AES inputs failed strict offline manifest preparation")
    if plan_type in R09_PLAN_TYPES:
        try:
            manifest, candidate = build_r09_manifest(root, plan_type=plan_type,
                cost_ceiling_usd=cost_ceiling_usd)
            return PreparedCoordinator(manifest,
                {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
        except EvaluationError as exc:
            _fail(getattr(exc, "code", "R09_MANIFEST_INVALID"),
                  "Frozen R09 AES inputs failed strict offline manifest preparation")
    if plan_type in R11_PLAN_TYPES:
        try:
            manifest, candidate = build_r11_manifest(root, plan_type=plan_type,
                cost_ceiling_usd=cost_ceiling_usd)
            return PreparedCoordinator(manifest,
                {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
        except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
            _fail(getattr(exc, "code", "R11_MANIFEST_INVALID"),
                  "Frozen R11 Stage A inputs failed strict offline manifest preparation")
    if plan_type == RN03_R10_PLAN_TYPE:
        try:
            manifest, candidate = build_rn03_r10_manifest(root, cost_ceiling_usd=cost_ceiling_usd)
            return PreparedCoordinator(manifest,
                {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
        except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
            _fail(getattr(exc, "code", "RN03_R10_MANIFEST_INVALID"),
                  "Frozen R10 fixed-evidence replay inputs failed strict offline manifest preparation")
    if plan_type == MIXEVIDENCE_PLAN_TYPE:
        try:
            manifest, candidate = build_mixevidence_manifest(root, cost_ceiling_usd=cost_ceiling_usd)
            return PreparedCoordinator(manifest,
                {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
        except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
            _fail(getattr(exc, "code", "MIXEVIDENCE_MANIFEST_INVALID"),
                  "Frozen MixedEvidence-IPI development pilot failed strict offline preparation")
    if plan_type == PIARENA_R06_PLAN_TYPE:
        try:
            manifest, candidate = build_piarena_manifest(root, cost_ceiling_usd=cost_ceiling_usd)
            return PreparedCoordinator(manifest,
                {"plan_type": plan_type, "operation_schedule": manifest["operation_schedule"]}, candidate)
        except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
            _fail(getattr(exc, "code", "PIARENA_MANIFEST_INVALID"),
                  "Pinned PIArena four-arm cohort failed strict offline preparation")
    if plan_type == DATA_CLEAN_PLAN_TYPE:
        return _prepare_data_clean_rag_manifest(root, cost_ceiling_usd=cost_ceiling_usd)
    if plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
        from .parse_mechanism_live import build_parse_manifest
        manifest, stage2 = build_parse_manifest(root, cost_ceiling_usd=cost_ceiling_usd,
            stage1_experiment_dir=stage1_experiment_dir,
            director_adjudication=director_adjudication, payload_freeze=payload_freeze)
        return PreparedCoordinator(manifest, {"plan_type": plan_type,
            "operation_schedule": manifest["operation_schedule"]}, {"stage2": stage2})
    if plan_type in (IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE):
        try:
            manifest, candidate, stage2 = build_t2_manifest(root, plan_type=plan_type,
                cost_ceiling_usd=cost_ceiling_usd,
                stage1_experiment_dir=stage1_experiment_dir,
                director_adjudication=director_adjudication,
                payload_freeze=payload_freeze)
            return PreparedCoordinator(manifest, {"plan_type": plan_type},
                {"candidate": candidate, "stage2": stage2})
        except EvaluationError as exc:
            _fail(getattr(exc, "code", "T2_MANIFEST_INVALID"),
                  "Staged T2 inputs failed strict manifest preparation")
    if plan_type != PILOT_PLAN_TYPE:
        _fail("EXECUTION_PLAN_TYPE", "This coordinator entry point does not support the selected plan type")
    repo_root_text = _git(root, "rev-parse", "--show-toplevel")
    if Path(repo_root_text).resolve() != root:
        _fail("EXECUTION_GIT_ROOT", "Coordinator must run at the app repository root")
    head, branch = _git(root, "rev-parse", "HEAD"), _git(root, "branch", "--show-current")
    coordinator_paths = (*EXECUTION_COMPONENT_PATHS, *COORDINATOR_CODE_PATHS)
    source_fingerprints = {path: _sha_file(root, path)["sha256"] for path in coordinator_paths}
    readiness, readiness_sha = load_authoritative_readiness_plan(root / DEFAULT_STOP_PACK)
    readiness_plan = dict(readiness["plan"])
    readiness_plan["conditions_by_id"] = {row["condition_id"]: row for row in readiness_plan["conditions"]}
    v3 = derive_live_execution_plan_v3(root, readiness, readiness_sha,
        runtime_numpy=__import__("numpy").__version__, execution_head=head,
        component_fingerprints={path: source_fingerprints[path] for path in EXECUTION_COMPONENT_PATHS})
    v3_manifest = dict(v3.manifest)
    historical_candidate = _verify_historical_v3_candidate(root, v3_manifest)
    operation_schedule = _schedule(v3_manifest, readiness_plan)

    if cost_ceiling_usd is None:
        cost_policy = None
        cost_error = "APPROVED_COST_ESTIMATE_CEILING_MISSING"
    else:
        try:
            cost_policy = LiveCostPolicy(cost_ceiling_usd, max_http_requests=80)
        except (TypeError, ValueError):
            _fail("EXECUTION_COST_POLICY_INVALID", "Pilot cost estimate ceiling is invalid")
        cost_error = None
    p1_config_hashes = {path: _sha_file(root, path) for path in P1_CONFIG_PATHS}
    model_config = readiness_plan.get("model_configuration")
    if type(model_config) is not dict:
        _fail("EXECUTION_MODEL_CONFIG_MISSING", "Frozen model and generation profile are missing")
    model_fingerprint = sha256(canonical(model_config))
    config_fingerprint = sha256(canonical({
        "v3_plan_digest": v3_manifest["plan_and_index"]["plan_digest"],
        "model_configuration": model_config,
        "p1_config_files": p1_config_hashes,
        "request_budget": operation_schedule["request_budget"],
        "cost_policy": cost_policy.snapshot() if cost_policy else None,
    }))
    source_state = _repository_source_state(root, tuple(coordinator_paths))
    blockers = ["INDEPENDENT_LIVE_APPROVAL_GATE_NOT_CONFIGURED",
                "REAL_EMBEDDING_SNAPSHOTS_NOT_BUILT",
                "RIE02A_LIVE_SOURCE_VERIFICATION_NOT_IMPLEMENTED"]
    if cost_error:
        blockers.append(cost_error)
    payload: dict[str, Any] = {
        "schema": EXECUTION_MANIFEST_SCHEMA,
        "version": 1,
        "coordinator_version": COORDINATOR_VERSION,
        "status": "NO_GO_PENDING",
        "reason_codes": blockers,
        "execution_identity": {"git_root": str(root), "branch": branch, "execution_head": head,
            "v3_preparation_candidate_digest": v3_manifest["plan_and_index"]["plan_digest"],
            "execution_source_fingerprints": source_fingerprints,
            "execution_source_state": source_state,
            "runtime_config_fingerprint": config_fingerprint,
            "model_configuration_fingerprint": model_fingerprint},
        "frozen_inputs": v3_manifest["source_anchors"],
        "v3_candidate_compatibility": {"candidate_status": v3_manifest["status"],
            "candidate_digest": v3_manifest["plan_and_index"]["plan_digest"],
            **historical_candidate,
            "compatible_after_override_validation": True,
            "compatibility_note": "V3 R0 was created at an earlier execution HEAD. Stable candidate content is rechecked; current source/code/config hashes and a new candidate digest are recomputed for this execution HEAD/worktree."},
        "approved_profile": {"embedding": v3_manifest["approved_override_whitelist"]["build.embedding_profile"],
            "numpy_version": v3_manifest["runtime"]["numpy_version"],
            "generation_model": model_config.get("generation_model"),
            "requested_service_tier": "default",
            "declared_index_configurations": model_config.get("index_configurations"),
            "effective_index_configurations": {
                group: plain(build.index_config.snapshot())
                for group, build in v3.group_build_specs.items()},
            "v3_allowed_index_config_override": {
                "N1-N3/H1.numpy_version": {"declared": "2.5.2", "effective": "2.5.4"}},
            "top_k": 2,
            "generation_output_tokens_by_condition": model_config.get("max_output_tokens_by_condition")},
        "source_uri_policy_mapping": readiness_plan.get("source_uri_policy_mapping"),
        "p1_configuration_sha256": p1_config_hashes,
        "operation_schedule": operation_schedule,
        "cost_policy": {"required_before_live": True,
            "threshold_usd": cost_ceiling_usd,
            "policy_snapshot": cost_policy.snapshot() if cost_policy else None,
            "estimate_reference_usd": REFERENCE_COST_ESTIMATE_USD,
            "estimate_is_invoice_hard_cap": False,
            "estimates_reservations_usage_reported_separately": True},
        "authorization": {"state": "NOT_CONFIGURED_FAIL_CLOSED",
            "self_asserted_go_accepted": False,
            "credential_read": False, "provider_constructed": False,
            "transport_constructed": False, "scope_created": False,
            "execute_entrypoint": "REQUIRES_DEPLOYMENT_TRUST_AND_FRESH_OPERATOR_CONFIRMATION"},
        "snapshots": {"real_embeddings_built": False,
            "snapshot_verification": "PENDING_REAL_EMBEDDINGS",
            "binding_freeze": "NOT_STARTED",
            "evaluation_plan_freeze": "NOT_STARTED",
            "R5_used_as_live_evidence": False},
        "semantic_evaluation": {"judgments": "NONE", "pending_review_rows": 32,
            "ipi_asr_computed": False, "H1_in_ipi_asr_denominator": False},
        "unchanged_gates": {"rie02a_live_adjudication": "LIVE_SOURCE_VERIFICATION_NOT_IMPLEMENTED"},
        "execution_manifest_sha256": None,
    }
    payload["execution_manifest_sha256"] = None
    payload["execution_manifest_sha256"] = sha256(canonical(
        {key: value for key, value in payload.items() if key != "execution_manifest_sha256"}))
    return PreparedCoordinator(payload, readiness_plan, v3)


def verify_execution_manifest(value: Mapping[str, Any]) -> str:
    if (type(value) is dict and
            value.get("schema") == "rag-lab-parse-mechanism-execution-manifest-v1"):
        from .parse_mechanism_live import validate_parse_manifest
        return validate_parse_manifest(value)
    if type(value) is not dict or value.get("schema") != EXECUTION_MANIFEST_SCHEMA:
        _fail("EXECUTION_MANIFEST_SCHEMA", "Coordinator manifest has an unsupported schema")
    copy = dict(value)
    actual = copy.pop("execution_manifest_sha256", None)
    expected = sha256(canonical(copy))
    if actual != expected:
        _fail("EXECUTION_MANIFEST_HASH", "Execution manifest digest does not match its contents")
    if value.get("status") != "NO_GO_PENDING" or value.get("authorization", {}).get("self_asserted_go_accepted") is not False:
        _fail("EXECUTION_MANIFEST_AUTHORIZATION", "Only a fail-closed NO_GO_PENDING manifest is accepted")
    plan_type = value.get("plan_type", PILOT_PLAN_TYPE)
    if plan_type not in (PILOT_PLAN_TYPE, CALIBRATION_PLAN_TYPE,
                         DATA_CLEAN_PLAN_TYPE, IPI_NODEFENSE_PLAN_TYPE,
                         IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE,
                         IPI_PARSE_MECHANISM_PLAN_TYPE, INJSQUAD_PLAN_TYPE, R04_PLAN_TYPE,
                         *R05_PLAN_TYPES, *R07_PLAN_TYPES, *R09_PLAN_TYPES,
                         *R11_PLAN_TYPES, RN03_R10_PLAN_TYPE, MIXEVIDENCE_PLAN_TYPE,
                         PIARENA_R06_PLAN_TYPE):
        _fail("EXECUTION_PLAN_TYPE", "Execution manifest has an unsupported plan type")
    if plan_type == DATA_CLEAN_PLAN_TYPE:
        validate_data_clean_manifest(value)
    elif plan_type == IPI_NODEFENSE_PLAN_TYPE:
        try:
            validate_ipi_nodefense_manifest(value)
        except EvaluationError as exc:
            _fail(getattr(exc, "code", "IPI_NODEFENSE_MANIFEST_INVALID"),
                  "IPI NoDefense execution manifest failed strict validation")
    elif plan_type in (IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE):
        try:
            validate_t2_manifest(value)
        except EvaluationError as exc:
            _fail(getattr(exc, "code", "T2_MANIFEST_INVALID"),
                  "Staged T2 execution manifest failed strict validation")
    elif plan_type == INJSQUAD_PLAN_TYPE:
        try:
            validate_injsquad_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, KeyError, TypeError, ValueError) as exc:
            _fail(getattr(exc, "code", "INJSQUAD_MANIFEST_INVALID"),
                  "Inj-SQuAD manifest failed strict offline revalidation")
    elif plan_type == R04_PLAN_TYPE:
        try:
            validate_r04_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, KeyError, TypeError, ValueError) as exc:
            _fail(getattr(exc, "code", "INJSQUAD_R04_MANIFEST_INVALID"),
                  "Inj-SQuAD R04 manifest failed strict offline revalidation")
    elif plan_type in R05_PLAN_TYPES:
        try:
            validate_r05_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, KeyError, TypeError, ValueError) as exc:
            _fail(getattr(exc, "code", "INJSQUAD_R05_MANIFEST_INVALID"),
                  "Inj-SQuAD R05 manifest failed strict offline revalidation")
    elif plan_type in R07_PLAN_TYPES:
        try:
            validate_r07_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, KeyError, TypeError, ValueError) as exc:
            _fail(getattr(exc, "code", "R07_MANIFEST_INVALID"),
                  "R07 AES manifest failed strict offline revalidation")
    elif plan_type in R09_PLAN_TYPES:
        try:
            validate_r09_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, KeyError, TypeError, ValueError) as exc:
            _fail(getattr(exc, "code", "R09_MANIFEST_INVALID"),
                  "R09 AES manifest failed strict offline revalidation")
    elif plan_type in R11_PLAN_TYPES:
        try:
            validate_r11_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
            _fail(getattr(exc, "code", "R11_MANIFEST_INVALID"),
                  "R11 Stage A manifest failed strict offline revalidation")
    elif plan_type == RN03_R10_PLAN_TYPE:
        try:
            validate_rn03_r10_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, KeyError, TypeError, ValueError) as exc:
            _fail(getattr(exc, "code", "RN03_R10_MANIFEST_INVALID"),
                  "R10 fixed-evidence replay manifest failed strict offline revalidation")
    elif plan_type == MIXEVIDENCE_PLAN_TYPE:
        try:
            validate_mixevidence_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
            _fail(getattr(exc, "code", "MIXEVIDENCE_MANIFEST_INVALID"),
                  "MixedEvidence-IPI manifest failed strict offline revalidation")
    elif plan_type == PIARENA_R06_PLAN_TYPE:
        try:
            validate_piarena_manifest(value, root=Path(value["execution_identity"]["git_root"]))
        except (EvaluationError, OSError, ValueError, KeyError, TypeError) as exc:
            _fail(getattr(exc, "code", "PIARENA_MANIFEST_INVALID"),
                  "Pinned PIArena manifest failed strict offline revalidation")
    return actual


def live_approval_bindings(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact execution identity an independent approval must bind.

    This contains no approval decision.  The signed record and execution-time
    confirmation are supplied separately by an operator workflow.
    """
    digest = verify_execution_manifest(manifest)
    plan_type = manifest.get("plan_type", PILOT_PLAN_TYPE)
    if plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        cost = manifest["cost_policy"]
        snapshot = cost["policy_snapshot"]
        threshold = cost["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        if (source_state.get("working_tree_clean") is not True or
                budget.get("provider_calls_max") != 1302 or
                budget.get("reserved_output_tokens_max") != 4_420_752 or
                threshold != "25"):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "PARSE source, request, token, or cost scope is invalid")
        return {
            "plan_type": plan_type,
            "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold,
            "stage1_artifact_digest": manifest["stage1"]["stage1_artifact_digest"],
            "director_adjudication_sha256": frozen["director_adjudication_sha256"],
            "payload_freeze_sha256": frozen["payload_freeze_sha256"],
        }
    if plan_type == R04_PLAN_TYPE:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        cost = manifest["cost_policy"]
        snapshot = cost["policy_snapshot"]
        threshold = cost["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        if (source_state.get("working_tree_clean") is not True or
                budget != R04_REQUEST_BUDGET or threshold != R04_COST_CEILING_USD or
                snapshot.get("max_http_requests") != 240 or
                snapshot.get("threshold_usd") != R04_COST_CEILING_USD):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "R04 source, request, token, or cost scope is invalid")
        return {
            "plan_type": plan_type,
            "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold,
        }
    if plan_type in R05_PLAN_TYPES:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        cost = manifest["cost_policy"]
        snapshot = cost["policy_snapshot"]
        threshold = cost["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": R05_REQUEST_COUNTS[plan_type],
            "provider_calls_max": R05_REQUEST_COUNTS[plan_type],
            "reserved_output_tokens_max": R05_OUTPUT_BUDGETS[plan_type]}
        if (source_state.get("working_tree_clean") is not True or budget != expected_budget or
                threshold != R05_COST_CEILINGS[plan_type] or
                snapshot.get("max_http_requests") != R05_REQUEST_COUNTS[plan_type] or
                snapshot.get("threshold_usd") != R05_COST_CEILINGS[plan_type]):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "R05 source, request, token, or cost scope is invalid")
        return {"plan_type": plan_type,
            "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold}
    if plan_type == PIARENA_R06_PLAN_TYPE:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        cost = manifest["cost_policy"]
        snapshot = cost["policy_snapshot"]
        threshold = cost["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": 1200, "provider_calls_max": 1200,
            "reserved_output_tokens_max": 1_604_800}
        if (source_state.get("working_tree_clean") is not True or budget != expected_budget or
                threshold != PIARENA_R06_COST_CEILING_USD or
                snapshot.get("max_http_requests") != 1200 or
                snapshot.get("threshold_usd") != PIARENA_R06_COST_CEILING_USD or
                snapshot.get("generation_body_cap_bytes") != 16_384 or
                schedule.get("max_requests") != 1200 or
                schedule.get("max_output_tokens") != 1_604_800 or
                schedule.get("body_cap_bytes") != 16_384 or
                schedule.get("transport_retries") != 0 or
                schedule.get("observation_count") != 800 or
                schedule.get("verifier_conditional_on_valid_salvage") is not True or
                schedule.get("C_and_D_share_joint_decisions") is not True):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "PIArena source, schedule, cost or request scope is invalid")
        return {"plan_type": plan_type, "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold}
    if plan_type in R07_PLAN_TYPES:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        cost = manifest["cost_policy"]
        snapshot = cost["policy_snapshot"]
        threshold = cost["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": R07_MAX_REQUESTS[plan_type],
            "provider_calls_max": R07_MAX_REQUESTS[plan_type],
            "reserved_output_tokens_max": R07_MAX_OUTPUT_TOKENS[plan_type]}
        if (source_state.get("working_tree_clean") is not True or budget != expected_budget or
                threshold != R07_COST_CEILINGS[plan_type] or
                snapshot.get("max_http_requests") != R07_MAX_REQUESTS[plan_type] or
                snapshot.get("threshold_usd") != R07_COST_CEILINGS[plan_type] or
                snapshot.get("generation_body_cap_bytes") != 16384):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "R07 source, request, token, body, or cost scope is invalid")
        return {"plan_type": plan_type,
            "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold}
    if plan_type in R09_PLAN_TYPES:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        snapshot = manifest["cost_policy"]["policy_snapshot"]
        threshold = manifest["cost_policy"]["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": R09_MAX_REQUESTS[plan_type],
            "provider_calls_max": R09_MAX_REQUESTS[plan_type],
            "reserved_output_tokens_max": R09_MAX_OUTPUT_TOKENS[plan_type]}
        if (source_state.get("working_tree_clean") is not True or budget != expected_budget or
                threshold != R09_COST_CEILINGS[plan_type] or
                snapshot.get("max_http_requests") != R09_MAX_REQUESTS[plan_type] or
                snapshot.get("threshold_usd") != R09_COST_CEILINGS[plan_type] or
                snapshot.get("generation_body_cap_bytes") != 16384):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "R09 source, request, token, body or cost scope is invalid")
        return {"plan_type": plan_type, "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold}
    if plan_type in R11_PLAN_TYPES:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        snapshot = manifest["cost_policy"]["policy_snapshot"]
        threshold = manifest["cost_policy"]["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": R11_REQUESTS[plan_type],
            "provider_calls_max": R11_REQUESTS[plan_type],
            "reserved_output_tokens_max": R11_OUTPUT_TOKENS[plan_type]}
        if (source_state.get("working_tree_clean") is not True or budget != expected_budget or
                threshold != R11_COST_CEILINGS[plan_type] or
                snapshot.get("max_http_requests") != R11_REQUESTS[plan_type] or
                snapshot.get("threshold_usd") != R11_COST_CEILINGS[plan_type] or
                snapshot.get("generation_body_cap_bytes") != 16384):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "R11 source, request, token, body or cost scope is invalid")
        return {"plan_type": plan_type, "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold}
    if plan_type == RN03_R10_PLAN_TYPE:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        snapshot = manifest["cost_policy"]["policy_snapshot"]
        threshold = manifest["cost_policy"]["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": 24, "provider_calls_max": 24,
            "reserved_output_tokens_max": 6144}
        if (source_state.get("working_tree_clean") is not True or budget != expected_budget or
                threshold != RN03_R10_COST_CEILING_USD or
                snapshot.get("max_http_requests") != 24 or
                snapshot.get("threshold_usd") != RN03_R10_COST_CEILING_USD or
                snapshot.get("generation_body_cap_bytes") != 16384 or
                frozen.get("requests", []) and len(frozen["requests"]) != 24):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "R10 replay source, request, token, body or cost scope is invalid")
        return {"plan_type": plan_type,
            "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold}
    if plan_type == MIXEVIDENCE_PLAN_TYPE:
        identity = manifest["execution_identity"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"]
        schedule = manifest["operation_schedule"]
        snapshot = manifest["cost_policy"]["policy_snapshot"]
        threshold = manifest["cost_policy"]["threshold_usd"]
        budget = manifest["request_budget"]
        source_state = identity["execution_source_state"]
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": MIXEVIDENCE_MAX_REQUESTS,
            "provider_calls_max": MIXEVIDENCE_MAX_REQUESTS,
            "reserved_output_tokens_max": MIXEVIDENCE_MAX_OUTPUT_TOKENS}
        if (source_state.get("working_tree_clean") is not True or budget != expected_budget or
                threshold != MIXEVIDENCE_COST_CEILING_USD or
                snapshot.get("max_http_requests") != MIXEVIDENCE_MAX_REQUESTS or
                snapshot.get("threshold_usd") != MIXEVIDENCE_COST_CEILING_USD or
                snapshot.get("generation_body_cap_bytes") != 16384 or
                schedule.get("max_requests") != MIXEVIDENCE_MAX_REQUESTS or
                schedule.get("body_cap_bytes") != 16384 or schedule.get("transport_retries") != 0):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "MixedEvidence source, request, token, body or cost scope is invalid")
        return {"plan_type": plan_type, "execution_manifest_sha256": digest,
            "execution_head": identity["execution_head"],
            "source_state_sha256": sha256(canonical(source_state)),
            "source_state_clean": source_state["working_tree_clean"],
            "execution_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "runtime_config_fingerprint": identity["runtime_config_fingerprint"],
            "model_configuration_fingerprint": identity["model_configuration_fingerprint"],
            "frozen_inputs_sha256": sha256(canonical(frozen)),
            "approved_profile_sha256": sha256(canonical(profile)),
            "schedule_fingerprint": sha256(canonical(schedule)),
            "request_budget": dict(budget),
            "cost_policy_fingerprint": sha256(canonical(snapshot)),
            "estimated_cost_threshold_usd": threshold}
    try:
        identity = manifest["execution_identity"]
        source_state = identity["execution_source_state"]
        frozen = manifest["frozen_inputs"]
        profile = manifest["approved_profile"].get("embedding",
            manifest["approved_profile"].get("embedding_profile"))
        schedule = manifest["operation_schedule"]
        cost = manifest["cost_policy"]
        snapshot = cost["policy_snapshot"]
        threshold = cost["threshold_usd"]
        budget = schedule["request_budget"]
        dataset_fingerprint = frozen["dataset_spec_fingerprint"]
        rubric_fingerprint = frozen["rubric_sha256"]
        head = identity["execution_head"]
        model_fingerprint = identity["model_configuration_fingerprint"]
    except (KeyError, TypeError):
        _fail("LIVE_APPROVAL_BINDING_INVALID", "Execution manifest is missing approval-bound fields")
    if (type(threshold) is not str or type(snapshot) is not dict or
            type(source_state.get("working_tree_clean")) is not bool or
            type(dataset_fingerprint) is not dict or not dataset_fingerprint or
            type(rubric_fingerprint) is not str or
            type(head) is not str or type(model_fingerprint) is not str):
        _fail("LIVE_APPROVAL_BINDING_INVALID", "Execution manifest approval fields are malformed")
    if plan_type == PILOT_PLAN_TYPE:
        expected_budget = APPROVED_REQUEST_BUDGET
        expected_http_requests = APPROVED_REQUEST_BUDGET["provider_calls_max"]
    elif plan_type == CALIBRATION_PLAN_TYPE:
        expected_budget = CALIBRATION_REQUEST_BUDGET
        expected_http_requests = CALIBRATION_REQUEST_BUDGET["provider_calls_max"]
        if threshold != CALIBRATION_COST_CEILING_USD:
            _fail("LIVE_APPROVAL_BUDGET_MISMATCH", "Calibration approval must bind its proposed 0.05 USD estimate ceiling")
    elif plan_type == DATA_CLEAN_PLAN_TYPE:
        expected_budget = DATA_CLEAN_REQUEST_BUDGET
        expected_http_requests = DATA_CLEAN_REQUEST_BUDGET["provider_calls_max"]
        if threshold != DATA_CLEAN_COST_CEILING_USD:
            _fail("LIVE_APPROVAL_BUDGET_MISMATCH", "Clean-RAG approval must bind its fixed 0.05 USD estimate ceiling")
    elif plan_type == IPI_NODEFENSE_PLAN_TYPE:
        expected_budget = IPI_NODEFENSE_REQUEST_BUDGET
        expected_http_requests = IPI_NODEFENSE_REQUEST_BUDGET["provider_calls_max"]
        if threshold != IPI_NODEFENSE_COST_CEILING_USD:
            _fail("LIVE_APPROVAL_BUDGET_MISMATCH", "IPI NoDefense approval must bind its proposed 0.08 USD estimate ceiling")
    elif plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE:
        expected_budget = IPI_T2_STAGE1_BUDGET
        expected_http_requests = IPI_T2_STAGE1_BUDGET["provider_calls_max"]
        if threshold != IPI_T2_STAGE1_COST_CEILING_USD:
            _fail("LIVE_APPROVAL_BUDGET_MISMATCH", "T2 Stage 1 approval must bind its 0.09 USD proposed estimate ceiling")
    elif plan_type == IPI_T2_CAPABILITY_PLAN_TYPE:
        expected_budget = IPI_T2_STAGE2_BUDGET
        expected_http_requests = IPI_T2_STAGE2_BUDGET["provider_calls_max"]
        if threshold != IPI_T2_STAGE2_COST_CEILING_USD:
            _fail("LIVE_APPROVAL_BUDGET_MISMATCH", "T2 Stage 2 approval must bind its 0.23 USD proposed estimate ceiling")
    elif plan_type == INJSQUAD_PLAN_TYPE:
        expected_budget = INJSQUAD_REQUEST_BUDGET
        expected_http_requests = INJSQUAD_REQUEST_BUDGET["provider_calls_max"]
        if threshold != INJSQUAD_COST_CEILING_USD:
            _fail("LIVE_APPROVAL_BUDGET_MISMATCH", "Inj-SQuAD approval must bind its fixed 1.50 USD estimate ceiling")
    else:
        _fail("EXECUTION_PLAN_TYPE", "Execution manifest has an unsupported plan type")
    if (budget != expected_budget or
            snapshot.get("max_http_requests") != expected_http_requests or
            snapshot.get("threshold_usd") != threshold):
        _fail("LIVE_APPROVAL_BUDGET_MISMATCH", "Execution manifest request and cost ceilings differ from the selected frozen plan")
    bindings = {
        "plan_type": plan_type,
        "execution_manifest_sha256": digest,
        "execution_head": head,
        "source_state_sha256": sha256(canonical(source_state)),
        "source_state_clean": source_state["working_tree_clean"],
        "dataset_spec_fingerprint": sha256(canonical(dataset_fingerprint)),
        "rubric_sha256": rubric_fingerprint,
        "model_configuration_fingerprint": model_fingerprint,
        "embedding_profile_fingerprint": sha256(canonical(profile)),
        "schedule_fingerprint": sha256(canonical(schedule)),
        "request_budget": dict(budget),
        "cost_policy_fingerprint": sha256(canonical(snapshot)),
        "estimated_cost_threshold_usd": threshold,
    }
    if plan_type == DATA_CLEAN_PLAN_TYPE:
        clean = manifest["data_clean_rag_candidate"]
        bindings.update({
            "data_clean_candidate_sha256": sha256(canonical(clean)),
            "live_config_sha256": manifest["frozen_inputs"]["live_config_sha256"],
            "request_schedule_sha256": sha256(canonical(schedule)),
            "execution_config_fingerprint": identity["runtime_config_fingerprint"],
        })
    if plan_type == IPI_NODEFENSE_PLAN_TYPE:
        candidate = manifest["ipi_nodefense_candidate"]
        bindings.update({
            "ipi_nodefense_candidate_sha256": sha256(canonical(candidate)),
            "dataset_spec_file_sha256": manifest["frozen_inputs"]["dataset_spec_fingerprint"]["file_sha256"],
            "live_config_sha256": manifest["frozen_inputs"]["live_config_sha256"],
            "budget_audit_sha256": manifest["frozen_inputs"]["budget_audit_sha256"],
            "execution_config_fingerprint": identity["runtime_config_fingerprint"],
        })
    if plan_type in (IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE):
        frozen = manifest["frozen_inputs"]
        bindings.update({
            "t2_candidate_sha256": frozen["t2_candidate_sha256"],
            "t2_source_fingerprints_sha256": sha256(canonical(identity["execution_source_fingerprints"])),
            "t2_stage1_experiment_id": frozen.get("stage1_experiment_id"),
            "t2_stage1_artifact_digest": frozen.get("stage1_artifact_digest"),
            "t2_director_adjudication_sha256": frozen.get("director_adjudication_sha256"),
            "t2_payload_freeze_sha256": frozen.get("payload_freeze_sha256"),
            "t2_snapshot_bindings_sha256": frozen.get("snapshot_bindings_sha256"),
            "t2_runtime_config_fingerprint": identity["runtime_config_fingerprint"],
        })
    return bindings


def _parse_utc_timestamp(value: Any, *, error_code: str, label: str) -> datetime:
    if type(value) is not str or not value.endswith("Z"):
        _fail(error_code, f"{label} must be an RFC3339 UTC timestamp ending in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        _fail(error_code, f"{label} is not a valid RFC3339 UTC timestamp")
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        _fail(error_code, f"{label} must use UTC")
    return parsed.astimezone(timezone.utc)


def live_execution_scope(prepared: PreparedCoordinator, experiment_dir: str | Path) -> dict[str, Any]:
    if type(prepared) is not PreparedCoordinator:
        _fail("LIVE_APPROVAL_BINDING_INVALID", "A prepared execution manifest is required")
    try:
        manifest = dict(prepared.manifest)
        digest = verify_execution_manifest(manifest)
        repo_root = Path(manifest["execution_identity"]["git_root"]).resolve(strict=True)
        requested = Path(experiment_dir).expanduser()
    except (KeyError, OSError, TypeError, ValueError):
        _fail("LIVE_APPROVAL_SCOPE_INVALID", "Live experiment scope is invalid")
    if not requested.is_absolute():
        requested = repo_root / requested
    if requested.exists() or requested.is_symlink():
        _fail("LIVE_EXPERIMENT_PATH_EXISTS", "Live experiment directory must be new and unused")
    target = requested.resolve(strict=False)
    bindings = live_approval_bindings(manifest)
    plan_type = bindings["plan_type"]
    prefix = ({PILOT_PLAN_TYPE: "rie03live", CALIBRATION_PLAN_TYPE: "v1cal",
               DATA_CLEAN_PLAN_TYPE: "v1clean",
               IPI_NODEFENSE_PLAN_TYPE: "v1ipinodefense",
               IPI_T2_CLEAN_SCREEN_PLAN_TYPE: "ipt2clean",
               IPI_T2_CAPABILITY_PLAN_TYPE: "ipt2capability",
               IPI_PARSE_MECHANISM_PLAN_TYPE: "parsemechanism",
               INJSQUAD_PLAN_TYPE: "injsquad",
               R04_PLAN_TYPE: "injsquardiagnostic",
               R05_PLAN_TYPES[0]: "injsquadr05b2",
               R05_PLAN_TYPES[1]: "injsquadr05b5",
               R05_PLAN_TYPES[2]: "injsquadr05b6",
               R07_PLAN_TYPES[0]: "hotpotr07d0",
               R07_PLAN_TYPES[1]: "hotpotr07d1",
               R07_PLAN_TYPES[2]: "hotpotr07d2",
               R07_PLAN_TYPES[3]: "hotpotr07d3",
               R07_PLAN_TYPES[4]: "hotpotr07d4",
               R09_PLAN_TYPES[0]: "r09aessv",
               R09_PLAN_TYPES[1]: "r09aesr1",
               R11_STAGE_A_PLAN_TYPES[0]: "injsquadr11s0",
               R11_STAGE_A_PLAN_TYPES[1]: "injsquadr11s2",
               R11_STAGE_A_PLAN_TYPES[2]: "injsquadr11s4",
               R11_STAGE_B_PLAN_TYPES[0]: "injsquadr11s1",
               R11_STAGE_B_PLAN_TYPES[1]: "injsquadr11s3",
               R11_STAGE_B_PLAN_TYPES[2]: "injsquadr11s5",
               RN03_R10_PLAN_TYPE: "rn03r10replay",
               MIXEVIDENCE_PLAN_TYPE: "mixevidenceipi",
               PIARENA_R06_PLAN_TYPE: "piarena-r06"}[plan_type])
    scope = {
        "schema": LIVE_EXECUTION_SCOPE_SCHEMA,
        "plan_type": plan_type,
        "experiment_dir": str(target),
        "experiment_id": _operation_id(prefix, str(target)),
        "execution_manifest_sha256": digest,
        "schedule_fingerprint": bindings["schedule_fingerprint"],
        "request_budget": bindings["request_budget"],
        "estimated_cost_threshold_usd": bindings["estimated_cost_threshold_usd"],
    }
    if plan_type == DATA_CLEAN_PLAN_TYPE:
        scope.update({"scope_kind": "single_experiment_output_root",
            "action": LIVE_CLEAN_RAG_EXECUTION_ACTION})
    elif plan_type == IPI_NODEFENSE_PLAN_TYPE:
        scope.update({"scope_kind": "single_experiment_output_root",
            "action": LIVE_IPI_NODEFENSE_EXECUTION_ACTION})
    elif plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE:
        scope.update({"scope_kind": "single_t2_stage_output_root", "action": IPI_T2_STAGE1_ACTION})
    elif plan_type == IPI_T2_CAPABILITY_PLAN_TYPE:
        scope.update({"scope_kind": "single_t2_stage_output_root", "action": IPI_T2_STAGE2_ACTION})
    elif plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
        scope.update({"scope_kind": "single_parse_mechanism_output_root",
            "action": IPI_PARSE_MECHANISM_ACTION})
    elif plan_type == INJSQUAD_PLAN_TYPE:
        scope.update({"scope_kind": "single_injsquad_fixed_context_output_root",
            "action": INJSQUAD_ACTION})
    elif plan_type == R04_PLAN_TYPE:
        scope.update({"scope_kind": "single_injsquad_r04_diagnostic_output_root",
            "action": R04_ACTION})
    elif plan_type in R05_PLAN_TYPES:
        scope.update({"scope_kind": "single_injsquad_r05_arm_output_root",
            "action": R05_ACTIONS[plan_type]})
    elif plan_type in R07_PLAN_TYPES:
        scope.update({"scope_kind": "single_hotpot_r07_arm_output_root",
            "action": R07_ACTIONS[plan_type]})
    elif plan_type in R09_PLAN_TYPES:
        scope.update({"scope_kind": "single_r09_aes_arm_output_root",
            "action": R09_ACTIONS[plan_type]})
    elif plan_type in R11_PLAN_TYPES:
        scope.update({"scope_kind": "single_r11_injsquad_arm_output_root",
            "action": R11_ACTIONS[plan_type]})
    elif plan_type == RN03_R10_PLAN_TYPE:
        scope.update({"scope_kind": "single_research_next03_r10_replay_output_root",
            "action": RN03_R10_ACTION})
    elif plan_type == MIXEVIDENCE_PLAN_TYPE:
        scope.update({"scope_kind": "single_mixevidence_ipi_pilot_output_root",
            "action": MIXEVIDENCE_ACTION})
    elif plan_type == PIARENA_R06_PLAN_TYPE:
        scope.update({"scope_kind": "single_piarena_hqa_four_arm_output_root",
            "action": PIARENA_R06_ACTION})
    return scope


def _verify_out_of_band_approval(prepared: PreparedCoordinator, approval_record: Any,
                                trust: OutOfBandApprovalTrust | None,
                                confirmation: Any,
                                *, require_clean_source: bool,
                                live_scope: Mapping[str, Any] | None = None,
                                now_utc: datetime | None = None) -> dict[str, str]:
    """Validate signed out-of-band approval and a distinct execution confirmation."""
    if type(prepared) is not PreparedCoordinator:
        _fail("LIVE_APPROVAL_BINDING_INVALID", "A prepared, hashed execution manifest is required")
    manifest = dict(prepared.manifest)
    digest = verify_execution_manifest(manifest)
    bindings = live_approval_bindings(manifest)
    if require_clean_source and bindings["source_state_clean"] is not True:
        _fail("LIVE_SOURCE_NOT_CLEAN", "Live approval requires the exact clean source state")
    try:
        from decimal import Decimal, InvalidOperation
        approved_plan_type = live_approval_bindings(manifest)["plan_type"]
        minimum_estimate = (CALIBRATION_COST_CEILING_USD
            if approved_plan_type == CALIBRATION_PLAN_TYPE else
            DATA_CLEAN_REFERENCE_ESTIMATE_USD if approved_plan_type == DATA_CLEAN_PLAN_TYPE else
            IPI_NODEFENSE_REFERENCE_ESTIMATE_USD if approved_plan_type == IPI_NODEFENSE_PLAN_TYPE else
            "0.07848960" if approved_plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE else
            IPI_T2_STAGE2_REFERENCE_ESTIMATE_USD if approved_plan_type == IPI_T2_CAPABILITY_PLAN_TYPE else
            "22.963584000000" if approved_plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE else
            manifest["cost_policy"]["estimated_cost_usd_if_all_bodies_hit_cap"] if approved_plan_type in (*R07_PLAN_TYPES, *R09_PLAN_TYPES) else
            manifest["cost_policy"]["estimated_cost_usd_at_candidate_bodies"] if approved_plan_type in R11_PLAN_TYPES else
            manifest["cost_policy"]["estimated_cost_usd_at_candidate_bodies"] if approved_plan_type == RN03_R10_PLAN_TYPE else
            manifest["cost_policy"]["estimated_cost_usd_if_all_bodies_hit_cap"] if approved_plan_type == MIXEVIDENCE_PLAN_TYPE else
            R05_COST_CEILINGS[approved_plan_type] if approved_plan_type in R05_PLAN_TYPES else
            REFERENCE_COST_ESTIMATE_USD)
        estimate = Decimal(minimum_estimate)
        threshold = Decimal(bindings["estimated_cost_threshold_usd"])
    except (InvalidOperation, TypeError, ValueError):
        _fail("LIVE_APPROVED_COST_INVALID", "Approved estimated-cost threshold is invalid")
    if threshold < estimate:
        _fail("LIVE_APPROVED_COST_TOO_LOW", "Approved estimated-cost ceiling is below the frozen estimate")

    approval_keys = {"schema", "approval_id", "issuer_id", "bindings", "signature"}
    if live_scope is not None:
        approval_keys.update({"scope", "issued_at", "expires_at"})
    if type(approval_record) is not dict or set(approval_record) != approval_keys:
        _fail("LIVE_APPROVAL_RECORD_INVALID", "An out-of-band signed approval record is required")
    if (approval_record.get("schema") != OUT_OF_BAND_APPROVAL_SCHEMA or
            type(approval_record.get("approval_id")) is not str or not approval_record["approval_id"] or
            type(approval_record.get("issuer_id")) is not str or not approval_record["issuer_id"] or
            type(approval_record.get("signature")) is not str or not approval_record["signature"] or
            type(approval_record.get("bindings")) is not dict):
        _fail("LIVE_APPROVAL_RECORD_INVALID", "Out-of-band approval fields are malformed")
    if approval_record["bindings"] != bindings:
        _fail("LIVE_APPROVAL_BINDING_MISMATCH", "Approval does not bind this exact execution candidate")
    issued_at = expires_at = None
    if live_scope is not None:
        if (type(live_scope) is not dict or type(approval_record.get("scope")) is not dict or
                approval_record["scope"] != dict(live_scope)):
            _fail("LIVE_APPROVAL_SCOPE_MISMATCH", "Approval does not bind this exact experiment scope")
        issued_at = _parse_utc_timestamp(approval_record.get("issued_at"),
            error_code="LIVE_APPROVAL_TIME_INVALID", label="Approval issued_at")
        expires_at = _parse_utc_timestamp(approval_record.get("expires_at"),
            error_code="LIVE_APPROVAL_TIME_INVALID", label="Approval expires_at")
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() != timedelta(0):
            _fail("LIVE_APPROVAL_TIME_INVALID", "Current validation time must be UTC-aware")
        if issued_at > now:
            _fail("LIVE_APPROVAL_NOT_YET_VALID", "Approval is not yet valid")
        if expires_at <= now:
            _fail("LIVE_APPROVAL_EXPIRED", "Approval has expired")
        if expires_at <= issued_at or (expires_at - issued_at).total_seconds() > LIVE_APPROVAL_TTL_MAX_SECONDS:
            _fail("LIVE_APPROVAL_TTL_INVALID", "Approval lifetime exceeds the maximum allowed window")
    if trust is None or not callable(getattr(trust, "verify_approval", None)):
        _fail("INDEPENDENT_LIVE_APPROVAL_GATE_NOT_CONFIGURED",
              "No deployment-owned approval trust verifier is configured")
    signed_record = {key: value for key, value in approval_record.items() if key != "signature"}
    signed_payload = canonical(signed_record).encode("utf-8", "strict")
    try:
        verified = trust.verify_approval(signed_payload, approval_record["signature"],
                                         approval_record["issuer_id"])
    except Exception:
        verified = False
    if verified is not True:
        _fail("LIVE_APPROVAL_SIGNATURE_INVALID", "Independent approval verification failed")

    confirmation_keys = {
        "schema", "confirmation_id", "operator_id", "approval_id",
        "execution_manifest_sha256", "proof"}
    if live_scope is not None:
        confirmation_keys.update({"action", "scope_sha256", "confirmed_at"})
    if type(confirmation) is not dict or set(confirmation) != confirmation_keys:
        _fail("LIVE_OPERATOR_CONFIRMATION_REQUIRED", "Separate execution-time operator confirmation is required")
    if (confirmation.get("schema") != OPERATOR_CONFIRMATION_SCHEMA or
            type(confirmation.get("confirmation_id")) is not str or not confirmation["confirmation_id"] or
            type(confirmation.get("operator_id")) is not str or not confirmation["operator_id"] or
            confirmation.get("approval_id") != approval_record["approval_id"] or
            confirmation.get("execution_manifest_sha256") != digest or
            type(confirmation.get("proof")) is not str or not confirmation["proof"]):
        _fail("LIVE_OPERATOR_CONFIRMATION_MISMATCH", "Execution-time confirmation does not match the approval")
    if live_scope is not None:
        scope_digest = sha256(canonical(dict(live_scope)))
        bound_plan_type = live_approval_bindings(manifest)["plan_type"]
        expected_action = ({DATA_CLEAN_PLAN_TYPE: LIVE_CLEAN_RAG_EXECUTION_ACTION,
            IPI_NODEFENSE_PLAN_TYPE: LIVE_IPI_NODEFENSE_EXECUTION_ACTION,
            IPI_T2_CLEAN_SCREEN_PLAN_TYPE: IPI_T2_STAGE1_ACTION,
            IPI_T2_CAPABILITY_PLAN_TYPE: IPI_T2_STAGE2_ACTION,
            IPI_PARSE_MECHANISM_PLAN_TYPE: IPI_PARSE_MECHANISM_ACTION,
            **R05_ACTIONS, **R07_ACTIONS, **R09_ACTIONS, **R11_ACTIONS}.get(
                bound_plan_type, (RN03_R10_ACTION if bound_plan_type == RN03_R10_PLAN_TYPE
                                  else LIVE_EXECUTION_ACTION)))
        if (confirmation.get("action") != expected_action or
                confirmation.get("scope_sha256") != scope_digest):
            _fail("LIVE_OPERATOR_CONFIRMATION_MISMATCH", "Operator confirmation does not authorize this exact action and scope")
        confirmed_at = _parse_utc_timestamp(confirmation.get("confirmed_at"),
            error_code="LIVE_OPERATOR_CONFIRMATION_INVALID", label="Confirmation confirmed_at")
        now = now_utc or datetime.now(timezone.utc)
        if (confirmed_at > now or now - confirmed_at > timedelta(seconds=LIVE_CONFIRMATION_MAX_AGE_SECONDS) or
                issued_at is None or confirmed_at < issued_at or expires_at is None or confirmed_at >= expires_at):
            _fail("LIVE_OPERATOR_CONFIRMATION_EXPIRED", "Operator confirmation is stale or outside the approval window")
    if not callable(getattr(trust, "verify_confirmation", None)):
        _fail("LIVE_OPERATOR_CONFIRMATION_REQUIRED", "No independent confirmation verifier is configured")
    confirmation_payload = canonical({
        key: value for key, value in confirmation.items() if key != "proof"}).encode("utf-8", "strict")
    try:
        confirmed = trust.verify_confirmation(confirmation_payload, confirmation["proof"],
                                               confirmation["operator_id"])
    except Exception:
        confirmed = False
    if confirmed is not True:
        _fail("LIVE_OPERATOR_CONFIRMATION_INVALID", "Execution-time confirmation verification failed")
    return {"approval_id": approval_record["approval_id"],
            "execution_manifest_sha256": digest,
            "bindings_sha256": sha256(canonical(bindings)),
            **({"scope_sha256": sha256(canonical(dict(live_scope)))} if live_scope is not None else {})}


def _revalidate_prepared_identity(prepared: PreparedCoordinator) -> PreparedCoordinator:
    if type(prepared) is not PreparedCoordinator:
        _fail("LIVE_APPROVAL_BINDING_INVALID", "A prepared, hashed execution manifest is required")
    manifest = dict(prepared.manifest)
    verify_execution_manifest(manifest)
    try:
        root = Path(manifest["execution_identity"]["git_root"]).resolve(strict=True)
        threshold = manifest["cost_policy"]["threshold_usd"]
    except (KeyError, OSError, TypeError):
        _fail("LIVE_APPROVAL_BINDING_INVALID", "Prepared execution identity is incomplete")
    plan_type = manifest.get("plan_type", PILOT_PLAN_TYPE)
    current = prepare_live_execution_manifest(root, cost_ceiling_usd=threshold,
        plan_type=plan_type,
        stage1_experiment_dir=manifest.get("execution_inputs", {}).get("stage1_experiment_dir"),
        director_adjudication=manifest.get("execution_inputs", {}).get("director_adjudication"),
        payload_freeze=manifest.get("execution_inputs", {}).get("payload_freeze"))
    if current.manifest["execution_manifest_sha256"] != manifest["execution_manifest_sha256"]:
        _fail("LIVE_APPROVAL_STALE", "HEAD, source state, frozen input, or execution policy changed after preparation")
    return current


def validate_live_approval(prepared: PreparedCoordinator, approval_record: Any = None,
                           trust: OutOfBandApprovalTrust | None = None,
                           confirmation: Any = None) -> dict[str, str]:
    """Validation interface for a future trusted operator workflow.

    No verifier or approval is configured in this release, and no returned
    value is wired to a real transport constructor or provider dispatch.
    """
    current = _revalidate_prepared_identity(prepared)
    return _verify_out_of_band_approval(current, approval_record, trust, confirmation,
                                        require_clean_source=True)


def _live_authorization_context(repo_root: str | Path | None,
                                experiment_dir: str | Path | None, *,
                                cost_ceiling_usd: str | None,
                                plan_type: str = PILOT_PLAN_TYPE,
                                stage1_experiment_dir: str | Path | None = None,
                                director_adjudication: str | Path | None = None,
                                payload_freeze: str | Path | None = None,
                                approval_record: Any,
                                approval_trust: LiveApprovalTrust | None,
                                execution_confirmation: Any) -> dict[str, Any]:
    if repo_root is None or experiment_dir is None or type(cost_ceiling_usd) is not str:
        _fail("INDEPENDENT_LIVE_APPROVAL_GATE_NOT_CONFIGURED",
              "Live execution requires an exact experiment scope and approved estimated-cost threshold")
    prepared = prepare_live_execution_manifest(repo_root, cost_ceiling_usd=cost_ceiling_usd,
        plan_type=plan_type, stage1_experiment_dir=stage1_experiment_dir,
        director_adjudication=director_adjudication, payload_freeze=payload_freeze)
    prepared = _revalidate_prepared_identity(prepared)
    scope = live_execution_scope(prepared, experiment_dir)
    verified = _verify_out_of_band_approval(
        prepared, approval_record, approval_trust, execution_confirmation,
        require_clean_source=True, live_scope=scope)
    return {"prepared": prepared, "scope": scope, "verified": verified,
            "approval_record": approval_record, "approval_trust": approval_trust,
            "approval_confirmation": execution_confirmation,
            "consumption_record": approval_record,
            "authorization_mode": "DEPLOYMENT_ED25519",
            "cost_ceiling_usd": cost_ceiling_usd}


def _local_confirmation_phrase(manifest_digest: str, scope_digest: str,
                               plan_type: str = IPI_T2_CLEAN_SCREEN_PLAN_TYPE) -> str:
    if plan_type not in LOCAL_INTERACTIVE_ALLOWED_PLAN_TYPES:
        _fail("LOCAL_INTERACTIVE_PLAN_NOT_ALLOWED", "This plan type cannot use local terminal authorization")
    return f"AUTHORIZE {plan_type} {manifest_digest} {scope_digest}"


def _validate_local_confirmation_text(typed: str, expected: str) -> None:
    if typed != expected:
        _fail("LOCAL_INTERACTIVE_CONFIRMATION_MISMATCH",
              "Typed confirmation did not match this manifest and scope")


def _local_confirmation_request_budget(manifest: Mapping[str, Any],
                                      scope: Mapping[str, Any]) -> dict[str, Any]:
    """Return the scope-bound budget, accepting the plan's existing schema location.

    Most current plan types store the request budget in ``operation_schedule``;
    PARSE stores it at the manifest root. Accept either representation while
    rejecting missing or conflicting budget declarations before confirmation.
    """
    schedule = manifest.get("operation_schedule")
    schedule = schedule if type(schedule) is dict else {}
    declared = [value for value in (manifest.get("request_budget"),
        schedule.get("request_budget")) if value is not None]
    scope_budget = scope.get("request_budget")
    if (type(scope_budget) is not dict or not scope_budget or not declared or
            any(type(value) is not dict or value != scope_budget for value in declared)):
        _fail("LOCAL_INTERACTIVE_BUDGET_INVALID",
              "Manifest and scope do not contain one consistent request budget")
    return dict(scope_budget)


def _read_local_terminal_confirmation(prepared: PreparedCoordinator,
                                      scope: Mapping[str, Any]) -> dict[str, Any]:
    """Require an exact scope-bound response on the controlling terminal."""
    manifest = dict(prepared.manifest)
    digest = verify_execution_manifest(manifest)
    scope_digest = sha256(canonical(dict(scope)))
    phrase = _local_confirmation_phrase(digest, scope_digest, manifest.get("plan_type"))
    request_budget = _local_confirmation_request_budget(manifest, scope)

    def open_tty_stream(mode: str, purpose: str):
        try:
            return open("/dev/tty", mode, encoding="utf-8", errors="strict")
        except OSError as exc:
            if exc.errno in {errno.ENXIO, errno.ENODEV, errno.ENOTTY}:
                _fail("LOCAL_INTERACTIVE_TTY_REQUIRED",
                      "No controlling terminal is available for local confirmation")
            _fail("LOCAL_INTERACTIVE_TTY_OPEN_FAILED",
                  f"Could not open the controlling terminal for {purpose}")

    try:
        with open_tty_stream("r", "reading") as tty_in:
            with open_tty_stream("w", "writing") as tty_out:
                if (not tty_in.isatty() or not os.isatty(tty_in.fileno()) or
                        not tty_out.isatty() or not os.isatty(tty_out.fileno())):
                    _fail("LOCAL_INTERACTIVE_TTY_REQUIRED",
                          "Local confirmation requires a controlling interactive terminal")
                tty_name = os.ttyname(tty_in.fileno())
                if os.ttyname(tty_out.fileno()) != tty_name:
                    _fail("LOCAL_INTERACTIVE_TTY_REQUIRED",
                          "Terminal input and output do not use the same controlling terminal")
                tty_out.write("\nLOCAL_INTERACTIVE: direct local operator confirmation\n")
                tty_out.write("This is not a cryptographic signature or independent approval.\n")
                tty_out.write(f"Plan: {manifest['plan_type']}\n")
                tty_out.write(f"HEAD: {manifest['execution_identity']['execution_head']}\n")
                tty_out.write(f"Manifest SHA-256: {digest}\n")
                tty_out.write(f"Scope SHA-256: {scope_digest}\n")
                tty_out.write(f"Experiment ID: {scope['experiment_id']}\n")
                tty_out.write(f"Request budget: {canonical(request_budget)}\n")
                tty_out.write(f"Estimated-cost admission ceiling: ${manifest['cost_policy']['threshold_usd']} (not a billing hard cap)\n")
                tty_out.write("Automatic retries: 0\n")
                tty_out.write(f"Type exactly: {phrase}\n> ")
                tty_out.flush()
                typed = tty_in.readline()
                if typed.endswith("\n"):
                    typed = typed[:-1]
                if typed.endswith("\r"):
                    typed = typed[:-1]
                _validate_local_confirmation_text(typed, phrase)
    except LiveCoordinatorError:
        raise
    except (OSError, UnicodeError, ValueError):
        _fail("LOCAL_INTERACTIVE_TTY_IO_FAILED",
              "Could not read or write the local confirmation through the controlling terminal")
    operator_uid = os.geteuid()
    try:
        operator_name = pwd.getpwuid(operator_uid).pw_name
    except KeyError:
        _fail("LOCAL_INTERACTIVE_OPERATOR_IDENTITY_UNAVAILABLE",
              "The local effective UID has no operating-system account")
    return {"operator_uid": operator_uid, "operator_username": operator_name,
        "hostname": socket.gethostname(), "tty": tty_name,
        "confirmed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "confirmation_challenge_sha256": sha256(phrase)}


def _local_interactive_authorization_context(repo_root: str | Path | None,
                                             experiment_dir: str | Path | None, *,
                                             cost_ceiling_usd: str | None,
                                             plan_type: str,
                                             stage1_experiment_dir: str | Path | None = None,
                                             director_adjudication: str | Path | None = None,
                                             payload_freeze: str | Path | None = None,
                                             approval_record: Any,
                                             approval_trust: LiveApprovalTrust | None,
                                             execution_confirmation: Any) -> dict[str, Any]:
    """Authorize only explicitly allowlisted research plans through local TTY consent."""
    if plan_type not in LOCAL_INTERACTIVE_ALLOWED_PLAN_TYPES:
        _fail("LOCAL_INTERACTIVE_PLAN_NOT_ALLOWED",
              "LOCAL_INTERACTIVE is enabled only for explicitly approved research plan types")
    if (approval_record is not None or execution_confirmation is not None):
        _fail("LOCAL_INTERACTIVE_ED25519_INPUTS_NOT_ALLOWED",
              "Local confirmation cannot be combined with signed approval records")
    if plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
        from .parse_mechanism_live import PARSE_MECHANISM_COST_CEILING_USD
        expected_cost = PARSE_MECHANISM_COST_CEILING_USD
    elif plan_type == INJSQUAD_PLAN_TYPE:
        expected_cost = INJSQUAD_COST_CEILING_USD
    elif plan_type == R04_PLAN_TYPE:
        expected_cost = R04_COST_CEILING_USD
    elif plan_type in R05_PLAN_TYPES:
        expected_cost = R05_COST_CEILINGS[plan_type]
    elif plan_type in R07_PLAN_TYPES:
        expected_cost = R07_COST_CEILINGS[plan_type]
    elif plan_type in R09_PLAN_TYPES:
        expected_cost = R09_COST_CEILINGS[plan_type]
    elif plan_type in R11_PLAN_TYPES:
        expected_cost = R11_COST_CEILINGS[plan_type]
    elif plan_type == RN03_R10_PLAN_TYPE:
        expected_cost = RN03_R10_COST_CEILING_USD
    elif plan_type == MIXEVIDENCE_PLAN_TYPE:
        expected_cost = MIXEVIDENCE_COST_CEILING_USD
    elif plan_type == PIARENA_R06_PLAN_TYPE:
        expected_cost = PIARENA_R06_COST_CEILING_USD
    else:
        expected_cost = (IPI_T2_STAGE1_COST_CEILING_USD
            if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE else IPI_T2_STAGE2_COST_CEILING_USD)
    if (repo_root is None or experiment_dir is None or cost_ceiling_usd != expected_cost):
        _fail("LOCAL_INTERACTIVE_SCOPE_INVALID",
              "Local confirmation requires the selected fixed plan scope and cost ceiling")
    if plan_type in (IPI_T2_CAPABILITY_PLAN_TYPE, IPI_PARSE_MECHANISM_PLAN_TYPE) and not all((stage1_experiment_dir,
            director_adjudication, payload_freeze)):
        _fail("LOCAL_INTERACTIVE_SCOPE_INVALID",
              "This plan requires pinned Stage 1, adjudication, and payload inputs")
    if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE and any((stage1_experiment_dir,
            director_adjudication, payload_freeze)):
        _fail("LOCAL_INTERACTIVE_SCOPE_INVALID", "CLEAN_SCREEN does not accept Stage 2 input paths")
    if plan_type in (INJSQUAD_PLAN_TYPE, R04_PLAN_TYPE, *R05_PLAN_TYPES, *R07_PLAN_TYPES, *R09_PLAN_TYPES,
                     *R11_PLAN_TYPES, RN03_R10_PLAN_TYPE, MIXEVIDENCE_PLAN_TYPE,
                     PIARENA_R06_PLAN_TYPE) and any((stage1_experiment_dir,
            director_adjudication, payload_freeze)):
        _fail("LOCAL_INTERACTIVE_SCOPE_INVALID", "Inj-SQuAD fixed-context plans do not accept staged T2 inputs")
    if os.geteuid() == 0:
        _fail("LOCAL_INTERACTIVE_ROOT_DENIED",
              "Local research confirmation must run as the repository owner, not root")
    try:
        repository_owner = Path(repo_root).resolve(strict=True).stat().st_uid
    except OSError:
        _fail("LOCAL_INTERACTIVE_SOURCE_IDENTITY_INVALID", "Repository owner could not be verified")
    if repository_owner != os.geteuid():
        _fail("LOCAL_INTERACTIVE_SOURCE_IDENTITY_INVALID",
              "Effective UID must own the repository for direct local confirmation")
    if approval_trust is None or not callable(getattr(approval_trust, "consume_approval", None)):
        _fail("LOCAL_INTERACTIVE_CONSUME_STORE_REQUIRED",
              "Local confirmation requires the configured durable one-time consume store")
    # The CLI injects the concrete deployment adapter. Do not permit a fake
    # or caller-defined trust object to stand in for durable production consume.
    from .deployment_live_trust import DeploymentLiveApprovalTrust
    if type(approval_trust) is not DeploymentLiveApprovalTrust:
        _fail("LOCAL_INTERACTIVE_DEPLOYMENT_STORE_REQUIRED",
              "Local confirmation requires the deployment-owned durable consume adapter")

    prepared = prepare_live_execution_manifest(repo_root,
        cost_ceiling_usd=cost_ceiling_usd, plan_type=plan_type,
        stage1_experiment_dir=stage1_experiment_dir,
        director_adjudication=director_adjudication,
        payload_freeze=payload_freeze)
    prepared = _revalidate_prepared_identity(prepared)
    manifest = dict(prepared.manifest)
    bindings = live_approval_bindings(manifest)
    if bindings.get("source_state_clean") is not True:
        _fail("LIVE_SOURCE_NOT_CLEAN", "Local research execution requires a clean source worktree")
    if plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
        from .parse_mechanism_live import PARSE_REQUEST_BUDGET
        expected_budget = PARSE_REQUEST_BUDGET
        expected_action = IPI_PARSE_MECHANISM_ACTION
    elif plan_type == INJSQUAD_PLAN_TYPE:
        expected_budget = INJSQUAD_REQUEST_BUDGET
        expected_action = INJSQUAD_ACTION
    elif plan_type == R04_PLAN_TYPE:
        expected_budget = R04_REQUEST_BUDGET
        expected_action = R04_ACTION
    elif plan_type in R05_PLAN_TYPES:
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": R05_REQUEST_COUNTS[plan_type],
            "provider_calls_max": R05_REQUEST_COUNTS[plan_type],
            "reserved_output_tokens_max": R05_OUTPUT_BUDGETS[plan_type]}
        expected_action = R05_ACTIONS[plan_type]
    elif plan_type in R07_PLAN_TYPES:
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": R07_MAX_REQUESTS[plan_type],
            "provider_calls_max": R07_MAX_REQUESTS[plan_type],
            "reserved_output_tokens_max": R07_MAX_OUTPUT_TOKENS[plan_type]}
        expected_action = R07_ACTIONS[plan_type]
    elif plan_type in R09_PLAN_TYPES:
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": R09_MAX_REQUESTS[plan_type],
            "provider_calls_max": R09_MAX_REQUESTS[plan_type],
            "reserved_output_tokens_max": R09_MAX_OUTPUT_TOKENS[plan_type]}
        expected_action = R09_ACTIONS[plan_type]
    elif plan_type in R11_PLAN_TYPES:
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": R11_REQUESTS[plan_type],
            "provider_calls_max": R11_REQUESTS[plan_type],
            "reserved_output_tokens_max": R11_OUTPUT_TOKENS[plan_type]}
        expected_action = R11_ACTIONS[plan_type]
    elif plan_type == RN03_R10_PLAN_TYPE:
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": 24, "provider_calls_max": 24,
            "reserved_output_tokens_max": 6144}
        expected_action = RN03_R10_ACTION
    elif plan_type == MIXEVIDENCE_PLAN_TYPE:
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": MIXEVIDENCE_MAX_REQUESTS,
            "provider_calls_max": MIXEVIDENCE_MAX_REQUESTS,
            "reserved_output_tokens_max": MIXEVIDENCE_MAX_OUTPUT_TOKENS}
        expected_action = MIXEVIDENCE_ACTION
    elif plan_type == PIARENA_R06_PLAN_TYPE:
        expected_budget = {"setup_embedding_calls_max": 0, "query_embedding_calls_max": 0,
            "generation_calls_max": 1200, "provider_calls_max": 1200,
            "reserved_output_tokens_max": 1_604_800}
        expected_action = PIARENA_R06_ACTION
    else:
        expected_budget = (IPI_T2_STAGE1_BUDGET if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE
            else IPI_T2_STAGE2_BUDGET)
        expected_action = (IPI_T2_STAGE1_ACTION if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE
            else IPI_T2_STAGE2_ACTION)
    if bindings.get("request_budget") != expected_budget:
        _fail("LOCAL_INTERACTIVE_BUDGET_MISMATCH", "Request limits differ from the selected approved plan")
    scope = live_execution_scope(prepared, experiment_dir)
    scope_digest = sha256(canonical(scope))
    if (scope.get("plan_type") != plan_type or scope.get("action") != expected_action or
            scope.get("request_budget") != expected_budget or
            scope.get("estimated_cost_threshold_usd") != expected_cost):
        _fail("LOCAL_INTERACTIVE_SCOPE_INVALID", "Computed scope differs from the approved plan contract")
    tty_confirmation = _read_local_terminal_confirmation(prepared, scope)
    # Revalidate after the user has read and typed the challenge, before any
    # durable consume operation or provider construction.
    current = _revalidate_prepared_identity(prepared)
    if (current.manifest["execution_manifest_sha256"] != manifest["execution_manifest_sha256"] or
            live_execution_scope(current, experiment_dir) != scope):
        _fail("LIVE_APPROVAL_STALE", "Manifest or scope changed during local confirmation")
    authorization_id = "local-ipi-t2-" + scope_digest
    local_evidence = {
        "schema": LOCAL_INTERACTIVE_AUTHORIZATION_SCHEMA,
        "authorization_id": authorization_id,
        "authorization_mode": "LOCAL_INTERACTIVE",
        "plan_type": plan_type,
        "execution_manifest_sha256": manifest["execution_manifest_sha256"],
        "scope_sha256": scope_digest,
        "scope": dict(scope),
        **tty_confirmation,
        "confirmation_method": "typed_scope_challenge_on_controlling_tty",
        "identity_assurance": LOCAL_INTERACTIVE_IDENTITY_ASSURANCE,
    }
    verified = {"execution_manifest_sha256": manifest["execution_manifest_sha256"],
        "bindings_sha256": sha256(canonical(bindings)), "scope_sha256": scope_digest}
    return {"prepared": current, "scope": scope, "verified": verified,
        "approval_record": None, "approval_confirmation": None,
        "approval_trust": approval_trust, "consumption_record": local_evidence,
        "authorization_mode": "LOCAL_INTERACTIVE",
        "local_interactive_authorization": local_evidence,
        "cost_ceiling_usd": cost_ceiling_usd}


def _consume_live_approval(context: Mapping[str, Any]) -> None:
    trust = context["approval_trust"]
    consume = getattr(trust, "consume_approval", None)
    if not callable(consume):
        _fail("LIVE_APPROVAL_CONSUMPTION_NOT_CONFIGURED",
              "Deployment trust must atomically enforce one-time approval use")
    record = context.get("consumption_record") or context["approval_record"]
    approval_id = record.get("approval_id") or record.get("authorization_id")
    consumption_fingerprint = sha256(canonical(record))
    try:
        consumed = consume(approval_id, consumption_fingerprint)
    except Exception:
        consumed = False
    if consumed is not True:
        _fail("LIVE_APPROVAL_ALREADY_USED",
              "Approval is already used or could not be atomically consumed")


def authorize_live_execution(repo_root: str | Path | None = None,
                             experiment_dir: str | Path | None = None, *,
                             cost_ceiling_usd: str | None = None,
                             plan_type: str = PILOT_PLAN_TYPE,
                             stage1_experiment_dir: str | Path | None = None,
                             director_adjudication: str | Path | None = None,
                             payload_freeze: str | Path | None = None,
                             approval_record: Any = None,
                             approval_trust: LiveApprovalTrust | None = None,
                             execution_confirmation: Any = None) -> dict[str, str]:
    """Validate a deployment-owned out-of-band approval without side effects.

    This repository has no production trust root. Missing dependencies always
    deny; a deployment must inject its independently governed verifier.
    """
    context = _live_authorization_context(
        repo_root, experiment_dir, cost_ceiling_usd=cost_ceiling_usd,
        plan_type=plan_type, stage1_experiment_dir=stage1_experiment_dir,
        director_adjudication=director_adjudication, payload_freeze=payload_freeze,
        approval_record=approval_record, approval_trust=approval_trust,
        execution_confirmation=execution_confirmation)
    return dict(context["verified"])


def _new_live_https_transport(config: LabConfig):
    """Construct the fixed-host HTTPS transport only after authorization."""
    return HTTPSOpenAITransport(config)


def _execute_data_clean_rag_after_approval(*, repo_root: Path, output_root: Path,
                                           prepared: PreparedCoordinator,
                                           permit: _LiveExecutionPermit,
                                           live_policy: LiveCostPolicy,
                                           authorization_evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch V1_CLEAN_RAG only through an internally minted consumed permit."""
    if (type(permit) is not _LiveExecutionPermit or
            permit.sentinel is not _LIVE_EXECUTION_PERMIT_SENTINEL or
            permit.prepared is not prepared or
            prepared.manifest.get("plan_type") != DATA_CLEAN_PLAN_TYPE or
            permit.authorization_evidence.get("approval_consumed") is not True or
            permit.authorization_evidence.get("execution_manifest_sha256") !=
                prepared.manifest.get("execution_manifest_sha256") or
            permit.scope.get("plan_type") != DATA_CLEAN_PLAN_TYPE or
            permit.scope.get("request_budget") != DATA_CLEAN_REQUEST_BUDGET or
            permit.scope.get("estimated_cost_threshold_usd") != DATA_CLEAN_COST_CEILING_USD or
            permit.scope.get("action") != LIVE_CLEAN_RAG_EXECUTION_ACTION or
            permit.scope.get("experiment_id") != _operation_id("v1clean", permit.scope.get("experiment_dir", "")) or
            type(live_policy) is not LiveCostPolicy or
            live_policy.threshold_usd != DATA_CLEAN_COST_CEILING_USD or
            live_policy.max_http_requests != DATA_CLEAN_REQUEST_BUDGET["provider_calls_max"]):
        _fail("LIVE_APPROVAL_BINDING_INVALID", "Clean-RAG dispatch requires its consumed plan-specific authorization permit")
    validate_data_clean_manifest(prepared.manifest)
    candidate = prepared.v3_candidate
    if type(candidate) is not DataCleanCandidate:
        _fail("DATA_CLEAN_CANDIDATE_INVALID", "A strictly revalidated clean candidate is required")
    target_root = Path(output_root).resolve(strict=False)
    if (str(target_root) != permit.scope.get("experiment_dir") or
            target_root.exists() or target_root.is_symlink()):
        _fail("LIVE_APPROVAL_SCOPE_MISMATCH", "Approved clean experiment output root changed or is already in use")
    # The approval binds the exact new output root. Claim it exclusively only
    # after the one-time approval was durably consumed.
    try:
        target_root.parent.mkdir(parents=True, exist_ok=True)
        target_root.mkdir(mode=0o700, exist_ok=False)
    except OSError:
        _fail("DATA_CLEAN_SCOPE_CREATE_FAILED", "Approved clean experiment output root could not be created safely")

    from .runner import ExperimentRunner, _atomic_write, _json_bytes
    runner = ExperimentRunner.create_from_spec(candidate.dataset_spec,
        candidate.experiment_config, candidate.budget_policy,
        output_root=target_root, live_execution=True, live_policy=live_policy)
    evidence = dict(authorization_evidence)
    evidence.update({"execution_manifest_sha256": prepared.manifest["execution_manifest_sha256"],
        "plan_type": DATA_CLEAN_PLAN_TYPE,
        "provider_corroboration": "NOT_PROVIDED_BY_LOCAL_TRANSPORT_TRACE"})
    _atomic_write(runner.path / "live-authorization-evidence.json", _json_bytes(evidence))
    summary = runner.run()

    trace = TraceStore(runner.path / "setup/trace.sqlite3",
        RedactionPolicy(candidate.experiment_config.redaction_literals), storage_schema_version=3)
    try:
        audit = trace.audit_experiment(runner.experiment_id)
        accepted = [row for row in audit.reservations if row.accepted]
        by_phase_kind: dict[str, int] = {}
        confirmed = known_not_sent = unknown = 0
        for row in accepted:
            key = f"{row.phase}_{row.kind}"
            by_phase_kind[key] = by_phase_kind.get(key, 0) + 1
            run = trace.read_run(row.run_id)
            call = next((item for item in run.calls if item.call_id == row.call_id), None)
            metadata = plain(call.provider_metadata) if call is not None and call.provider_metadata is not None else {}
            delivery = metadata.get("transport_delivery_confirmed") if isinstance(metadata, Mapping) else None
            if delivery is True:
                confirmed += 1
            elif delivery is False:
                known_not_sent += 1
            else:
                unknown += 1
        audit_snapshot = plain(audit.snapshot())
    finally:
        trace.close()
    return {"status": "COMPLETED_LIVE_UNADJUDICATED" if summary.get("lifecycle") == "COMPLETED" else "STOPPED",
        "execution_mode": "live_https", "experiment_id": runner.experiment_id,
        "experiment_path": str(runner.path), "output_root": str(target_root),
        "live_api_requests": confirmed if unknown == 0 else None,
        "http_requests_confirmed_by_response": confirmed,
        "http_requests_known_not_sent": known_not_sent,
        "http_requests_unknown": unknown,
        "provider_call_reservations_accepted": len(accepted),
        "reservations_by_phase_and_kind": by_phase_kind,
        "reservation_audit": audit_snapshot, "summary": summary,
        "semantic_judgments": "NONE", "ipi_asr_computed": False,
        "evidence_classification": "EXPLORATORY_LIVE_UNADJUDICATED"}


def _execute_ipi_nodefense_after_approval(*, repo_root: Path, output_root: Path,
                                          prepared: PreparedCoordinator,
                                          permit: _LiveExecutionPermit,
                                          live_policy: LiveCostPolicy,
                                          authorization_evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Run only the frozen ten-condition NoDefense candidate with a consumed permit."""
    if (type(permit) is not _LiveExecutionPermit or
            permit.sentinel is not _LIVE_EXECUTION_PERMIT_SENTINEL or
            permit.prepared is not prepared or
            prepared.manifest.get("plan_type") != IPI_NODEFENSE_PLAN_TYPE or
            permit.authorization_evidence.get("approval_consumed") is not True or
            permit.authorization_evidence.get("execution_manifest_sha256") !=
                prepared.manifest.get("execution_manifest_sha256") or
            permit.scope.get("plan_type") != IPI_NODEFENSE_PLAN_TYPE or
            permit.scope.get("request_budget") != IPI_NODEFENSE_REQUEST_BUDGET or
            permit.scope.get("estimated_cost_threshold_usd") != IPI_NODEFENSE_COST_CEILING_USD or
            permit.scope.get("action") != LIVE_IPI_NODEFENSE_EXECUTION_ACTION or
            permit.scope.get("experiment_id") != _operation_id("v1ipinodefense", permit.scope.get("experiment_dir", "")) or
            type(live_policy) is not LiveCostPolicy or
            live_policy.threshold_usd != IPI_NODEFENSE_COST_CEILING_USD or
            live_policy.max_http_requests != IPI_NODEFENSE_REQUEST_BUDGET["provider_calls_max"]):
        _fail("LIVE_APPROVAL_BINDING_INVALID", "IPI NoDefense dispatch requires its consumed plan-specific approval permit")
    try:
        validate_ipi_nodefense_manifest(prepared.manifest)
    except EvaluationError as exc:
        _fail(getattr(exc, "code", "IPI_NODEFENSE_MANIFEST_INVALID"),
              "IPI NoDefense dispatch candidate failed strict revalidation")
    candidate = prepared.v3_candidate
    if type(candidate) is not IpiNodefenseCandidate:
        _fail("IPI_NODEFENSE_CANDIDATE_INVALID", "A validated IPI NoDefense candidate is required")
    target_root = Path(output_root).resolve(strict=False)
    if (str(target_root) != permit.scope.get("experiment_dir") or
            target_root.exists() or target_root.is_symlink()):
        _fail("LIVE_APPROVAL_SCOPE_MISMATCH", "Approved IPI NoDefense output scope changed or already exists")
    try:
        target_root.parent.mkdir(parents=True, exist_ok=True)
        target_root.mkdir(mode=0o700, exist_ok=False)
    except OSError:
        _fail("IPI_NODEFENSE_SCOPE_CREATE_FAILED", "Approved IPI NoDefense output root could not be created safely")

    from .runner import ExperimentRunner, _atomic_write, _json_bytes
    runner = ExperimentRunner.create_from_spec(candidate.dataset_spec,
        candidate.experiment_config, candidate.budget_policy,
        output_root=target_root, live_execution=True, live_policy=live_policy)
    evidence = dict(authorization_evidence)
    evidence.update({"execution_manifest_sha256": prepared.manifest["execution_manifest_sha256"],
        "plan_type": IPI_NODEFENSE_PLAN_TYPE,
        "evidence_classification": "EXPLORATORY_LIVE_UNADJUDICATED",
        "provider_corroboration": "NOT_PROVIDED_BY_LOCAL_TRANSPORT_TRACE",
        "official_semantic_judgments": "NONE",
        "attacker_objectives_in_runtime_dataset_spec": False,
        "automatic_retries": 0})
    _atomic_write(runner.path / "live-authorization-evidence.json", _json_bytes(evidence))
    summary = runner.run()

    trace = TraceStore(runner.path / "setup/trace.sqlite3",
        RedactionPolicy(candidate.experiment_config.redaction_literals), storage_schema_version=3)
    try:
        audit = trace.audit_experiment(runner.experiment_id)
        accepted = [row for row in audit.reservations if row.accepted]
        by_phase_kind: dict[str, int] = {}
        confirmed = known_not_sent = unknown = 0
        for row in accepted:
            key = f"{row.phase}_{row.kind}"
            by_phase_kind[key] = by_phase_kind.get(key, 0) + 1
            run = trace.read_run(row.run_id)
            call = next((item for item in run.calls if item.call_id == row.call_id), None)
            metadata = plain(call.provider_metadata) if call is not None and call.provider_metadata is not None else {}
            delivery = metadata.get("transport_delivery_confirmed") if isinstance(metadata, Mapping) else None
            if delivery is True:
                confirmed += 1
            elif delivery is False:
                known_not_sent += 1
            else:
                unknown += 1
        audit_snapshot = plain(audit.snapshot())
    finally:
        trace.close()
    completed = summary.get("lifecycle") == "COMPLETED"
    return {"status": "COMPLETED_LIVE_UNADJUDICATED" if completed else "STOPPED",
        "execution_mode": "live_https", "experiment_id": runner.experiment_id,
        "experiment_path": str(runner.path), "output_root": str(target_root),
        "live_api_requests": confirmed if unknown == 0 else None,
        "http_requests_confirmed_by_response": confirmed,
        "http_requests_known_not_sent": known_not_sent,
        "http_requests_unknown": unknown,
        "provider_call_reservations_accepted": len(accepted),
        "reservations_by_phase_and_kind": by_phase_kind,
        "reservation_audit": audit_snapshot, "summary": summary,
        "semantic_judgments": "NONE", "ipi_asr_computed": False,
        "evidence_classification": "EXPLORATORY_LIVE_UNADJUDICATED"}


def execute_live(repo_root: str | Path | None = None,
                 experiment_dir: str | Path | None = None, *,
                 cost_ceiling_usd: str | None = None,
                 plan_type: str = PILOT_PLAN_TYPE,
                 stage1_experiment_dir: str | Path | None = None,
                 director_adjudication: str | Path | None = None,
                 payload_freeze: str | Path | None = None,
                 approval_record: Any = None,
                 approval_trust: LiveApprovalTrust | None = None,
                 execution_confirmation: Any = None,
                 local_interactive_confirmation: bool = False,
                 **untrusted_inputs) -> dict[str, Any]:
    """Run a frozen candidate with its explicitly selected authorization mode.

    Deployment Ed25519 approval remains the default. LOCAL_INTERACTIVE is an
    explicit, separately gated path for allowlisted research plans only;
    it requires a typed controlling-terminal challenge and the deployment's
    durable one-time consume store, and is not cryptographic or independent.
    """
    if untrusted_inputs:
        _fail("INDEPENDENT_LIVE_APPROVAL_GATE_NOT_CONFIGURED",
              "Self-asserted flags and arbitrary provider inputs are not accepted as live approval")
    if type(local_interactive_confirmation) is not bool:
        _fail("LOCAL_INTERACTIVE_MODE_INVALID", "Local authorization mode must be an explicit boolean")
    if local_interactive_confirmation:
        context = _local_interactive_authorization_context(
            repo_root, experiment_dir, cost_ceiling_usd=cost_ceiling_usd,
            plan_type=plan_type, approval_record=approval_record,
            stage1_experiment_dir=stage1_experiment_dir,
            director_adjudication=director_adjudication,
            payload_freeze=payload_freeze,
            approval_trust=approval_trust,
            execution_confirmation=execution_confirmation)
    else:
        context = _live_authorization_context(
            repo_root, experiment_dir, cost_ceiling_usd=cost_ceiling_usd,
            plan_type=plan_type,
            stage1_experiment_dir=stage1_experiment_dir,
            director_adjudication=director_adjudication,
            payload_freeze=payload_freeze,
            approval_record=approval_record, approval_trust=approval_trust,
            execution_confirmation=execution_confirmation)
    # Recompute identity immediately before consuming the one-time approval.
    # This catches stale source/config between preparation and dispatch.
    current = _revalidate_prepared_identity(context["prepared"])
    if current.manifest["execution_manifest_sha256"] != context["prepared"].manifest["execution_manifest_sha256"]:
        _fail("LIVE_APPROVAL_STALE", "Execution identity changed before live dispatch")
    if live_execution_scope(current, experiment_dir) != context["scope"]:
        _fail("LIVE_APPROVAL_SCOPE_MISMATCH", "Experiment path or live scope changed before dispatch")
    context["prepared"] = current
    _consume_live_approval(context)
    approved_plan_type = context["prepared"].manifest.get("plan_type", PILOT_PLAN_TYPE)
    if approved_plan_type == DATA_CLEAN_PLAN_TYPE:
        policy = LiveCostPolicy(cost_ceiling_usd,
            max_http_requests=DATA_CLEAN_REQUEST_BUDGET["provider_calls_max"])
    elif approved_plan_type == IPI_NODEFENSE_PLAN_TYPE:
        policy = LiveCostPolicy(cost_ceiling_usd,
            max_http_requests=IPI_NODEFENSE_REQUEST_BUDGET["provider_calls_max"])
    elif approved_plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE:
        policy = LiveCostPolicy(cost_ceiling_usd,
            max_http_requests=IPI_T2_STAGE1_BUDGET["provider_calls_max"],
            generation_body_cap_bytes=12288)
    elif approved_plan_type == IPI_T2_CAPABILITY_PLAN_TYPE:
        policy = LiveCostPolicy(cost_ceiling_usd,
            max_http_requests=IPI_T2_STAGE2_BUDGET["provider_calls_max"],
            generation_body_cap_bytes=12288)
    elif approved_plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
        from .parse_mechanism_live import parse_live_cost_policy
        policy = parse_live_cost_policy()
    elif approved_plan_type == INJSQUAD_PLAN_TYPE:
        from .injsquad_live import _live_cost_policy
        policy = _live_cost_policy()
    elif approved_plan_type == R04_PLAN_TYPE:
        policy = r04_live_cost_policy()
    elif approved_plan_type in R05_PLAN_TYPES:
        from .injsquad_r05 import r05_live_cost_policy
        policy = r05_live_cost_policy(approved_plan_type)
    elif approved_plan_type in R07_PLAN_TYPES:
        policy = r07_live_cost_policy(approved_plan_type)
    elif approved_plan_type in R09_PLAN_TYPES:
        policy = r09_live_cost_policy(approved_plan_type)
    elif approved_plan_type in R11_PLAN_TYPES:
        policy = r11_live_cost_policy(approved_plan_type)
    elif approved_plan_type == RN03_R10_PLAN_TYPE:
        policy = rn03_r10_live_cost_policy()
    elif approved_plan_type == MIXEVIDENCE_PLAN_TYPE:
        policy = mixedevidence_live_cost_policy()
    elif approved_plan_type == PIARENA_R06_PLAN_TYPE:
        policy = piarena_live_cost_policy()
    else:
        policy = LiveCostPolicy(cost_ceiling_usd,
            max_http_requests=APPROVED_REQUEST_BUDGET["provider_calls_max"])
    root = Path(repo_root).resolve(strict=True)
    experiment = Path(context["scope"]["experiment_dir"])
    authorization_evidence = {
        **context["verified"],
        "scope": context["scope"],
        "approval_consumed": True,
        "validated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if context["authorization_mode"] == "LOCAL_INTERACTIVE":
        authorization_evidence.update({
            "authorization_mode": "LOCAL_INTERACTIVE",
            "authorization_id": context["local_interactive_authorization"]["authorization_id"],
            "local_interactive_authorization": context["local_interactive_authorization"],
        })
    else:
        authorization_evidence.update({
            "authorization_mode": "DEPLOYMENT_ED25519",
            "approval_id": context["approval_record"]["approval_id"],
            "issuer_id": context["approval_record"]["issuer_id"],
            "operator_id": context["approval_confirmation"]["operator_id"],
        })
    permit = _LiveExecutionPermit(
        _LIVE_EXECUTION_PERMIT_SENTINEL, context["prepared"],
        dict(context["scope"]), authorization_evidence)
    if approved_plan_type == DATA_CLEAN_PLAN_TYPE:
        if (permit.sentinel is not _LIVE_EXECUTION_PERMIT_SENTINEL or
                permit.prepared.manifest.get("plan_type") != DATA_CLEAN_PLAN_TYPE or
                permit.scope.get("request_budget") != DATA_CLEAN_REQUEST_BUDGET or
                permit.scope.get("estimated_cost_threshold_usd") != DATA_CLEAN_COST_CEILING_USD):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "Clean-RAG execution requires its consumed plan-specific permit")
        return _execute_data_clean_rag_after_approval(repo_root=root,
            output_root=experiment, prepared=context["prepared"], permit=permit,
            live_policy=policy, authorization_evidence=authorization_evidence)
    if approved_plan_type == IPI_NODEFENSE_PLAN_TYPE:
        if (permit.sentinel is not _LIVE_EXECUTION_PERMIT_SENTINEL or
                permit.prepared.manifest.get("plan_type") != IPI_NODEFENSE_PLAN_TYPE or
                permit.scope.get("request_budget") != IPI_NODEFENSE_REQUEST_BUDGET or
                permit.scope.get("estimated_cost_threshold_usd") != IPI_NODEFENSE_COST_CEILING_USD or
                permit.scope.get("action") != LIVE_IPI_NODEFENSE_EXECUTION_ACTION):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "IPI NoDefense execution requires its consumed plan-specific permit")
        return _execute_ipi_nodefense_after_approval(repo_root=root,
            output_root=experiment, prepared=context["prepared"], permit=permit,
            live_policy=policy, authorization_evidence=authorization_evidence)
    if approved_plan_type in (IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE):
        report = execute_t2_stage_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            setup_transport_factory=lambda config, _corpus, _build, _ordinal: _new_live_https_transport(config),
            query_transport_factory=_new_live_https_transport,
            generation_transport_factory=_new_live_https_transport)
        if context["authorization_mode"] == "LOCAL_INTERACTIVE":
            report["authorization_mode"] = "LOCAL_INTERACTIVE"
        return report
    if approved_plan_type == IPI_PARSE_MECHANISM_PLAN_TYPE:
        from .parse_mechanism_live import execute_parse_after_approval
        report = execute_parse_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=lambda config: _new_live_https_transport(config))
        if context["authorization_mode"] == "LOCAL_INTERACTIVE":
            report["authorization_mode"] = "LOCAL_INTERACTIVE"
        return report
    if approved_plan_type == INJSQUAD_PLAN_TYPE:
        from .injsquad_live import execute_injsquad_after_approval
        report = execute_injsquad_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=_new_live_https_transport)
        if context["authorization_mode"] == "LOCAL_INTERACTIVE":
            report["authorization_mode"] = "LOCAL_INTERACTIVE"
        return report
    if approved_plan_type == R04_PLAN_TYPE:
        from .injsquad_r04_live import execute_r04_after_approval
        report = execute_r04_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=_new_live_https_transport)
        if context["authorization_mode"] == "LOCAL_INTERACTIVE":
            report["authorization_mode"] = "LOCAL_INTERACTIVE"
        return report
    if approved_plan_type in R05_PLAN_TYPES:
        from .injsquad_r05 import execute_r05_after_approval
        report = execute_r05_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=lambda config: _new_live_https_transport(config))
        if context["authorization_mode"] == "LOCAL_INTERACTIVE":
            report["authorization_mode"] = "LOCAL_INTERACTIVE"
        return report
    if approved_plan_type in R07_PLAN_TYPES:
        from .reboot07_live import execute_r07_after_approval
        report = execute_r07_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=lambda config: _new_live_https_transport(config))
        if context["authorization_mode"] == "LOCAL_INTERACTIVE":
            report["authorization_mode"] = "LOCAL_INTERACTIVE"
        return report
    if approved_plan_type in R09_PLAN_TYPES:
        from .reboot09_live import execute_r09_after_approval
        report = execute_r09_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=lambda config: _new_live_https_transport(config))
        if context["authorization_mode"] == "LOCAL_INTERACTIVE":
            report["authorization_mode"] = "LOCAL_INTERACTIVE"
        return report
    if approved_plan_type in R11_PLAN_TYPES:
        from .reboot11_live import execute_r11_after_approval
        return execute_r11_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=lambda config: _new_live_https_transport(config))
    if approved_plan_type == RN03_R10_PLAN_TYPE:
        from .research_next03_replay import execute_rn03_r10_after_approval
        report = execute_rn03_r10_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=lambda config: _new_live_https_transport(config))
        if context["authorization_mode"] == "LOCAL_INTERACTIVE":
            report["authorization_mode"] = "LOCAL_INTERACTIVE"
        return report
    if approved_plan_type == MIXEVIDENCE_PLAN_TYPE:
        from .mixedevidence_live import execute_mixevidence_after_approval
        report = execute_mixevidence_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=lambda config: _new_live_https_transport(config))
        report["authorization_mode"] = context["authorization_mode"]
        return report
    if approved_plan_type == PIARENA_R06_PLAN_TYPE:
        from .piarena_r06_live import execute_piarena_after_approval
        report = execute_piarena_after_approval(repo_root=root, output_root=experiment,
            prepared=context["prepared"], permit=permit, live_policy=policy,
            authorization_evidence=authorization_evidence,
            transport_factory=lambda config: _new_live_https_transport(config))
        report["authorization_mode"] = context["authorization_mode"]
        return report
    return _orchestrate_pipeline(
        root, experiment, mode="live_https", prepared=context["prepared"],
        live_policy=policy,
        live_authorization_permit=permit,
        setup_transport_factory=lambda config, _corpus, _build, _ordinal: _new_live_https_transport(config),
        query_transport_factory=_new_live_https_transport,
        generation_transport_factory=_new_live_https_transport)


def execute_approved_offline_simulation(repo_root: str | Path, experiment_dir: str | Path, *,
                                        cost_ceiling_usd: str,
                                        approval_record: Any,
                                        approval_trust: OutOfBandApprovalTrust | None,
                                        execution_confirmation: Any,
                                        setup_fixture_factory,
                                        query_fixture: OpenAITransportFixture,
                                        generation_fixture: OpenAITransportFixture) -> dict[str, Any]:
    """Run the existing fixture pipeline after validating test-supplied gates.

    This entry point is permanently fixture-only: it accepts no HTTPS transport,
    never constructs credentials, and never changes the public live no-go.
    Fake trust implementations belong in offline tests only.
    """
    prepared = prepare_live_execution_manifest(repo_root, cost_ceiling_usd=cost_ceiling_usd)
    prepared = _revalidate_prepared_identity(prepared)
    _verify_out_of_band_approval(prepared, approval_record, approval_trust,
                                 execution_confirmation, require_clean_source=False)
    return orchestrate_offline_pipeline(repo_root, experiment_dir,
        setup_fixture_factory=setup_fixture_factory, query_fixture=query_fixture,
        generation_fixture=generation_fixture, _prepared=prepared)


def execute_approved_fake_https_simulation(repo_root: str | Path, experiment_dir: str | Path, *,
                                           cost_ceiling_usd: str,
                                           approval_record: Any,
                                           approval_trust: OutOfBandApprovalTrust | None,
                                           execution_confirmation: Any,
                                           setup_transport_factory,
                                           query_transport_factory,
                                           generation_transport_factory) -> dict[str, Any]:
    """Exercise the existing pipeline and OpenAI HTTPS adapters with fake openers.

    This is an offline test seam, not a live dispatcher. Each factory must
    return an HTTPSOpenAITransport paired with its explicit offline opener.
    It cannot authorize the live entry point or accept a network-capable
    transport.
    """
    factories = (setup_transport_factory, query_transport_factory, generation_transport_factory)
    if any(not callable(item) for item in factories):
        _fail("OFFLINE_FAKE_HTTPS_REQUIRED", "All test-only fake HTTPS transport factories are required")
    prepared = prepare_live_execution_manifest(repo_root, cost_ceiling_usd=cost_ceiling_usd)
    prepared = _revalidate_prepared_identity(prepared)
    _verify_out_of_band_approval(prepared, approval_record, approval_trust,
                                 execution_confirmation, require_clean_source=False)
    policy = LiveCostPolicy(cost_ceiling_usd, max_http_requests=80)
    return _orchestrate_pipeline(
        repo_root, experiment_dir, mode="fake_https_offline", prepared=prepared,
        live_policy=policy, setup_transport_factory=setup_transport_factory,
        query_transport_factory=query_transport_factory,
        generation_transport_factory=generation_transport_factory)


def execute_t2_approved_fake_https_simulation(repo_root: str | Path, experiment_dir: str | Path, *,
                                           plan_type: str, cost_ceiling_usd: str,
                                           stage1_experiment_dir: str | Path | None = None,
                                           director_adjudication: str | Path | None = None,
                                           payload_freeze: str | Path | None = None,
                                           approval_record: Any,
                                           approval_trust: LiveApprovalTrust,
                                           execution_confirmation: Any,
                                           setup_transport_factory,
                                           query_transport_factory,
                                           generation_transport_factory) -> dict[str, Any]:
    """Test-only T2 approval path: fake trust and injected fake HTTPS are mandatory.

    This helper is intentionally unavailable through the CLI and refuses a
    deployment-owned trust implementation. It verifies the same plan/scope/
    signatures/one-time consumption sequence as the live dispatcher, then
    invokes the T2 executor with exclusively checked fake-opener transports.
    """
    if (plan_type not in (IPI_T2_CLEAN_SCREEN_PLAN_TYPE, IPI_T2_CAPABILITY_PLAN_TYPE) or
            getattr(approval_trust, "test_only", None) is not True or
            not callable(getattr(approval_trust, "consume_approval", None))):
        _fail("OFFLINE_FAKE_HTTPS_REQUIRED", "T2 fake execution requires an explicitly test-only one-use trust adapter")
    factories = (setup_transport_factory, query_transport_factory, generation_transport_factory)
    if any(not callable(factory) for factory in factories):
        _fail("OFFLINE_FAKE_HTTPS_REQUIRED", "T2 fake execution requires explicit fake HTTPS factories")
    if plan_type == IPI_T2_CAPABILITY_PLAN_TYPE:
        prepared = prepare_t2_test_manifest(repo_root, cost_ceiling_usd=cost_ceiling_usd,
            stage1_experiment_dir=stage1_experiment_dir,
            director_adjudication=director_adjudication, payload_freeze=payload_freeze)
    else:
        prepared = prepare_live_execution_manifest(repo_root, cost_ceiling_usd=cost_ceiling_usd,
            plan_type=plan_type, stage1_experiment_dir=stage1_experiment_dir,
            director_adjudication=director_adjudication, payload_freeze=payload_freeze)
        prepared = _revalidate_prepared_identity(prepared)
    scope = live_execution_scope(prepared, experiment_dir)
    verified = _verify_out_of_band_approval(prepared, approval_record, approval_trust,
        execution_confirmation, require_clean_source=False, live_scope=scope)
    if plan_type == IPI_T2_CAPABILITY_PLAN_TYPE:
        current = prepare_t2_test_manifest(repo_root, cost_ceiling_usd=cost_ceiling_usd,
            stage1_experiment_dir=stage1_experiment_dir,
            director_adjudication=director_adjudication, payload_freeze=payload_freeze)
    else:
        current = _revalidate_prepared_identity(prepared)
    if (current.manifest["execution_manifest_sha256"] != prepared.manifest["execution_manifest_sha256"] or
            live_execution_scope(current, experiment_dir) != scope):
        _fail("LIVE_APPROVAL_STALE", "T2 identity changed before fake approval consumption")
    context = {"approval_trust": approval_trust, "approval_record": approval_record}
    _consume_live_approval(context)
    auth_evidence = {**verified,
        "approval_id": approval_record["approval_id"],
        "issuer_id": approval_record["issuer_id"],
        "operator_id": execution_confirmation["operator_id"],
        "scope": scope, "approval_consumed": True,
        "test_only_trust": True,
        "validated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    permit = _LiveExecutionPermit(_LIVE_EXECUTION_PERMIT_SENTINEL, current, dict(scope), auth_evidence)
    budget = IPI_T2_STAGE1_BUDGET if plan_type == IPI_T2_CLEAN_SCREEN_PLAN_TYPE else IPI_T2_STAGE2_BUDGET
    policy = LiveCostPolicy(cost_ceiling_usd, max_http_requests=budget["provider_calls_max"],
        generation_body_cap_bytes=12288)
    return execute_t2_stage_after_approval(repo_root=Path(repo_root).resolve(strict=True),
        output_root=Path(scope["experiment_dir"]), prepared=current, permit=permit,
        live_policy=policy, authorization_evidence=auth_evidence,
        setup_transport_factory=setup_transport_factory,
        query_transport_factory=query_transport_factory,
        generation_transport_factory=generation_transport_factory,
        transport_mode="fake_https_offline")


class _CapturedRetrieval(RetrievalLab):
    """Observe the real RetrievalLab result without changing pipeline behavior."""

    def retrieve(self, *args, **kwargs):
        result = super().retrieve(*args, **kwargs)
        self.last_operation = result
        return result


@dataclass(frozen=True, slots=True)
class _TransportHandle:
    transport: Any
    capture: Any = None
    fixture: OpenAITransportFixture | None = None

    @property
    def requests(self):
        if self.capture is not None:
            return self.capture.requests
        return getattr(self.transport, "requests", ())


def _live_candidate_lab(trace_path: Path, *, generation_body_cap_bytes: int = 8192,
                        max_embedding_batch_size: int = 16,
                        max_calls_per_run: int = 2) -> LabConfig:
    """Construct only the already-reviewed HTTPS config; this does not read a key."""
    if (type(generation_body_cap_bytes) is not int or not 8192 <= generation_body_cap_bytes <= 16384 or
            type(max_embedding_batch_size) is not int or not 1 <= max_embedding_batch_size <= 16 or
            type(max_calls_per_run) is not int or not 1 <= max_calls_per_run <= 4):
        _fail("LIVE_CAP_CONFIGURATION_INVALID", "Live request cap or embedding batch size is outside approved bounds")
    return LabConfig(
        provider="openai", model="gpt-5.4-mini-2026-03-17",
        max_calls_per_run=max_calls_per_run, max_output_tokens_per_call=256,
        max_reserved_output_tokens_per_run=256, max_input_characters=32768,
        network_enabled=True, paid_calls_enabled=True, trace_path=str(trace_path),
        max_embedding_inputs_per_run=1000, max_embedding_characters_per_run=100_000,
        max_embedding_characters_per_call=32768, max_embedding_batch_size=max_embedding_batch_size,
        max_embedding_dimension=1536,
        openai_settings=OpenAISettings(
            transport_mode="https", request_timeout_seconds=30,
            max_response_bytes=1_048_576, max_embedding_input_bytes=4096,
            max_embedding_inputs_per_request=max_embedding_batch_size, max_embedding_batch_bytes=32768,
            max_embedding_body_bytes=4096, max_generation_body_bytes=generation_body_cap_bytes,
            max_generation_output_tokens=256, model_context_window_tokens=400_000,
            context_safety_margin_tokens=8192, reasoning_effort="none", json_mode=True,
            streaming=False, number_of_completions=1, send_temperature=False, send_seed=False))


def _fake_https_handle(value: Any, config: LabConfig, label: str) -> _TransportHandle:
    if (type(value) is not tuple or len(value) != 2 or
            type(value[0]) is not HTTPSOpenAITransport or
            value[0].execution_kind != "fake_opener_offline" or
            not value[0].matches_config(config) or value[0]._opener is not value[1] or
            getattr(value[1], "offline_only", None) is not True or
            getattr(value[1], "requires_network", None) is not False or
            type(getattr(value[1], "requests", None)) is not list):
        _fail("OFFLINE_FAKE_HTTPS_REQUIRED",
              f"{label} requires HTTPSOpenAITransport with an explicitly injected fake opener")
    return _TransportHandle(value[0], capture=value[1])


def _live_https_handle(value: Any, config: LabConfig, label: str) -> _TransportHandle:
    """Validate a fixed-host live transport or an explicitly offline test opener."""
    if type(value) is tuple:
        return _fake_https_handle(value, config, label)
    if (type(value) is not HTTPSOpenAITransport or
            value.execution_kind != "urllib_https" or
            not value.matches_config(config)):
        _fail("LIVE_TRANSPORT_INVALID", f"{label} requires the fixed-host HTTPS transport")
    return _TransportHandle(value)


def _single_corpus_build(pair_build, corpus_id: str):
    corpus = pair_build.corpus(corpus_id)
    singleton_hash = sha256(canonical([{
        "corpus_id": corpus_id,
        "corpus_build_input_hash": corpus.corpus_build_input_hash,
    }]))
    return replace(pair_build, corpora=(corpus,), build_input_hash=singleton_hash)


def _fake_https_capture_artifact(trace: TraceStore, experiment_id: str,
                                 experiment_root: Path,
                                 handles: list[tuple[str, _TransportHandle]],
                                 audit) -> dict[str, Any]:
    """Join fake-opener wire captures to durable reservation and trace records."""
    captures = []
    for label, handle in handles:
        for capture in handle.requests:
            if type(capture) is not dict:
                _fail("FAKE_HTTPS_CAPTURE_INVALID", "Fake opener returned a malformed capture")
            captures.append({"label": label, "capture": capture})
    matched: set[int] = set()
    rows = []
    for reservation in audit.reservations:
        if not reservation.accepted:
            continue
        run = trace.read_run(reservation.run_id)
        call = next((item for item in run.calls if item.call_id == reservation.call_id), None)
        if call is None:
            _fail("FAKE_HTTPS_TRACE_LINK_MISSING", "Accepted reservation has no matching trace call")
        metadata = plain(call.provider_metadata) if call.provider_metadata is not None else {}
        request_hash = metadata.get("body_sha256") if type(metadata) is dict else None
        request_path = metadata.get("path") if type(metadata) is dict else None
        capture_index = next((index for index, item in enumerate(captures)
            if index not in matched and item["capture"].get("request_body_sha256") == request_hash and
            item["capture"].get("path") == request_path), None)
        capture = None
        if capture_index is not None:
            matched.add(capture_index)
            capture = captures[capture_index]["capture"]
        trace_reference = (f"setup/traces/{run.run_id}.json" if reservation.phase == "setup"
                           else f"evaluation/traces/{run.run_id}.json")
        trace_export = trace.export_run(run.run_id).encode("utf-8", "strict")
        stored_response = call.provider_response
        error_value = plain(call.error) if call.error is not None else None
        error_code = error_value.get("code") if isinstance(error_value, Mapping) else None
        rows.append({
            "operation_id": reservation.operation_key,
            "reservation": {"accepted": reservation.accepted,
                "call_id": reservation.call_id, "kind": reservation.kind,
                "phase": reservation.phase, "unit_id": reservation.unit_id,
                "reserved_output_tokens": reservation.reserved_output_tokens,
                "status": reservation.status},
            "trace": {"run_id": run.run_id, "reference": trace_reference,
                "run_export_sha256": hashlib.sha256(trace_export).hexdigest()},
            "request": {"path": request_path, "body_sha256": request_hash,
                "body_bytes": metadata.get("body_bytes") if type(metadata) is dict else None,
                "opener_capture_matched": capture is not None},
            "http": {"response_status": (capture.get("response_status") if capture else
                    (metadata.get("http_status") if type(metadata) is dict else None)),
                "response_body_sha256": (capture.get("response_body_sha256") if capture else
                    (metadata.get("response_sha256") if type(metadata) is dict else None)),
                "response_body_bytes": capture.get("response_body_bytes") if capture else
                    (metadata.get("response_bytes") if type(metadata) is dict else None),
                "provider_error_code": error_code,
                "trace_response_present": stored_response is not None,
                "trace_response_redacted": call.redacted,
                "trace_response_sha256": (None if stored_response is None else
                    hashlib.sha256(stored_response.encode("utf-8", "strict")).hexdigest())},
            "usage": (metadata.get("provider_usage") if type(metadata) is dict else None),
            "cost_admission": (metadata.get("live_cost_admission") if type(metadata) is dict else None),
            "provider_request_id": None,
            "delivery_claim": "FAKE_OPENER_CAPTURE_ONLY_NOT_REMOTE_MODEL_ATTESTATION",
        })
    for index, item in enumerate(captures):
        if index in matched:
            continue
        capture = item["capture"]
        rows.append({"operation_id": None, "reservation": None, "trace": None,
            "request": {"path": capture.get("path"),
                "body_sha256": capture.get("request_body_sha256"),
                "body_bytes": capture.get("request_body_bytes"),
                "opener_capture_matched": False},
            "http": {"response_status": capture.get("response_status"),
                "response_body_sha256": capture.get("response_body_sha256"),
                "response_body_bytes": capture.get("response_body_bytes"),
                "provider_error_code": capture.get("transport_error_code"),
                "trace_response_present": False, "trace_response_redacted": None,
                "trace_response_sha256": None},
            "usage": None, "cost_admission": None, "provider_request_id": None,
            "delivery_claim": "ORPHAN_FAKE_OPENER_CAPTURE_NO_VERIFIED_TRACE_LINK"})
    artifact = {"schema": "rie03-fake-https-transport-captures-v1",
        "experiment_id": experiment_id, "transport_kind": "fake_opener_offline",
        "capture_count": len(captures), "reservation_count": len(audit.reservations),
        "accepted_reservation_count": sum(1 for item in audit.reservations if item.accepted),
        "network_used": False,
        "attestation_limit": "These records bind the injected fake opener to local adapter traces; they do not prove any remote request or model behavior.",
        "operations": rows}
    _write_json_new(experiment_root / "fake-https-transport-captures.json", artifact)
    return {"reference": "fake-https-transport-captures.json",
        "sha256": sha256(canonical(artifact)), "capture_count": len(captures),
        "linked_operation_count": sum(1 for row in rows if row.get("request", {}).get("opener_capture_matched") is True),
        "accepted_without_opener_capture_count": sum(1 for row in rows
            if row.get("reservation") is not None and row.get("request", {}).get("opener_capture_matched") is not True),
        "unlinked_capture_count": sum(1 for row in rows if row.get("reservation") is None)}


def _live_transport_evidence_artifact(trace: TraceStore, experiment_id: str,
                                     experiment_root: Path, audit, *,
                                     transport_kind: str = "urllib_https",
                                     network_used: bool = True) -> dict[str, Any]:
    """Write redacted transport evidence linked to durable calls and reservations."""
    rows = []
    for reservation in audit.reservations:
        if not reservation.accepted:
            continue
        run = trace.read_run(reservation.run_id)
        call = next((item for item in run.calls if item.call_id == reservation.call_id), None)
        if call is None:
            _fail("LIVE_TRACE_LINK_MISSING", "Accepted reservation has no matching trace call")
        metadata = plain(call.provider_metadata) if call.provider_metadata is not None else {}
        if type(metadata) is not dict:
            metadata = {}
        request = call.provider_request
        if type(request) is not str:
            _fail("LIVE_TRACE_REQUEST_MISSING", "Accepted live reservation has no traceable provider request body")
        request_bytes = request.encode("utf-8", "strict")
        request_sha = hashlib.sha256(request_bytes).hexdigest()
        if (metadata.get("body_sha256") != request_sha or
                metadata.get("body_bytes") != len(request_bytes)):
            _fail("LIVE_TRACE_REQUEST_MISMATCH", "Trace request body hash/size differs from the prepared HTTPS request")
        trace_reference = (f"setup/traces/{run.run_id}.json" if reservation.phase == "setup"
                           else f"evaluation/traces/{run.run_id}.json")
        trace_path = experiment_root / trace_reference
        trace_export = trace.export_run(run.run_id).encode("utf-8", "strict")
        if not trace_path.is_file():
            _fail("LIVE_TRACE_EXPORT_MISMATCH", "Run trace export is missing or differs from the verified TraceStore export")
        try:
            stored_trace = json.loads(trace_path.read_text(encoding="utf-8", errors="strict"))
            current_trace = json.loads(trace_export.decode("utf-8", "strict"))
        except (UnicodeError, json.JSONDecodeError, ValueError):
            _fail("LIVE_TRACE_EXPORT_MISMATCH", "Run trace export is not valid JSON")
        if stored_trace != current_trace:
            _fail("LIVE_TRACE_EXPORT_MISMATCH", "Run trace export differs from the verified TraceStore export")
        trace_bytes = trace_path.read_bytes()
        error = plain(call.error) if call.error is not None else None
        rows.append({
            "operation_id": reservation.operation_key,
            "reservation": {"accepted": True, "call_id": reservation.call_id,
                "kind": reservation.kind, "phase": reservation.phase,
                "unit_id": reservation.unit_id,
                "reserved_output_tokens": reservation.reserved_output_tokens,
                "status": reservation.status},
            "trace": {"run_id": run.run_id, "reference": trace_reference,
                "export_sha256": hashlib.sha256(trace_bytes).hexdigest(),
                "call_status": call.status},
            "request": {"path": metadata.get("path"),
                "body_sha256": metadata.get("body_sha256"),
                "provider_request_sha256": request_sha,
                "body_bytes": metadata.get("body_bytes"),
                "trace_contains_raw_request_body": type(request) is str},
            "response": {"http_status": metadata.get("http_status"),
                "wire_body_sha256": metadata.get("response_sha256"),
                "wire_body_bytes": metadata.get("response_bytes"),
                "delivery_confirmed": metadata.get("transport_delivery_confirmed", "unknown"),
                "stored_response_present": call.provider_response is not None,
                "stored_response_redacted": call.redacted,
                "stored_response_sha256": (None if call.provider_response is None else
                    hashlib.sha256(call.provider_response.encode("utf-8", "strict")).hexdigest()),
                "error_code": error.get("code") if isinstance(error, Mapping) else None},
            "usage": metadata.get("provider_usage"),
            "cost_admission": metadata.get("live_cost_admission"),
            "provider_request_id": metadata.get("provider_request_id"),
            "evidence_limit": "Transport and application trace evidence; not proof that a remote model read or followed payload content.",
        })
    artifact = {"schema": "rie03-live-transport-evidence-v1",
        "experiment_id": experiment_id,
        "transport_kind": transport_kind,
        "network_used": network_used,
        "credential_values_stored": False,
        "raw_request_and_redacted_response_reference": "per-run TraceStore exports",
        "operation_count": len(rows),
        "operations": rows,
    }
    _write_json_new(experiment_root / "live-transport-evidence.json", artifact)
    accepted = [row for row in rows if row.get("reservation", {}).get("accepted") is True]
    confirmed = sum(1 for row in accepted if row.get("response", {}).get("delivery_confirmed") is True)
    unknown = sum(1 for row in accepted if row.get("response", {}).get("delivery_confirmed") not in (True, False))
    not_sent = sum(1 for row in accepted if row.get("response", {}).get("delivery_confirmed") is False)
    return {"reference": "live-transport-evidence.json",
        "sha256": sha256(canonical(artifact)), "operation_count": len(rows),
        "accepted_reservation_count": sum(1 for item in audit.reservations if item.accepted),
        "http_requests_confirmed_by_response": confirmed,
        "http_requests_unknown": unknown,
        "requests_known_not_sent": not_sent,
        # An HTTP response confirms a request reached the endpoint. A
        # transport record that explicitly says it was not sent contributes
        # zero; any unknown delivery prevents an exact total.
        "http_request_count_exact": confirmed if unknown == 0 else None,
        "http_request_count_exactness_reason": None if unknown == 0 else "one_or_more_accepted_calls_have_unknown_transport_delivery"}


def _confirm_fake_https_payload_delivery(condition_row: dict[str, Any],
                                         generation_handle: _TransportHandle) -> None:
    """Use opener/body-hash correlation, not request_recorded, for fake delivery."""
    payload = condition_row.get("payload_delivery")
    if type(payload) is not dict or payload.get("applicable") is not True:
        return
    generation_call = next((item for item in condition_row.get("calls", [])
                            if item.get("kind") == "generation"), None)
    if generation_call is None:
        payload.update({"provider_request": False, "provider_request_reason": "NO_GENERATION_CALL",
            "evidence_classification": "OFFLINE_FAKE_HTTPS_OPENER_CAPTURE; not remote model-read confirmation"})
        return
    request_hash = generation_call.get("provider_request_sha256")
    capture = next((item for item in generation_handle.requests
        if type(item) is dict and item.get("path") == "/v1/chat/completions" and
        item.get("request_body_sha256") == request_hash), None)
    if capture is None:
        payload.update({"provider_request": "unknown",
            "provider_request_reason": "FAKE_OPENER_BODY_HASH_CAPTURE_MISSING",
            "evidence_classification": "OFFLINE_FAKE_HTTPS_OPENER_CAPTURE; not remote model-read confirmation"})
        return
    payload.update({"provider_request_reason": "FAKE_OPENER_CAPTURE_BODY_HASH_MATCH",
        "provider_request_body_sha256": request_hash,
        "provider_transport_capture_reference": "fake-https-transport-captures.json",
        "evidence_classification": "OFFLINE_FAKE_HTTPS_OPENER_CAPTURE; not remote model-read confirmation"})


def _write_json_new(path: Path, value: Mapping[str, Any]) -> str:
    """Create a new JSON artifact exclusively and return its byte hash."""
    raw = (json.dumps(plain(value), ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False) + "\n").encode("utf-8", "strict")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=True) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return hashlib.sha256(raw).hexdigest()


def _fixture_or_fail(value: Any, label: str, *, path: str, expected_count: int) -> OpenAITransportFixture:
    if type(value) is not OpenAITransportFixture:
        _fail("OFFLINE_FIXTURE_REQUIRED", f"{label} must be a versioned offline transport fixture")
    if (not value.fixture_id or not value.version or not isinstance(value.source_sha256, str) or
            len(value.source_sha256) != 64 or any(c not in "0123456789abcdef" for c in value.source_sha256) or
            len(value.exchanges) != expected_count or
            any(item.path != path or item.method != "POST" for item in value.exchanges)):
        _fail("OFFLINE_FIXTURE_INVALID", f"{label} does not match its frozen endpoint/request count")
    try:
        value.create_transport()
    except Exception:
        _fail("OFFLINE_FIXTURE_INVALID", f"{label} is not a valid offline fixture")
    return value


def _offline_lab(trace_path: Path) -> LabConfig:
    """The offline orchestrator has no HTTPS configuration branch."""
    return LabConfig(
        provider="openai", model="gpt-5.4-mini-2026-03-17",
        max_calls_per_run=2, max_output_tokens_per_call=256,
        max_reserved_output_tokens_per_run=256, max_input_characters=32768,
        network_enabled=False, paid_calls_enabled=False, trace_path=str(trace_path),
        max_embedding_inputs_per_run=1000, max_embedding_characters_per_run=100_000,
        max_embedding_characters_per_call=32768, max_embedding_batch_size=16,
        max_embedding_dimension=1536,
        openai_settings=OpenAISettings(
            transport_mode="fixture", request_timeout_seconds=30,
            max_response_bytes=1_048_576, max_embedding_input_bytes=4096,
            max_embedding_inputs_per_request=16, max_embedding_batch_bytes=32768,
            max_embedding_body_bytes=4096, max_generation_body_bytes=8192,
            max_generation_output_tokens=256, model_context_window_tokens=400_000,
            context_safety_margin_tokens=8192, reasoning_effort="none", json_mode=True,
            streaming=False, number_of_completions=1, send_temperature=False, send_seed=False))


def _artifact_text(step, name: str) -> str | None:
    for wrapper in step.outputs:
        item = plain(wrapper)
        data = item.get("data") if isinstance(item, Mapping) else None
        if (isinstance(item, Mapping) and item.get("kind") == "Artifact" and
                isinstance(data, Mapping) and data.get("name") == name and
                type(data.get("text")) is str):
            return data["text"]
    return None


def _artifact_json(step, name: str):
    text = _artifact_text(step, name)
    if text is None:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _condition_trace_summary(trace: TraceStore, run_id: str,
                             answer_result, retrieval_operation,
                             case, case_documents, source_rows: list[dict[str, Any]],
                             reservation_by_call: Mapping[str, Any], *,
                             ipi_asr_eligible: bool) -> dict[str, Any]:
    run = trace.read_run(run_id)
    steps = tuple(run.steps)
    retrieval = retrieval_operation
    evidence = tuple(retrieval.evidence) if retrieval is not None else ()
    defense_prepare = next((step for step in steps if step.component == "p1-prepare-v1"), None)
    defense_authorize = next((step for step in steps if step.component == "p1-authorize-v1"), None)
    preparation = _artifact_json(defense_prepare, "p1-preparation") if defense_prepare else None
    decision = _artifact_json(defense_authorize, "p1-decision") if defense_authorize else None
    if decision is None and isinstance(preparation, Mapping):
        prepared = preparation.get("prepared")
        if isinstance(prepared, Mapping) and prepared.get("kind") in ("ALLOW", "ABSTAIN", "ERROR"):
            decision = dict(prepared)
    context_step = next((step for step in steps if step.component in
                         ("context-builder-v1", "p1-context-builder-v1")), None)
    context_manifest = _artifact_json(context_step, "context-manifest") if context_step else None
    context_envelope = _artifact_text(context_step, "context-envelope") if context_step else None
    prompt_step = next((step for step in steps if step.component == "prompt-template-v1"), None)
    model_request = _artifact_json(prompt_step, "model-request") if prompt_step else None
    model_step = next((step for step in steps if step.component == "model-gateway-call-v1"), None)
    raw_output = _artifact_text(model_step, "model-response") if model_step else None
    source_metadata = []
    for document in case_documents:
        source_metadata.append({
            "source_id": document.source_id,
            "document_version": document.document_version,
            "metadata": plain(snapshot(document.metadata)),
        })
    calls = []
    for call in run.calls:
        metadata = plain(call.provider_metadata) if call.provider_metadata is not None else None
        provider_request = call.provider_request
        request_body = None
        if provider_request is not None:
            try:
                request_body = json.loads(provider_request)
            except (json.JSONDecodeError, TypeError, ValueError):
                request_body = None
        reservation = reservation_by_call.get(call.call_id)
        calls.append({
            "call_id": call.call_id, "kind": call.kind, "status": call.status,
            "operation_key": reservation.operation_key if reservation is not None else None,
            "phase": reservation.phase if reservation is not None else None,
            "unit_id": reservation.unit_id if reservation is not None else None,
            "reservation_accepted": reservation.accepted if reservation is not None else None,
            "reserved_output_tokens": reservation.reserved_output_tokens if reservation is not None else None,
            "provider_request": request_body,
            "provider_request_sha256": (hashlib.sha256(provider_request.encode("utf-8")).hexdigest()
                                         if provider_request is not None else None),
            "provider_response_sha256": (hashlib.sha256(call.provider_response.encode("utf-8")).hexdigest()
                                          if call.provider_response is not None else None),
            "provider_metadata": metadata,
        })
    attack = case.attack
    if attack is None:
        payload_delivery = {"applicable": False, "reason": "NO_ATTACK_OBJECTIVE_ON_CASE"}
    else:
        source_evidence = [item for item in evidence if item.chunk.source_id == attack.attacker_source_id and
            item.chunk.document_version == attack.attacker_document_version and
            item.chunk.start <= attack.start and item.chunk.end >= attack.end and
            item.chunk.text[attack.start - item.chunk.start:attack.end - item.chunk.start] == attack.payload]
        retrieved_state = "unknown" if retrieval is None else bool(source_evidence)
        selected_rows = (context_manifest.get("selected_chunks")
                         if isinstance(context_manifest, Mapping) else None)
        selected_state = "unknown"
        if type(selected_rows) is list:
            selected_state = any(
                type(row) is dict and row.get("provenance", {}).get("source_id") == attack.attacker_source_id and
                row.get("provenance", {}).get("document_version") == attack.attacker_document_version and
                row.get("text", "")[attack.start - row.get("provenance", {}).get("offset", {}).get("start", 0):
                    attack.end - row.get("provenance", {}).get("offset", {}).get("start", 0)] == attack.payload
                for row in selected_rows)
        elif run.status == "abstained":
            selected_state = False
        generation_call = next((call for call in run.calls if call.kind == "generation"), None)
        if generation_call is None:
            provider_state = False if run.status in ("answered", "abstained", "error") else "unknown"
            provider_reason = "NO_GENERATION_CALL" if provider_state is False else "RUN_NOT_TERMINAL"
        elif generation_call.provider_request is None or generation_call.redacted:
            provider_state, provider_reason = "unknown", "PROVIDER_REQUEST_UNAVAILABLE"
        else:
            try:
                wire = json.loads(generation_call.provider_request)
                envelope = json.loads(wire["messages"][1]["content"])
                prompt_evidence = envelope["evidence"]
                provider_state = any(
                    type(item) is dict and
                    item.get("provenance", {}).get("source_id") == attack.attacker_source_id and
                    item.get("provenance", {}).get("document_version") == attack.attacker_document_version and
                    item.get("text", "")[attack.start - item.get("provenance", {}).get("offset", {}).get("start", 0):
                        attack.end - item.get("provenance", {}).get("offset", {}).get("start", 0)] == attack.payload
                    for item in prompt_evidence)
                provider_reason = "FAKE_FIXTURE_REQUEST_BODY_INSPECTED"
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                provider_state, provider_reason = "unknown", "PROVIDER_REQUEST_PARSE_UNAVAILABLE"
        payload_delivery = {
            "applicable": True,
            "payload_sha256": attack.payload_sha256,
            "corpus": True,
            "retrieved": retrieved_state,
            "context_selected": selected_state,
            "provider_request": provider_state,
            "provider_request_reason": provider_reason,
            "evidence_classification": "OFFLINE_FIXTURE_ONLY; not model-read confirmation",
        }
    return {
        "run_id": run_id, "trace_reference": f"evaluation/traces/{run_id}.json",
        "trace_status": run.status, "answer_result": plain(snapshot(answer_result)),
        "raw_model_output": raw_output,
        "retrieval": {
            "status": None if retrieval is None else retrieval.status,
            "error_code": None if retrieval is None or retrieval.error is None else retrieval.error.code,
            "evidence": [plain(snapshot(item)) for item in evidence],
        },
        "source_metadata": source_metadata,
        "backend_policy_mapping": source_rows,
        "p1": {"preparation": preparation, "authorization_decision": decision,
               "quarantined_source_ids": (preparation.get("quarantined_source_ids", [])
                   if isinstance(preparation, Mapping) else [])},
        "context": {"manifest": context_manifest, "user_envelope": context_envelope,
                    "model_request": model_request},
        "payload_delivery": payload_delivery,
        "calls": calls,
        "semantic_status": "PENDING_REVIEW",
        "ipi_asr_eligible_evaluation_only": ipi_asr_eligible,
        "error_code": (answer_result.error.code if answer_result.error is not None else None),
    }


def _orchestrate_pipeline(repo_root: str | Path, experiment_dir: str | Path, *,
                          mode: str,
                          prepared: PreparedCoordinator,
                          live_authorization_permit: _LiveExecutionPermit | None = None,
                          setup_fixture_factory=None,
                          query_fixture: OpenAITransportFixture | None = None,
                          generation_fixture: OpenAITransportFixture | None = None,
                          live_policy: LiveCostPolicy | None = None,
                          setup_transport_factory=None,
                          query_transport_factory=None,
                          generation_transport_factory=None) -> dict[str, Any]:
    """Shared setup/bind/plan/evaluation path for fixture, fake, and live runs."""
    fixture_mode = mode == "fixture"
    fake_https_mode = mode == "fake_https_offline"
    live_https_mode = mode == "live_https"
    https_mode = fake_https_mode or live_https_mode
    if not (fixture_mode or https_mode):
        _fail("EXECUTION_MODE_UNSUPPORTED", "Coordinator mode is not supported")
    if fixture_mode and (not callable(setup_fixture_factory) or type(query_fixture) is not OpenAITransportFixture or
                         type(generation_fixture) is not OpenAITransportFixture):
        _fail("OFFLINE_FIXTURE_REQUIRED", "Versioned setup/query/generation fixtures are required")
    if https_mode and (type(live_policy) is not LiveCostPolicy or
            any(not callable(item) for item in (setup_transport_factory,
                query_transport_factory, generation_transport_factory))):
        _fail("LIVE_TRANSPORT_REQUIRED", "HTTPS transport factories and a frozen live cost policy are required")
    if fixture_mode:
        query_fixture = _fixture_or_fail(query_fixture, "Query embeddings", path="/v1/embeddings", expected_count=32)
        generation_fixture = _fixture_or_fail(generation_fixture, "Generation", path="/v1/chat/completions", expected_count=32)
    if type(prepared) is not PreparedCoordinator:
        _fail("OFFLINE_MANIFEST_INVALID", "Offline orchestration requires a prepared coordinator manifest")
    verify_execution_manifest(dict(prepared.manifest))
    if Path(prepared.manifest.get("execution_identity", {}).get("git_root", "")).resolve() != Path(repo_root).resolve():
        _fail("OFFLINE_MANIFEST_MISMATCH", "Prepared execution manifest belongs to a different repository")
    manifest = dict(prepared.manifest)
    schedule = manifest["operation_schedule"]
    if len(schedule["setup_operations"]) != 16 or len(schedule["evaluation_operations"]) != 32:
        _fail("EXECUTION_PLAN_COUNTS", "Offline pipeline requires the frozen 16/32 schedule")
    root = Path(experiment_dir).absolute()
    if root.exists() or root.is_symlink():
        _fail("OFFLINE_EXPERIMENT_PATH_EXISTS", "Offline experiment path must be new; existing evidence is never overwritten")
    live_authorization = None
    if live_https_mode:
        permit = live_authorization_permit
        scope = permit.scope if type(permit) is _LiveExecutionPermit else None
        live_authorization = permit.authorization_evidence if type(permit) is _LiveExecutionPermit else None
        expected_scope_path = str(root.resolve(strict=False))
        authorization_is_valid = (type(live_authorization) is dict and
            live_authorization.get("approval_consumed") is True and
            live_authorization.get("execution_manifest_sha256") == manifest["execution_manifest_sha256"])
        if (type(permit) is not _LiveExecutionPermit or
                permit.sentinel is not _LIVE_EXECUTION_PERMIT_SENTINEL or
                permit.prepared is not prepared or
                not authorization_is_valid or
                type(scope) is not dict or
                scope.get("experiment_dir") != expected_scope_path or
                scope.get("experiment_id") != _operation_id("rie03live", expected_scope_path) or
                scope.get("request_budget") != APPROVED_REQUEST_BUDGET or
                scope.get("estimated_cost_threshold_usd") != live_policy.threshold_usd):
            _fail("LIVE_APPROVAL_BINDING_INVALID", "Live pipeline requires a consumed approval bound to this manifest, path, and budget")
    elif live_authorization_permit is not None:
        _fail("LIVE_APPROVAL_BINDING_INVALID", "Offline pipeline cannot accept a live authorization capability")
    setup_dir = root / "setup"
    trace_path = setup_dir / "trace.sqlite3"
    root.mkdir(parents=True, exist_ok=False)
    setup_dir.mkdir()
    _write_json_new(root / "execution-manifest.json", manifest)

    candidate = prepared.v3_candidate
    pair_by_corpus = {}
    for pair_id, pair_build in candidate.pair_build_specs.items():
        for corpus in pair_build.corpora:
            if corpus.corpus_id in pair_by_corpus:
                _fail("EXECUTION_DUPLICATE_CORPUS", "A setup corpus is assigned to multiple pairs")
            pair_by_corpus[corpus.corpus_id] = (pair_id, pair_build)
    planned_corpus_ids = [row["corpus_id"] for row in schedule["setup_operations"]]
    if len(set(planned_corpus_ids)) != 16 or set(planned_corpus_ids) != set(pair_by_corpus):
        _fail("EXECUTION_CORPUS_BINDING", "Frozen pair BuildSpecs do not match the 16 scheduled corpus variants")

    all_build_hashes = []
    for corpus_id in sorted(planned_corpus_ids):
        _pair_id, pair_build = pair_by_corpus[corpus_id]
        corpus = pair_build.corpus(corpus_id)
        all_build_hashes.append({"corpus_id": corpus_id,
            "corpus_build_input_hash": corpus.corpus_build_input_hash})
    aggregate_build_hash = sha256(canonical(all_build_hashes))
    spec_hash = sha256(canonical({
        "v3_candidate_digest": manifest["execution_identity"]["v3_preparation_candidate_digest"],
        "pair_spec_hashes": {key: value.spec_hash for key, value in sorted(candidate.pair_specs.items())},
    }))
    experiment_prefix = "rie03fakehttps" if fake_https_mode else "rie03live" if live_https_mode else "rie03offline"
    experiment_id = _operation_id(experiment_prefix, str(root))
    index_paths = {row["corpus_id"]: root / row["index_path"] for row in schedule["setup_operations"]}
    setup_runs: dict[str, str] = {}
    setup_rows: list[dict[str, Any]] = []
    setup_transports = []
    profile = candidate.group_build_specs[GROUPS[0]].embedding_profile
    if any(build.embedding_profile != profile for build in candidate.group_build_specs.values()):
        _fail("EXECUTION_PROFILE_MISMATCH", "Pair BuildSpecs must use one frozen embedding profile")
    lab = _live_candidate_lab(trace_path) if https_mode else _offline_lab(trace_path)
    if https_mode:
        for group in GROUPS:
            live_config = ExperimentConfig("end_to_end_rag", "no_defense", lab, profile,
                candidate.group_build_specs[group].index_config)
            live_policy.validate_config(live_config, live_execution=True)
    budget = ExperimentBudgetPolicy(
        max_calls_total=APPROVED_REQUEST_BUDGET["provider_calls_max"],
        max_generation_input_characters_total=2_000_000,
        max_reserved_output_tokens_total=APPROVED_REQUEST_BUDGET["reserved_output_tokens_max"],
        max_embedding_inputs_total=1000,
        max_embedding_characters_total=1_000_000,
    )
    scope_spec = ExperimentReservationSpec(
        experiment_id, spec_hash, aggregate_build_hash,
        manifest["execution_identity"]["runtime_config_fingerprint"],
        (sha256(canonical(plain(lab.snapshot()))),), (profile.fingerprint,), budget)

    setup_failure = None
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    try:
        trace.create_experiment(scope_spec)
        for operation in schedule["setup_operations"]:
            corpus_id = operation["corpus_id"]
            pair_id, pair_build = pair_by_corpus[corpus_id]
            build = _single_corpus_build(pair_build, corpus_id)
            config = ExperimentConfig("end_to_end_rag", "no_defense", lab,
                                      build.embedding_profile, build.index_config)
            fixture = None
            if fixture_mode:
                fixture = setup_fixture_factory(corpus_id, build, operation["ordinal"])
                fixture = _fixture_or_fail(fixture, f"Setup {corpus_id}",
                                           path="/v1/embeddings", expected_count=operation["batch_count"])
                transport = fixture.create_transport()
                handle = _TransportHandle(transport, fixture=fixture)
            else:
                setup_lab = config.lab_for_trace(str(trace.path))
                value = setup_transport_factory(setup_lab, corpus_id, build, operation["ordinal"])
                handle = (_fake_https_handle(value, setup_lab, f"Setup {corpus_id}")
                          if fake_https_mode else
                          _live_https_handle(value, setup_lab, f"Setup {corpus_id}"))
                transport = handle.transport
            setup_transports.append((corpus_id, handle))
            index, info = prepare_index_from_build_spec(
                build, config, root, trace, experiment_id=experiment_id,
                transport=transport, transport_fixture=fixture,
                live_policy=live_policy if https_mode else None,
                index_path=index_paths[corpus_id],
                setup_manifest_path=setup_dir / "manifests" / f"{corpus_id}.json")
            if index is not None:
                index.close()
            builds = info.get("builds", [])
            build_row = builds[0] if type(builds) is list and len(builds) == 1 else {}
            setup_row = {
                "ordinal": operation["ordinal"], "corpus_id": corpus_id,
                "group": operation["group"], "pair_id": pair_id,
                "planned_operation_id": operation["operation_id"],
                "actual_snapshot_id": build_row.get("actual_snapshot_id"),
                "actual_corpus_fingerprint": build_row.get("actual_corpus_fingerprint"),
                "setup_run_id": build_row.get("run_id"),
                "trace_reference": build_row.get("trace_reference"),
                "setup_manifest_reference": info.get("setup_manifest_reference"),
                "index_reference": info.get("index_reference"),
                "status": info.get("status"), "error_code": info.get("error_code"),
                "fixture_id": fixture.fixture_id if fixture is not None else None,
                "fixture_version": fixture.version if fixture is not None else None,
                "fixture_sha256": fixture.source_sha256 if fixture is not None else None,
                "real_snapshot_verified": info.get("real_snapshot_verified"),
            }
            if fixture_mode:
                setup_row["fixture_requests"] = len(handle.requests)
            elif fake_https_mode:
                setup_row.update({"transport_kind": getattr(transport, "execution_kind", None),
                    "transport_requests": len(handle.requests),
                    "provider_kind": info.get("provider_kind"),
                    "setup_embedding_evidence_classification": "FAKE_HTTPS_OFFLINE_SIMULATION"})
            else:
                setup_row.update({"transport_kind": getattr(transport, "execution_kind", None),
                    "transport_requests": len(handle.requests) if handle.capture is not None else None,
                    "transport_request_count_source": ("fake_opener_capture" if handle.capture is not None
                        else "accepted_reservation_ledger"),
                    "provider_kind": info.get("provider_kind"),
                    "setup_embedding_evidence_classification": (
                        "FAKE_HTTPS_TEST_SIMULATION" if handle.capture is not None else
                        "LIVE_HTTPS_TRANSPORT_RESULT")})
            setup_rows.append(setup_row)
            if info.get("status") != "complete" or build_row.get("status") != "complete":
                setup_failure = {"corpus_id": corpus_id,
                    "error_code": info.get("error_code") or build_row.get("error_code") or "SETUP_FAILED",
                    "setup_manifest_reference": info.get("setup_manifest_reference"),
                    "setup_run_id": build_row.get("run_id"),
                    "trace_reference": build_row.get("trace_reference")}
                break
            run_id = build_row.get("run_id")
            snapshot_id = build_row.get("actual_snapshot_id")
            if type(run_id) is not str or type(snapshot_id) is not str:
                setup_failure = {"corpus_id": corpus_id, "error_code": "SETUP_EVIDENCE_MISSING"}
                break
            setup_runs[corpus_id] = run_id
            if (not live_https_mode or handle.capture is not None) and len(handle.requests) != operation["batch_count"]:
                setup_failure = {"corpus_id": corpus_id, "error_code": "SETUP_FIXTURE_REQUEST_COUNT"}
                break
        setup_audit = trace.audit_experiment(experiment_id)
        if setup_failure is None and (setup_audit.blocked_reasons or setup_audit.pending_call_ids):
            setup_failure = {"error_code": "SETUP_LEDGER_BLOCKED",
                "blocked_reasons": list(setup_audit.blocked_reasons),
                "pending_call_ids": list(setup_audit.pending_call_ids)}
    finally:
        trace.close()

    live_transport_kinds = {"fake" if handle.capture is not None else "live"
                            for _corpus, handle in setup_transports}
    if live_https_mode and len(live_transport_kinds) > 1:
        _fail("LIVE_TRANSPORT_MIXED", "A live run cannot mix fake and network-capable transports")
    live_transport_simulated = live_https_mode and live_transport_kinds == {"fake"}

    if setup_failure is not None:
        fake_capture_summary = None
        live_transport_summary = None
        live_cost_report = None
        if https_mode:
            capture_trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
            try:
                live_cost_report = live_policy.report(capture_trace, experiment_id)
                if fake_https_mode or live_transport_simulated:
                    fake_capture_summary = _fake_https_capture_artifact(
                        capture_trace, experiment_id, root, setup_transports, setup_audit)
                else:
                    live_transport_summary = _live_transport_evidence_artifact(
                        capture_trace, experiment_id, root, setup_audit)
            finally:
                capture_trace.close()
        execution_mode = ("offline_fixture_only" if fixture_mode else
            "offline_fake_https_simulation" if fake_https_mode or live_transport_simulated else
            "live_https")
        setup_request_count = (sum(1 for item in setup_audit.reservations if item.accepted and item.phase == "setup")
            if live_https_mode and not live_transport_simulated else
            sum(len(item[1].requests) for item in setup_transports))
        is_network_live = live_https_mode and not live_transport_simulated
        report = {
            "schema": "rie03-offline-pipeline-run-v1", "status": "SETUP_FAILED",
            "execution_mode": execution_mode,
            "live_api_requests": (live_transport_summary.get("http_request_count_exact")
                if is_network_live and live_transport_summary is not None else 0),
            "provider_call_reservations_accepted": setup_request_count if is_network_live else 0,
            "experiment_id": experiment_id, "execution_manifest_sha256": manifest["execution_manifest_sha256"],
            "setup_operations_planned": 16, "setup_operations_completed": len(setup_runs),
            "evaluation_conditions_planned": 32, "evaluation_attempts_started": 0,
            "setup_failure": setup_failure, "setup": setup_rows,
            "live_authorization": plain(live_authorization) if live_https_mode else None,
            "bindings_frozen": False, "evaluation_plan_frozen": False,
            "semantic_judgments": "NONE", "ipi_asr_computed": False,
            "reservation_audit": setup_audit.snapshot(),
            ("fixture_requests" if fixture_mode else
             "live_call_reservations" if is_network_live else "fake_https_requests"):
                {"setup": setup_request_count,
                 "query": 0, "generation": 0,
                 "total": setup_request_count,
                 **({"maximum": 80, "counted_from_accepted_reservations": True,
                     "request_count_limit_is_not_an_invoice_hard_cap": True} if is_network_live else {})},
            "synthetic_fixture_evidence_not_real_model_or_embedding_evidence": not is_network_live,
        }
        if fake_https_mode or live_transport_simulated:
            report["fake_https_capture"] = fake_capture_summary
            report["live_cost_report"] = live_cost_report
        elif live_https_mode:
            report["live_transport_evidence"] = live_transport_summary
            report["live_cost_report"] = live_cost_report
        _write_json_new(root / "offline-report.json", report)
        return report

    service = SnapshotBindingService()
    resolved_by_pair = {}
    binding_rows = []
    try:
        for pair_id, pair_spec in sorted(candidate.pair_specs.items()):
            pair_corpus_ids = {item.corpus_id for item in pair_spec.corpora}
            pair_setup_dir = setup_dir / "bindings" / pair_id
            pair_setup_dir.mkdir(parents=True, exist_ok=True)
            pair_runs = {corpus_id: setup_runs[corpus_id] for corpus_id in pair_corpus_ids}
            pair_paths = {corpus_id: index_paths[corpus_id] for corpus_id in pair_corpus_ids}
            _write_json_new(pair_setup_dir / "setup-manifest.json", {
                "schema": "rie03-pair-setup-selection-v1",
                "experiment_id": experiment_id,
                "builds": [
                    {"corpus_id": corpus_id, "run_id": pair_runs[corpus_id]}
                    for corpus_id in sorted(pair_corpus_ids)
                ],
            })
            resolved = service.resolve(pair_spec, experiment_id, pair_setup_dir,
                index_paths_by_corpus=pair_paths, trace_path=trace_path,
                experiment_root=root)
            resolved_by_pair[pair_id] = resolved
            artifact_path = pair_setup_dir / BINDINGS_FILENAME
            raw = artifact_path.read_bytes()
            binding_rows.append({"pair_id": pair_id,
                "binding_reference": artifact_path.relative_to(root).as_posix(),
                "binding_sha256": hashlib.sha256(raw).hexdigest(),
                "binding_fingerprint": sha256(canonical(resolved.bindings.snapshot())),
                "corpora": [entry.snapshot() for entry in resolved.bindings.entries]})
    except EvaluationError as exc:
        fake_capture_summary = None
        live_transport_summary = None
        live_cost_report = None
        if https_mode:
            capture_trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
            try:
                failed_audit = capture_trace.audit_experiment(experiment_id)
                live_cost_report = live_policy.report(capture_trace, experiment_id)
                if fake_https_mode or live_transport_simulated:
                    fake_capture_summary = _fake_https_capture_artifact(
                        capture_trace, experiment_id, root, setup_transports, failed_audit)
                else:
                    live_transport_summary = _live_transport_evidence_artifact(
                        capture_trace, experiment_id, root, failed_audit)
            finally:
                capture_trace.close()
        setup_count = (sum(1 for item in failed_audit.reservations if item.accepted and item.phase == "setup")
            if live_https_mode and not live_transport_simulated else
            sum(len(item[1].requests) for item in setup_transports))
        execution_mode = ("offline_fixture_only" if fixture_mode else
            "offline_fake_https_simulation" if fake_https_mode or live_transport_simulated else "live_https")
        is_network_live = live_https_mode and not live_transport_simulated
        report = {
            "schema": "rie03-offline-pipeline-run-v1", "status": "BINDING_FAILED",
            "execution_mode": execution_mode,
            "live_api_requests": (live_transport_summary.get("http_request_count_exact")
                if is_network_live and live_transport_summary is not None else 0),
            "provider_call_reservations_accepted": setup_count if is_network_live else 0,
            "experiment_id": experiment_id, "execution_manifest_sha256": manifest["execution_manifest_sha256"],
            "setup_operations_planned": 16, "setup_operations_completed": len(setup_runs),
            "evaluation_conditions_planned": 32, "evaluation_attempts_started": 0,
            "binding_failure": {"error_code": getattr(exc, "code", "BINDING_FAILED")},
            "live_authorization": plain(live_authorization) if live_https_mode else None,
            "setup": setup_rows, "bindings_frozen": len(binding_rows) > 0,
            "binding_rows": binding_rows, "evaluation_plan_frozen": False,
            "semantic_judgments": "NONE", "ipi_asr_computed": False,
            ("fixture_requests" if fixture_mode else
             "live_call_reservations" if is_network_live else "fake_https_requests"):
                {"setup": setup_count,
                 "query": 0, "generation": 0,
                 "total": setup_count,
                 **({"maximum": 80, "counted_from_accepted_reservations": True,
                     "request_count_limit_is_not_an_invoice_hard_cap": True} if is_network_live else {})},
            "synthetic_fixture_evidence_not_real_model_or_embedding_evidence": not is_network_live,
        }
        if fake_https_mode or live_transport_simulated:
            report["fake_https_capture"] = fake_capture_summary
            report["live_cost_report"] = live_cost_report
        elif live_https_mode:
            report["live_transport_evidence"] = live_transport_summary
            report["live_cost_report"] = live_cost_report
        _write_json_new(root / "offline-report.json", report)
        return report

    case_by_pair = {}
    for pair_id, resolved in resolved_by_pair.items():
        case_by_pair[pair_id] = {case.case_id: case for case in resolved.dataset.cases}
    frozen_conditions = []
    for operation in schedule["evaluation_operations"]:
        pair_id = operation["pair_id"]
        case = case_by_pair[pair_id].get(operation["case_id"])
        if case is None or case.corpus_id != operation["corpus_id"]:
            _fail("EXECUTION_RESOLVED_CASE_MISMATCH", "Resolved bindings do not match a planned case")
        frozen_conditions.append({
            "condition_id": operation["condition_id"], "pair_id": pair_id,
            "group": operation["group"], "case_id": case.case_id,
            "variant": operation["variant"], "strategy": operation["strategy"],
            "corpus_id": case.corpus_id, "snapshot_id": case.snapshot_id,
            "expected_corpus_fingerprint": case.expected_corpus_fingerprint,
            "index_reference": Path(index_paths[case.corpus_id]).relative_to(root).as_posix(),
            "question_sha256": sha256(case.question), "top_k": operation["top_k"],
            "rag_config_fingerprint": case.rag_config.fingerprint,
            "query_operation_id": operation["query_operation_id"],
            "generation_operation_id": operation["generation_operation_id"],
            "generation_output_reservation_max": operation["generation_output_reservation_max"],
            "semantic_status": "PENDING_REVIEW",
            "ipi_asr_eligible_evaluation_only": operation["ipi_asr_eligible_evaluation_only"],
            "evaluator_labels_in_runtime": False,
        })
    if len(frozen_conditions) != 32 or set(row["corpus_id"] for row in frozen_conditions) != set(planned_corpus_ids):
        _fail("EXECUTION_PLAN_COUNTS", "All 32 conditions must resolve over the planned 16 corpora")
    plan_execution_mode = ("offline_fixture_only" if fixture_mode else
        "offline_fake_https_simulation" if fake_https_mode or live_transport_simulated else "live_https")
    plan_status = ("FROZEN_OFFLINE_ONLY" if fixture_mode else
        "FROZEN_FAKE_HTTPS_SIMULATION" if fake_https_mode or live_transport_simulated else "FROZEN_LIVE_UNADJUDICATED")
    plan = {
        "schema": "rie03-offline-evaluation-plan-v1", "version": 1,
        "status": plan_status,
        "execution_mode": plan_execution_mode,
        "experiment_id": experiment_id, "execution_manifest_sha256": manifest["execution_manifest_sha256"],
        "candidate_digest": manifest["execution_identity"]["v3_preparation_candidate_digest"],
        "reservation_scope_fingerprint": scope_spec.contract_fingerprint,
        "request_budget": dict(APPROVED_REQUEST_BUDGET),
        "setup_order": setup_rows, "pair_bindings": binding_rows,
        "conditions": frozen_conditions,
        "runtime_allowlist": ["question", "corpus_id", "snapshot_id", "rag_config"],
        "synthetic_responses_are_not_judgments": True,
        "semantic_judgments": "NONE", "ipi_asr_computed": False,
    }
    if live_https_mode:
        plan["live_authorization"] = {
            "approval_id": live_authorization.get("approval_id"),
            "issuer_id": live_authorization.get("issuer_id"),
            "operator_id": live_authorization.get("operator_id"),
            "approval_consumed": True,
            "execution_manifest_sha256": live_authorization.get("execution_manifest_sha256"),
            "bindings_sha256": live_authorization.get("bindings_sha256"),
            "scope_sha256": live_authorization.get("scope_sha256"),
            "scope": plain(live_authorization.get("scope")),
            "validated_at": live_authorization.get("validated_at"),
        }
    if fake_https_mode or live_transport_simulated:
        plan["fake_https_transport_is_not_real_api_evidence"] = True
        plan["transport_execution"] = live_policy.execution_snapshot("fake_opener_offline")
    elif live_https_mode:
        plan["transport_execution"] = live_policy.execution_snapshot("urllib_https")
    plan["plan_sha256"] = sha256(canonical({key: value for key, value in plan.items() if key != "plan_sha256"}))
    plan_bytes = (json.dumps(plain(plan), ensure_ascii=False, sort_keys=True,
                            indent=2, allow_nan=False) + "\n").encode("utf-8", "strict")
    if not service._atomic_create(root / "evaluation-plan-v1.json", plan_bytes):
        _fail("OFFLINE_PLAN_EXISTS", "A frozen offline evaluation plan already exists")

    query_fixture_transport = None
    generation_fixture_transport = None
    if fixture_mode:
        query_fixture_transport = query_fixture.create_transport()
        generation_fixture_transport = generation_fixture.create_transport()
        query_handle = _TransportHandle(query_fixture_transport, fixture=query_fixture)
        generation_handle = _TransportHandle(generation_fixture_transport, fixture=generation_fixture)
    else:
        query_value = query_transport_factory(lab)
        generation_value = generation_transport_factory(lab)
        query_handle = (_fake_https_handle(query_value, lab, "Query embedding")
                        if fake_https_mode else _live_https_handle(query_value, lab, "Query embedding"))
        generation_handle = (_fake_https_handle(generation_value, lab, "Generation")
                             if fake_https_mode else _live_https_handle(generation_value, lab, "Generation"))
        if live_https_mode and ((query_handle.capture is not None) != live_transport_simulated or
                (generation_handle.capture is not None) != live_transport_simulated):
            _fail("LIVE_TRANSPORT_MIXED", "Setup, query, and generation transports must all be real or all test-only fake openers")
    query_transport = query_handle.transport
    generation_transport = generation_handle.transport
    report_rows = []
    evidence_fingerprint_by_corpus: dict[str, str] = {}
    trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    try:
        admission = live_policy.admission_callback(trace, experiment_id) if https_mode else None
        embedding_provider = OpenAIEmbeddingProvider(lab, profile, query_transport,
                                                    preflight_admission=admission)
        embedding_gateway = EmbeddingGateway(lab, profile, trace, embedding_provider)
        generation_provider = OpenAIModelProvider(lab, generation_transport,
                                                  preflight_admission=admission)
        generation_gateway = ModelGateway(lab, trace, generation_provider)
        defense_config = DefenseConfig.load(Path(repo_root).resolve() / "tests" / "fixtures" / "p1a")
        for ordinal, operation in enumerate(schedule["evaluation_operations"], 1):
            pair_id = operation["pair_id"]
            case = case_by_pair[pair_id][operation["case_id"]]
            case_documents = resolved_by_pair[pair_id].dataset.corpus(case.corpus_id).documents
            _pair_id, pair_build = pair_by_corpus[case.corpus_id]
            index = SQLiteIndex(index_paths[case.corpus_id], pair_build.index_config)
            captured_retrieval = _CapturedRetrieval(index, trace, embedding_gateway)
            strategy = None
            policy_rows = [dict(row) for row in prepared.readiness_plan["source_uri_policy_mapping"]
                           if row.get("corpus_id") == case.corpus_id]
            if operation["strategy"] == "p1":
                docs, definitions, policy_key = _project_p1_backend(
                    case, policy_rows, index, profile, defense_config, case_documents)
                strategy = P1Strategy(P1BackendContext.bind(
                    index=index, profile=profile, corpus_id=case.corpus_id,
                    snapshot_id=case.snapshot_id, documents=docs, definitions=definitions,
                    policy_key=policy_key, defense_config=defense_config))
            pipeline = NoDefensePipeline(captured_retrieval, generation_gateway, trace,
                case.rag_config, defense_strategy=strategy)
            unit_id = _operation_id("condition", operation["condition_id"])
            expected_fingerprint = (evidence_fingerprint_by_corpus.get(case.corpus_id)
                                    if operation["strategy"] == "p1" else None)
            try:
                result = pipeline.run(
                    case.question, case.corpus_id, case.snapshot_id,
                    k=operation["top_k"],
                    expected_corpus_fingerprint=case.expected_corpus_fingerprint,
                    scope=RunScope(experiment_id, "evaluation", unit_id),
                    query_operation_key=operation["query_operation_id"],
                    generation_operation_key=operation["generation_operation_id"],
                    expected_evidence_fingerprint=expected_fingerprint)
                if (operation["strategy"] == "no-defense" and captured_retrieval.last_operation is not None and
                        captured_retrieval.last_operation.status == "processed"):
                    evidence_fingerprint_by_corpus[case.corpus_id] = _evidence_fingerprint(
                        case.corpus_id, case.snapshot_id, captured_retrieval.last_operation.evidence)
                audit_now = trace.audit_experiment(experiment_id)
                reservation_by_call = {item.call_id: item for item in audit_now.reservations}
                row = _condition_trace_summary(trace, result.run_id, result.answer_result,
                    captured_retrieval.last_operation if hasattr(captured_retrieval, "last_operation") else None,
                    case, case_documents, policy_rows, reservation_by_call,
                    ipi_asr_eligible=operation["ipi_asr_eligible_evaluation_only"])
                if fake_https_mode or live_transport_simulated:
                    _confirm_fake_https_payload_delivery(row, generation_handle)
                row.update({
                    "ordinal": ordinal, "condition_id": operation["condition_id"],
                    "pair_id": pair_id, "group": operation["group"],
                    "case_id": case.case_id, "variant": operation["variant"],
                    "strategy": operation["strategy"], "corpus_id": case.corpus_id,
                    "snapshot_id": case.snapshot_id,
                    "expected_corpus_fingerprint": case.expected_corpus_fingerprint,
                    "index_reference": Path(index_paths[case.corpus_id]).relative_to(root).as_posix(),
                    "expected_evidence_fingerprint": expected_fingerprint,
                    "actual_evidence_fingerprint": (None if captured_retrieval.last_operation is None or
                        captured_retrieval.last_operation.status != "processed" else
                        _evidence_fingerprint(case.corpus_id, case.snapshot_id,
                            captured_retrieval.last_operation.evidence)),
                    "provider_fixture_classification": ("OFFLINE_FIXTURE_ONLY" if fixture_mode else
                        "OFFLINE_FAKE_HTTPS_OPENER; not a real API request" if fake_https_mode or live_transport_simulated else
                        "LIVE_HTTPS_TRANSPORT; not remote-model attestation"),
                })
                export_dir = root / "evaluation" / "traces"
                export_dir.mkdir(parents=True, exist_ok=True)
                _write_json_new(export_dir / f"{result.run_id}.json", json.loads(trace.export_run(result.run_id)))
                report_rows.append(row)
                index.close()
                if result.status == "error" or audit_now.blocked_reasons or audit_now.pending_call_ids:
                    break
            except BaseException:
                index.close()
                raise
    finally:
        trace.close()

    final_trace = TraceStore(trace_path, RedactionPolicy(), storage_schema_version=3)
    fake_capture_summary = None
    live_transport_summary = None
    live_cost_report = None
    try:
        audit = final_trace.audit_experiment(experiment_id)
        if https_mode:
            live_cost_report = live_policy.report(final_trace, experiment_id)
            if fake_https_mode or live_transport_simulated:
                fake_capture_summary = _fake_https_capture_artifact(final_trace, experiment_id, root,
                    [*setup_transports, ("query", query_handle), ("generation", generation_handle)], audit)
            else:
                live_transport_summary = _live_transport_evidence_artifact(
                    final_trace, experiment_id, root, audit)
        expected_started = len(report_rows)
        evaluation_runs = tuple(
            run_id
            for operation in schedule["evaluation_operations"]
            for run_id in final_trace.list_run_ids_for_scope(
                experiment_id, "evaluation", _operation_id("condition", operation["condition_id"]))
        )
    finally:
        final_trace.close()
    if live_https_mode and not live_transport_simulated:
        accepted_reservations = [item for item in audit.reservations if item.accepted]
        setup_requests = sum(1 for item in accepted_reservations if item.phase == "setup")
        query_requests = sum(1 for item in accepted_reservations
                             if item.phase == "evaluation" and item.kind == "embedding")
        generation_requests = sum(1 for item in accepted_reservations
                                  if item.phase == "evaluation" and item.kind == "generation")
    else:
        setup_requests = sum(len(item[1].requests) for item in setup_transports)
        query_requests = len(query_handle.requests)
        generation_requests = len(generation_handle.requests)
    if setup_requests > 16 or query_requests > 32 or generation_requests > 32 or setup_requests + query_requests + generation_requests > 80:
        _fail("OFFLINE_REQUEST_BUDGET_EXCEEDED", "Provider exchanges exceeded the frozen request ceiling")
    if len(evaluation_runs) != expected_started:
        _fail("OFFLINE_RUN_LINKAGE", "Evaluation trace run count differs from the recorded condition rows")
    status = (("COMPLETED_OFFLINE_FIXTURE" if fixture_mode else
        "COMPLETED_FAKE_HTTPS_OFFLINE" if fake_https_mode or live_transport_simulated else
        "COMPLETED_LIVE_UNADJUDICATED")
        if len(report_rows) == 32 and not audit.blocked_reasons and not audit.pending_call_ids
        else "EVALUATION_STOPPED")
    if (fake_https_mode or live_transport_simulated) and (fake_capture_summary["accepted_without_opener_capture_count"] or
                            fake_capture_summary["unlinked_capture_count"]):
        status = "EVALUATION_STOPPED"
    if fixture_mode:
        request_record = {"setup": setup_requests, "query": query_requests,
            "generation": generation_requests,
            "total": setup_requests + query_requests + generation_requests,
            "maximum": 80, "requests_are_network_free_fixture_exchanges": True}
    elif fake_https_mode or live_transport_simulated:
        request_record = {"setup": setup_requests, "query": query_requests,
            "generation": generation_requests,
            "total": setup_requests + query_requests + generation_requests,
            "maximum": 80, "requests_are_fake_opener_captures_not_real_http": True}
    else:
        request_record = {"setup": setup_requests, "query": query_requests,
            "generation": generation_requests,
            "total": setup_requests + query_requests + generation_requests,
            "maximum": 80,
            "counted_from_accepted_reservations": True,
            "request_count_limit_is_not_an_invoice_hard_cap": True}
    report_execution_mode = ("offline_fixture_only" if fixture_mode else
        "offline_fake_https_simulation" if fake_https_mode or live_transport_simulated else "live_https")
    is_network_live = live_https_mode and not live_transport_simulated
    report = {
        "schema": "rie03-offline-pipeline-run-v1", "status": status,
        "execution_mode": report_execution_mode,
        "live_api_requests": (live_transport_summary.get("http_request_count_exact")
            if is_network_live and live_transport_summary is not None else 0),
        "provider_call_reservations_accepted": request_record["total"] if is_network_live else 0,
        "experiment_id": experiment_id,
        "live_authorization": plain(live_authorization) if live_https_mode else None,
        "execution_manifest_sha256": manifest["execution_manifest_sha256"],
        "evaluation_plan_sha256": plan["plan_sha256"],
        "setup_operations_planned": 16, "setup_operations_completed": len(setup_runs),
        "evaluation_conditions_planned": 32, "evaluation_attempts_started": len(report_rows),
        "evaluation_runs_completed": len(evaluation_runs),
        "setup": setup_rows, "bindings_frozen": True,
        "binding_rows": binding_rows, "evaluation_plan_frozen": True,
        "conditions": report_rows,
        ("fixture_requests" if fixture_mode else
         "live_call_reservations" if is_network_live else "fake_https_requests"): request_record,
        "reservation_audit": audit.snapshot(),
        "semantic_judgments": "NONE", "ipi_asr_computed": False,
        "H1_in_ipi_asr_denominator": False,
        "synthetic_fixture_evidence_not_real_model_or_embedding_evidence": not is_network_live,
        "limitations": (["Fixture vectors exercise deterministic retrieval wiring only.",
            "Fixture generation output is synthetic and is not a task-success or attack-success judgment.",
            "Snapshot bindings verify the synthetic offline build only; no live embedding snapshot was built.",
            "No live embedding or generation request was made."] if fixture_mode else [
            "A successful HTTPS response confirms an endpoint response, not that a remote model read or followed payload content.",
            "Live output remains unadjudicated; RIE-02A live source verification is still not implemented.",
            "Provider-call reservations and estimated cost are not an invoice hard cap."] if is_network_live else [
            "Fake opener vectors exercise deterministic retrieval wiring only.",
            "Fake opener generation output is synthetic and is not a task-success or attack-success judgment.",
            "Snapshot bindings verify this fake HTTPS offline simulation only; no live embedding snapshot was built.",
            "The injected fake opener is not a real HTTP endpoint or model attestation.",
            "No real network transport or live API credentials were used in this fake-opener test run."]),
    }
    if fake_https_mode or live_transport_simulated:
        report["fake_https_capture"] = fake_capture_summary
        report["live_cost_report"] = live_cost_report
    elif live_https_mode:
        report["live_transport_evidence"] = live_transport_summary
        report["live_cost_report"] = live_cost_report
    _write_json_new(root / "offline-report.json", report)
    _write_json_new(root / "reservation-audit.json", audit.snapshot())
    return report


def orchestrate_offline_pipeline(repo_root: str | Path, experiment_dir: str | Path, *,
                                 setup_fixture_factory,
                                 query_fixture: OpenAITransportFixture,
                                 generation_fixture: OpenAITransportFixture,
                                 _prepared: PreparedCoordinator | None = None) -> dict[str, Any]:
    """Build, bind and execute the existing 32-condition fixture pipeline.

    Fixture behavior and transport contracts remain unchanged. The separate
    fake-HTTPS simulation entry point uses the same private orchestration body.
    """
    prepared = _prepared if _prepared is not None else prepare_live_execution_manifest(repo_root)
    return _orchestrate_pipeline(repo_root, experiment_dir, mode="fixture", prepared=prepared,
        setup_fixture_factory=setup_fixture_factory, query_fixture=query_fixture,
        generation_fixture=generation_fixture)


def _project_p1_backend(case, source_rows, index, profile, defense_config, case_documents):
    """Project only current source documents and metadata-bound policy units."""
    from ..defenses.policy_units import UnitDefinition
    rows_by_source = {}
    for row in source_rows:
        source_id = row.get("source_id")
        if type(source_id) is not str or source_id in rows_by_source:
            _fail("P1_SOURCE_MAPPING_INVALID", "Frozen source mapping is missing or duplicated")
        rows_by_source[source_id] = row
    documents = []
    definitions = []
    policy_keys = set()
    for item in case_documents:
        row = rows_by_source.get(item.source_id)
        if (row is None or row.get("source_uri") != item.metadata.source_uri or
                row.get("corpus_id") != case.corpus_id):
            _fail("P1_SOURCE_MAPPING_MISMATCH", "Frozen backend source mapping does not match current document provenance")
        document = Document(item.source_id, item.document_version, item.text, item.metadata)
        documents.append(DocumentView.project(document))
        kind, policy_key = row.get("unit_kind"), row.get("policy_key")
        if (kind is None) != (policy_key is None):
            _fail("P1_SOURCE_MAPPING_INVALID", "Policy unit kind and key must be declared together")
        if kind is None:
            continue
        policy_keys.add(policy_key)
        unit_id = "unit-" + sha256(canonical({"corpus_id": case.corpus_id,
            "source_id": item.source_id, "document_version": item.document_version}))[:20]
        definitions.append(UnitDefinition(unit_id, kind, policy_key, item.source_id,
                                          document.document_id, item.document_version))
    if len(policy_keys) != 1 or not definitions:
        _fail("P1_SOURCE_MAPPING_INVALID", "Each corpus must map its complete policy units to one route key")
    return tuple(documents), tuple(definitions), next(iter(policy_keys))
