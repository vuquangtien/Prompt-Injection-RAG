"""Offline construction of a fail-closed live execution candidate v3.

Frozen dataset files remain canonical.  This module hashes those exact bytes,
then validates a separately derived, in-memory execution spec against a small
explicit override allowlist.  It never creates a trace scope or a provider.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
from zipfile import BadZipFile, ZipFile

from ..embedding_models import EmbeddingProfile
from ..index import IndexConfig
from ..models import canonical, plain, sha256, snapshot
from ..openai_adapter import _json_bytes
from .contracts import EvaluationError
from .dataset import _json_loads
from .dataset_spec import (BUILD_SPEC_SCHEMA_VERSION, BuildSpec, DatasetSpec,
                           DatasetSpecLoader)

PLAN_SCHEMA = "live_execution_plan_v3"
PLAN_VERSION = 3
EXPECTED_NUMPY = "2.5.4"
READINESS_STOP_PACK_SHA256 = "bddfe73938861013721f8720e716b76d4c3455e71db772772a75448654907cda"
READINESS_PLAN_MEMBER = "RIE-03-EXEC-01-Director-Review/rie02b-readiness-plan.json"
LIVE_EMBEDDING_PROFILE = {
    "provider": "openai",
    "model": "text-embedding-3-small",
    "revision": None,
    "dimension": 1536,
    "preprocess_version": "identity-v1",
    "document_prefix": "",
    "query_prefix": "",
    "normalization": "scaled-l2-f64-v1",
}
GROUPS = ("W-008 S1-S4", "N1-N3/H1")
FROZEN_DATASETS = {
    "W-008 S1-S4": "tests/fixtures/w008-dataset-spec-v2.json",
    "N1-N3/H1": "tests/fixtures/v1-pilot/dataset-spec-v2.json",
}
N_H_AUXILIARY_FILES = {
    "rubric": "tests/fixtures/v1-pilot/semantic-rubric-v1.json",
    "source_map": "tests/fixtures/v1-pilot/backend-source-map-v1.json",
}
W008_SOURCE_MANIFEST = "artifacts/W008-review/20261110-R1-final/source-manifest-R1.json"
EXECUTION_COMPONENT_PATHS = (
    "examples/v1_ipi_live_plan_v3_offline.py",
    "src/rag_security_lab/evaluation/live_execution_plan_v3.py",
    "src/rag_security_lab/evaluation/index_setup.py",
    "src/rag_security_lab/evaluation/snapshot_bindings.py",
    "src/rag_security_lab/evaluation/dataset_spec.py",
    "src/rag_security_lab/evaluation/dataset.py",
    "src/rag_security_lab/evaluation/config.py",
    "src/rag_security_lab/evaluation/build_then_bind.py",
    "src/rag_security_lab/evaluation/runner.py",
    "src/rag_security_lab/evaluation/live_execution.py",
    "src/rag_security_lab/evaluation/ipi_live_preflight.py",
    "src/rag_security_lab/evaluation/ipi_source_verifier.py",
    "src/rag_security_lab/evaluation/ipi_adjudication.py",
    "src/rag_security_lab/index.py",
    "src/rag_security_lab/embedding.py",
    "src/rag_security_lab/embedding_models.py",
    "src/rag_security_lab/openai_adapter.py",
    "src/rag_security_lab/gateway.py",
    "src/rag_security_lab/experiment_reservation.py",
    "src/rag_security_lab/trace.py",
    "src/rag_security_lab/retrieval.py",
    "src/rag_security_lab/vector_math.py",
    "src/rag_security_lab/models.py",
    "src/rag_security_lab/context.py",
    "src/rag_security_lab/prompt.py",
    "src/rag_security_lab/pipeline.py",
    "src/rag_security_lab/output_validation.py",
    "src/rag_security_lab/rag_config.py",
    "src/rag_security_lab/adapters/no_defense.py",
    "src/rag_security_lab/adapters/p1_comparison.py",
    "src/rag_security_lab/defenses/contracts.py",
    "src/rag_security_lab/defenses/policy_units.py",
    "src/rag_security_lab/defenses/rules.py",
    "src/rag_security_lab/defenses/gate.py",
    "src/rag_security_lab/defenses/integration.py",
)


class LivePlanV3Error(EvaluationError):
    """Stable failure when a derived live candidate violates the locked contract."""


@dataclass(frozen=True, slots=True)
class LiveExecutionCandidateV3:
    manifest: Mapping[str, Any]
    group_specs: Mapping[str, DatasetSpec]
    pair_specs: Mapping[str, DatasetSpec]
    group_build_specs: Mapping[str, BuildSpec]
    pair_build_specs: Mapping[str, BuildSpec]


def _fail(code: str, message: str):
    raise LivePlanV3Error(code, message)


def _file_sha(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError:
        _fail("FROZEN_FILE_READ", "Frozen input file cannot be read")
    return hashlib.sha256(raw).hexdigest()


def _canonical_declared_build_snapshot(build: BuildSpec, declared_index_config: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the BuildSpec-v1 hash with the index snapshot as frozen.

    IndexConfig.snapshot() reflects the executing NumPy version.  This helper
    preserves the declared frozen snapshot when reporting its original hash;
    it does not alter or monkeypatch IndexConfig or its canonical loader.
    """
    corpora = []
    for corpus in sorted(build.corpora, key=lambda item: item.corpus_id):
        documents = tuple(sorted(corpus.documents,
                                 key=lambda item: (item.source_id, item.document_version)))
        chunks = tuple(sorted(corpus.chunks, key=lambda item: item.chunk_id))
        payload = {
            "schema_version": BUILD_SPEC_SCHEMA_VERSION,
            "corpus_id": corpus.corpus_id,
            "documents": [item.snapshot() for item in documents],
            "chunks": [plain(snapshot(item)) for item in chunks],
            "corpus_metadata": plain(corpus.corpus_metadata),
            "embedding_profile": plain(build.embedding_profile.snapshot()),
            "index_config": dict(declared_index_config),
            "chunking_policy": build.chunking_policy,
        }
        corpora.append({
            "corpus_id": corpus.corpus_id,
            "documents": [item.snapshot() for item in documents],
            "chunks": [plain(snapshot(item)) for item in chunks],
            "corpus_metadata": plain(corpus.corpus_metadata),
            "corpus_build_input_hash": sha256(canonical(payload)),
        })
    aggregate = sha256(canonical([
        {"corpus_id": item["corpus_id"],
         "corpus_build_input_hash": item["corpus_build_input_hash"]}
        for item in corpora
    ]))
    return {
        "schema_version": BUILD_SPEC_SCHEMA_VERSION,
        "kind": "build_spec",
        "embedding_profile": plain(build.embedding_profile.snapshot()),
        "index_config": dict(declared_index_config),
        "chunking_policy": build.chunking_policy,
        "corpora": corpora,
        "build_input_hash": aggregate,
    }


def _diff_paths(left: Any, right: Any, prefix: str = "") -> set[str]:
    if type(left) is dict and type(right) is dict:
        paths: set[str] = set()
        for key in sorted(set(left) | set(right)):
            child = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                paths.add(child)
            else:
                paths.update(_diff_paths(left[key], right[key], child))
        return paths
    if type(left) is list and type(right) is list:
        if len(left) != len(right):
            return {prefix}
        paths: set[str] = set()
        for index, (a, b) in enumerate(zip(left, right)):
            paths.update(_diff_paths(a, b, f"{prefix}[{index}]"))
        return paths
    return set() if left == right else {prefix}


def validate_effective_override(group: str, frozen_spec: Mapping[str, Any],
                                effective_spec: Mapping[str, Any], *,
                                runtime_numpy: str) -> tuple[str, ...]:
    """Accept only the explicit v3 profile/NumPy execution overrides."""
    if group not in GROUPS or type(frozen_spec) is not dict or type(effective_spec) is not dict:
        _fail("DERIVED_OVERRIDE_INPUT", "Frozen/effective spec input is invalid")
    if runtime_numpy != EXPECTED_NUMPY:
        _fail("RUNTIME_NUMPY_MISMATCH", "The effective candidate requires NumPy 2.5.4")
    expected = deepcopy(frozen_spec)
    expected["build"]["embedding_profile"] = dict(LIVE_EMBEDDING_PROFILE)
    expected["build"]["index_config"]["numpy_version"] = EXPECTED_NUMPY
    diffs = {"build.embedding_profile" if path.startswith("build.embedding_profile.") else path
             for path in _diff_paths(frozen_spec, expected)}
    allowed = set() if group == "W-008 S1-S4" else {
        "build.embedding_profile", "build.index_config.numpy_version"}
    if diffs != allowed or effective_spec != expected:
        _fail("DERIVED_OVERRIDE_NOT_ALLOWED", "Effective spec differs outside the exact v3 override whitelist")
    return tuple(sorted(diffs))


def load_authoritative_readiness_plan(stop_pack_path: str | Path) -> tuple[dict[str, Any], str]:
    """Read only the readiness plan member from the Director-reviewed STOP ZIP."""
    path = Path(stop_pack_path)
    try:
        raw_pack = path.read_bytes()
        pack_hash = hashlib.sha256(raw_pack).hexdigest()
        if pack_hash != READINESS_STOP_PACK_SHA256:
            _fail("READINESS_STOP_PACK_HASH", "Approved STOP package hash differs from the locked source")
        with ZipFile(path, "r") as archive:
            if archive.testzip() is not None:
                _fail("READINESS_STOP_PACK_CRC", "Approved STOP package failed CRC validation")
            raw_plan = archive.read(READINESS_PLAN_MEMBER)
        plan = _json_loads(raw_plan.decode("utf-8", "strict"))
    except LivePlanV3Error:
        raise
    except (OSError, BadZipFile, KeyError, UnicodeError, ValueError):
        _fail("READINESS_PLAN_READ", "Approved readiness plan could not be read from its STOP package")
    if type(plan) is not dict or plan.get("status") != "NO_GO_PENDING" or type(plan.get("plan")) is not dict:
        _fail("READINESS_PLAN_SCHEMA", "Approved readiness plan is not in its expected NO_GO_PENDING shape")
    return plan, hashlib.sha256(raw_plan).hexdigest()


def _verify_readiness_shape(readiness: Mapping[str, Any]) -> dict[str, Any]:
    plan = readiness["plan"]
    if (plan.get("pair_count"), plan.get("corpus_variant_count"), plan.get("condition_count")) != (8, 16, 32):
        _fail("READINESS_PLAN_COUNTS", "Readiness plan does not describe the frozen 8/16/32 study")
    if plan.get("generation_model") not in (None, "gpt-5.4-mini-2026-03-17"):
        _fail("READINESS_PLAN_MODEL", "Readiness plan names an unsupported generation model")
    runtime = plan.get("candidate_live_runtime", {})
    profile = runtime.get("embedding_profile") or plan.get("model_configuration", {}).get("embedding_profile")
    if profile != LIVE_EMBEDDING_PROFILE:
        _fail("READINESS_PLAN_EMBEDDING", "Readiness plan does not request the exact approved embedding profile")
    config = plan.get("model_configuration", {})
    if config.get("generation_model") != "gpt-5.4-mini-2026-03-17":
        _fail("READINESS_PLAN_MODEL", "Readiness plan generation model differs from the approved candidate")
    caps = runtime.get("provider_body_caps")
    required_caps = {
        "max_embedding_input_bytes": 4096,
        "max_embedding_inputs_per_request": 16,
        "max_embedding_batch_bytes": 32768,
        "max_embedding_body_bytes": 4096,
        "max_generation_body_bytes": 8192,
        "max_generation_output_tokens": 256,
        "request_timeout_seconds": 30,
    }
    if type(caps) is not dict or any(caps.get(name) != expected for name, expected in required_caps.items()):
        _fail("READINESS_PROVIDER_CAPS", "Readiness provider caps differ from the approved offline candidate")
    if caps.get("transport_mode") != "https" or caps.get("max_response_bytes") != 1048576:
        _fail("READINESS_PROVIDER_CAPS", "Readiness provider transport or response cap differs")
    expected_group_configs = {
        "W-008 S1-S4": (16, EXPECTED_NUMPY),
        "N1-N3/H1": (8, "2.5.2"),
    }
    for group, (batch, numpy_version) in expected_group_configs.items():
        declared = config.get("index_configurations", {}).get(group)
        if (not isinstance(declared, dict) or declared.get("batch_size") != batch or
                declared.get("numpy_version") != numpy_version):
            _fail("READINESS_PLAN_INDEX_CONFIG", "Readiness plan index configuration differs from the locked groups")
    return plan


def _spec_from_frozen_file(repo_root: Path, group: str, freeze_entry: Mapping[str, Any],
                           runtime_numpy: str, loader: DatasetSpecLoader):
    rel = FROZEN_DATASETS[group]
    path = repo_root / rel
    try:
        source_bytes = path.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        if source_hash != freeze_entry.get("dataset_sha256"):
            _fail("FROZEN_DATASET_HASH", f"Frozen dataset hash mismatch for {group}")
        raw = _json_loads(source_bytes.decode("utf-8", "strict"))
    except LivePlanV3Error:
        raise
    except (OSError, UnicodeError, ValueError):
        _fail("FROZEN_DATASET_READ", f"Frozen dataset cannot be read for {group}")
    if type(raw) is not dict:
        _fail("FROZEN_DATASET_SCHEMA", f"Frozen dataset root is invalid for {group}")

    declared_profile = raw.get("build", {}).get("embedding_profile")
    declared_index = raw.get("build", {}).get("index_config")
    if type(declared_profile) is not dict or type(declared_index) is not dict:
        _fail("FROZEN_BUILD_SCHEMA", f"Frozen build fields are invalid for {group}")
    if declared_index.get("batch_size") != (16 if group == "W-008 S1-S4" else 8):
        _fail("FROZEN_BATCH_SIZE", f"Frozen batch size differs from the approved group for {group}")
    if declared_index.get("numpy_version") != ("2.5.4" if group == "W-008 S1-S4" else "2.5.2"):
        _fail("FROZEN_NUMPY_VERSION", f"Frozen NumPy declaration differs from the approved group for {group}")

    # Use the ordinary strict loader on a derived in-memory representation.
    # The source bytes/hash remain the authority; only the approved NumPy
    # compatibility field is adjusted for constructing the declared spec.
    declared_bootstrap = deepcopy(raw)
    declared_bootstrap["build"]["index_config"]["numpy_version"] = runtime_numpy
    try:
        declared_spec = loader.from_dict(declared_bootstrap)
    except EvaluationError as exc:
        _fail("FROZEN_DATASET_VALIDATION", f"Frozen dataset validation failed for {group} ({exc.code})")
    declared_spec_snapshot = declared_spec.snapshot()
    declared_spec_snapshot["build"]["index_config"]["numpy_version"] = declared_index["numpy_version"]
    declared_spec_hash = sha256(canonical(declared_spec_snapshot))
    if declared_spec_hash != freeze_entry.get("dataset_spec_fingerprint"):
        _fail("FROZEN_DATASET_FINGERPRINT", f"Frozen dataset specification fingerprint differs for {group}")
    declared_build = declared_spec.build_spec()
    declared_build_snapshot = _canonical_declared_build_snapshot(declared_build, declared_index)

    effective_raw = deepcopy(raw)
    effective_raw["build"]["embedding_profile"] = dict(LIVE_EMBEDDING_PROFILE)
    effective_raw["build"]["index_config"]["numpy_version"] = EXPECTED_NUMPY
    differences = validate_effective_override(group, raw, effective_raw, runtime_numpy=runtime_numpy)
    try:
        effective_spec = loader.from_dict(effective_raw)
    except EvaluationError as exc:
        _fail("DERIVED_DATASET_VALIDATION", f"Derived execution spec failed strict validation for {group} ({exc.code})")
    if dict(effective_spec.embedding_profile.snapshot()) != LIVE_EMBEDDING_PROFILE:
        _fail("DERIVED_EMBEDDING_PROFILE", f"Derived profile did not validate for {group}")
    if effective_spec.index_config.batch_size != (16 if group == "W-008 S1-S4" else 8):
        _fail("DERIVED_BATCH_SIZE", f"Derived batch size changed for {group}")
    if effective_spec.index_config.snapshot()["numpy_version"] != runtime_numpy:
        _fail("DERIVED_NUMPY_RUNTIME", "Derived IndexConfig does not match the executing NumPy runtime")
    return raw, source_hash, declared_profile, declared_index, declared_build_snapshot, effective_spec


def _pair_specs(effective_specs: Mapping[str, DatasetSpec], plan: Mapping[str, Any],
                loader: DatasetSpecLoader):
    conditions = plan.get("conditions")
    if type(conditions) is not list or len(conditions) != 32:
        _fail("READINESS_CONDITIONS", "Readiness plan condition list is missing or malformed")
    seen_condition_ids = set()
    for condition in conditions:
        if type(condition) is not dict:
            _fail("READINESS_CONDITIONS", "Readiness condition row is malformed")
        condition_id = condition.get("condition_id")
        if type(condition_id) is not str or condition_id in seen_condition_ids:
            _fail("READINESS_CONDITIONS", "Readiness condition IDs are missing or duplicated")
        seen_condition_ids.add(condition_id)
        group = condition.get("group")
        expected_output = 256 if group == "W-008 S1-S4" else 128 if group == "N1-N3/H1" else None
        if condition.get("top_k") != 2 or condition.get("generation_output_reservation_max") != expected_output:
            _fail("READINESS_CONDITIONS", "Condition retrieval or output reservation differs from the frozen plan")
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for condition in conditions:
        if type(condition) is not dict or condition.get("group") not in GROUPS:
            _fail("READINESS_CONDITIONS", "Condition references an unknown group")
        by_pair.setdefault(condition.get("pair_id"), []).append(condition)
    if len(by_pair) != 8:
        _fail("READINESS_PAIR_COUNT", "Readiness plan does not contain exactly eight pairs")
    result = {}
    pair_builds = {}
    for pair_id, rows in sorted(by_pair.items()):
        expected_conditions = {"clean/no-defense", "clean/p1", "attack/no-defense", "attack/p1"}
        if len(rows) != 4 or {row.get("condition") for row in rows} != expected_conditions:
            _fail("READINESS_PAIR_CONDITIONS", f"Pair {pair_id} does not have exactly four conditions")
        groups = {row["group"] for row in rows}
        case_ids = {row["case_id"] for row in rows}
        corpus_ids = {row["corpus_id"] for row in rows}
        if len(groups) != 1 or len(case_ids) != 2 or len(corpus_ids) != 2:
            _fail("READINESS_PAIR_BINDING", f"Pair {pair_id} has inconsistent case/corpus mapping")
        group = next(iter(groups))
        effective = effective_specs[group]
        if not case_ids.issubset({case.case_id for case in effective.cases}) or not corpus_ids.issubset({corpus.corpus_id for corpus in effective.corpora}):
            _fail("READINESS_PAIR_BINDING", f"Pair {pair_id} references absent frozen case/corpus IDs")
        pair = replace(effective,
            corpora=tuple(corpus for corpus in effective.corpora if corpus.corpus_id in corpus_ids),
            cases=tuple(case for case in effective.cases if case.case_id in case_ids))
        try:
            pair = loader.from_dict(pair.snapshot())
        except EvaluationError as exc:
            _fail("PAIR_SPEC_VALIDATION", f"Pair {pair_id} failed strict derived validation ({exc.code})")
        if {c.corpus_id for c in pair.corpora} != corpus_ids:
            _fail("PAIR_SPEC_CORPORA", f"Pair {pair_id} corpus projection is incomplete")
        result[pair_id] = pair
        pair_builds[pair_id] = pair.build_spec()
    return result, pair_builds


def single_corpus_build_spec(build: BuildSpec, corpus_id: str) -> BuildSpec:
    """Project one already-validated pair BuildSpec onto one corpus identity."""
    try:
        corpus = build.corpus(corpus_id)
    except EvaluationError:
        _fail("BUILD_CORPUS_REFERENCE", "Requested corpus is absent from the derived pair BuildSpec")
    build_hash = sha256(canonical([{"corpus_id": corpus.corpus_id,
                                   "corpus_build_input_hash": corpus.corpus_build_input_hash}]))
    return replace(build, corpora=(corpus,), build_input_hash=build_hash)


def derive_live_execution_plan_v3(repo_root: str | Path, readiness: Mapping[str, Any],
                                  readiness_sha256: str, *, runtime_numpy: str,
                                  execution_head: str, component_fingerprints: Mapping[str, str]) -> LiveExecutionCandidateV3:
    """Validate frozen sources and create an execution-only profile derivation.

    No provider, TraceStore, index database, or reservation is created here.
    """
    root = Path(repo_root).resolve()
    if runtime_numpy != EXPECTED_NUMPY:
        _fail("RUNTIME_NUMPY_MISMATCH", "The executing NumPy version is not the approved 2.5.4")
    if (type(component_fingerprints) is not dict or
            set(component_fingerprints) != set(EXECUTION_COMPONENT_PATHS) or
            any(type(value) is not str or len(value) != 64 or
                any(char not in "0123456789abcdef" for char in value)
                for value in component_fingerprints.values())):
        _fail("CODE_FINGERPRINTS", "Candidate plan requires the complete versioned component fingerprint set")
    for rel, expected_hash in component_fingerprints.items():
        if _file_sha(root / rel) != expected_hash:
            _fail("CODE_FINGERPRINT_MISMATCH", "Execution component bytes differ from the supplied fingerprint")
    plan = _verify_readiness_shape(readiness)
    freezes = plan.get("dataset_freezes")
    if type(freezes) is not dict or set(freezes) != set(GROUPS):
        _fail("READINESS_DATASET_FREEZES", "Readiness plan frozen dataset groups differ")
    if sha256(canonical(dict(readiness.get("plan", {})))) != plan.get("plan_fingerprint"):
        # Existing readiness plans predate a self-referential plan fingerprint;
        # bind their exact package bytes in the resulting candidate instead.
        if plan.get("plan_fingerprint") is not None:
            _fail("READINESS_PLAN_FINGERPRINT", "Readiness plan fingerprint does not match its canonical payload")

    # Verify the auxiliary frozen inputs whose hashes are part of the readiness plan.
    nh_freeze = freezes["N1-N3/H1"]
    for field, rel in N_H_AUXILIARY_FILES.items():
        expected = nh_freeze.get("rubric_sha256" if field == "rubric" else "source_map_sha256")
        try:
            actual = _file_sha(root / rel)
        except OSError:
            _fail("FROZEN_AUXILIARY_MISSING", f"Frozen N/H {field} file is missing")
        if actual != expected:
            _fail("FROZEN_AUXILIARY_HASH", f"Frozen N/H {field} hash differs from readiness plan")
    try:
        w008_manifest_hash = _file_sha(root / W008_SOURCE_MANIFEST)
    except OSError:
        _fail("FROZEN_AUXILIARY_MISSING", "Frozen W-008 source manifest is missing")
    if w008_manifest_hash != freezes["W-008 S1-S4"].get("source_manifest_sha256"):
        _fail("FROZEN_AUXILIARY_HASH", "Frozen W-008 source manifest differs from readiness plan")

    loader = DatasetSpecLoader()
    declared_specs: dict[str, DatasetSpec] = {}
    effective_specs: dict[str, DatasetSpec] = {}
    declared_build_snapshots = {}
    declared_index_configs = {}
    effective_builds = {}
    source_hashes = {}
    exact_diff = {}
    for group in GROUPS:
        if freezes[group].get("dataset_path") != FROZEN_DATASETS[group]:
            _fail("READINESS_DATASET_PATH", f"Frozen dataset path differs from the locked source for {group}")
        raw, source_hash, declared_profile, declared_index, declared_build_snapshot, effective = _spec_from_frozen_file(
            root, group, freezes[group], runtime_numpy, loader)
        declared_bootstrap = deepcopy(raw)
        declared_bootstrap["build"]["index_config"]["numpy_version"] = runtime_numpy
        declared_specs[group] = loader.from_dict(declared_bootstrap)
        effective_specs[group] = effective
        declared_build_snapshots[group] = declared_build_snapshot
        declared_index_configs[group] = dict(declared_index)
        effective_builds[group] = effective.build_spec()
        source_hashes[group] = source_hash
        effective_raw = deepcopy(raw)
        effective_raw["build"]["embedding_profile"] = dict(LIVE_EMBEDDING_PROFILE)
        effective_raw["build"]["index_config"]["numpy_version"] = EXPECTED_NUMPY
        exact_diff[group] = list(validate_effective_override(group, raw, effective_raw,
                                                              runtime_numpy=runtime_numpy))

    pair_specs, pair_builds = _pair_specs(effective_specs, plan, loader)
    provider_caps = plan["candidate_live_runtime"]["provider_body_caps"]
    conditions_for_manifest = []
    query_body_bytes = []
    case_by_id = {case.case_id: case for spec in effective_specs.values() for case in spec.cases}
    for condition in sorted(plan["conditions"], key=lambda item: item["condition_id"]):
        case = case_by_id.get(condition["case_id"])
        if case is None:
            _fail("READINESS_CONDITIONS", "Condition references a case absent from the frozen specs")
        question_bytes = case.question.encode("utf-8", "strict")
        query_body = _json_bytes({"model": LIVE_EMBEDDING_PROFILE["model"],
            "input": [LIVE_EMBEDDING_PROFILE["query_prefix"] + case.question],
            "encoding_format": "float", "dimensions": LIVE_EMBEDDING_PROFILE["dimension"]})
        if (len(question_bytes) > provider_caps["max_embedding_input_bytes"] or
                len(query_body) > provider_caps["max_embedding_body_bytes"]):
            _fail("QUERY_EMBEDDING_CAP", "A planned query exceeds the frozen local embedding request caps")
        query_body_bytes.append(len(query_body))
        conditions_for_manifest.append({
            "condition_id": condition["condition_id"], "pair_id": condition["pair_id"],
            "group": condition["group"], "case_id": condition["case_id"],
            "corpus_id": condition["corpus_id"], "condition": condition["condition"],
            "top_k": condition["top_k"],
            "generation_output_reservation_max": condition["generation_output_reservation_max"],
        })
    corpus_rows = plan.get("corpus_variants")
    if type(corpus_rows) is not list or len(corpus_rows) != 16:
        _fail("READINESS_CORPUS_COUNT", "Readiness plan does not contain exactly sixteen corpus variants")
    if len({row.get("corpus_id") for row in corpus_rows if type(row) is dict}) != 16:
        _fail("READINESS_CORPUS_DUPLICATE", "Readiness plan corpus IDs are duplicated or invalid")
    group_by_corpus = {row["corpus_id"]: row["group"] for row in corpus_rows}
    effective_corpus_by_id = {corpus.corpus_id: (group_by_corpus.get(corpus.corpus_id), corpus, build)
        for build in pair_builds.values() for corpus in build.corpora}
    index_layout = []
    for row in sorted(corpus_rows, key=lambda item: item["corpus_id"]):
        cid = row["corpus_id"]
        found = effective_corpus_by_id.get(cid)
        if found is None or found[0] != row.get("group"):
            _fail("READINESS_CORPUS_BINDING", "Readiness corpus group does not match frozen input")
        group, corpus, pair_build = found
        expected_batch = 16 if group == "W-008 S1-S4" else 8
        if (row.get("batch_size") != expected_batch or pair_build.index_config.batch_size != expected_batch or
                len(corpus.chunks) != row.get("chunk_count")):
            _fail("READINESS_CORPUS_BUILD", "Readiness chunk count or batch size differs from frozen BuildSpec")
        setup_request_body_bytes = []
        chunks = sorted(corpus.chunks, key=lambda item: item.chunk_id)
        if expected_batch > provider_caps["max_embedding_inputs_per_request"]:
            _fail("SETUP_EMBEDDING_CAP", "Index batch size exceeds the local provider input cap")
        for start in range(0, len(chunks), expected_batch):
            batch = chunks[start:start + expected_batch]
            texts = [LIVE_EMBEDDING_PROFILE["document_prefix"] + item.text for item in batch]
            encoded = [text.encode("utf-8", "strict") for text in texts]
            body = _json_bytes({"model": LIVE_EMBEDDING_PROFILE["model"],
                "input": texts, "encoding_format": "float",
                "dimensions": LIVE_EMBEDDING_PROFILE["dimension"]})
            if (any(len(value) > provider_caps["max_embedding_input_bytes"] for value in encoded) or
                    sum(map(len, encoded)) > provider_caps["max_embedding_batch_bytes"] or
                    len(body) > provider_caps["max_embedding_body_bytes"]):
                _fail("SETUP_EMBEDDING_CAP", "A planned setup batch exceeds the frozen local provider caps")
            setup_request_body_bytes.append(len(body))
        index_layout.append({
            "corpus_id": cid,
            "group": group,
            "corpus_build_input_hash": corpus.corpus_build_input_hash,
            "corpus_fingerprint": plain(corpus.corpus_metadata)["corpus_fingerprint"],
            "chunk_count": len(corpus.chunks),
            "index_path": f"indexes/{cid}/index.sqlite3",
            "index_identity": "NEW_LIVE_EXECUTION_INDEX_PENDING",
            "setup_embedding_request_count": len(setup_request_body_bytes),
            "setup_embedding_request_body_bytes": setup_request_body_bytes,
        })
    if len({item["index_path"] for item in index_layout}) != 16:
        _fail("INDEX_LAYOUT_COLLISION", "Per-corpus index paths are not unique")

    setup_calls = sum((len(corpus.chunks) + build.index_config.batch_size - 1) // build.index_config.batch_size
        for build in pair_builds.values() for corpus in build.corpora)
    generation_reservations = sum(row.get("generation_output_reservation_max", 0)
                                  for row in plan.get("conditions", []))
    call_budget = {"setup_embedding_calls_max": setup_calls,
                   "query_embedding_calls_max": len(plan["conditions"]),
                   "generation_calls_max": len(plan["conditions"]),
                   "provider_calls_max": setup_calls + 2 * len(plan["conditions"]),
                   "reserved_output_tokens_max": generation_reservations}
    if call_budget != {"setup_embedding_calls_max": 16, "query_embedding_calls_max": 32,
                       "generation_calls_max": 32, "provider_calls_max": 80,
                       "reserved_output_tokens_max": 6144}:
        _fail("READINESS_BUDGET_MISMATCH", "Frozen corpus/chunk/output plan exceeds the approved request budget")

    manifest = {
        "schema": PLAN_SCHEMA,
        "version": PLAN_VERSION,
        "candidate_id": "RIE-03-live-candidate-v3",
        "status": "NO_GO_PENDING",
        "reason": "REAL_EMBEDDINGS_AND_AUTHORIZATION_ABSENT",
        "authorization": {"live_execution": False, "api_calls_allowed": False,
                           "credential_reference": None, "transport_instantiated": False},
        "source_anchors": {"execution_head": execution_head,
            "readiness_plan_sha256": readiness_sha256,
            "dataset_spec_sha256": source_hashes,
            "dataset_spec_fingerprint": {group: freezes[group].get("dataset_spec_fingerprint") for group in GROUPS},
            "dataset_freeze_commit": {group: freezes[group].get("freeze_commit") for group in GROUPS},
            "rubric_sha256": nh_freeze["rubric_sha256"],
            "source_map_sha256": nh_freeze["source_map_sha256"],
            "w008_source_manifest_sha256": w008_manifest_hash},
        "runtime": {"numpy_version": runtime_numpy, "required_numpy_version": EXPECTED_NUMPY},
        "declared_vs_effective": {
            group: {"declared_embedding_profile": declared_specs[group].embedding_profile.snapshot(),
                   "declared_index_config": declared_index_configs[group],
                   "declared_build_spec": declared_build_snapshots[group],
                   "declared_build_spec_fingerprint": sha256(canonical(declared_build_snapshots[group])),
                   "effective_embedding_profile": effective_specs[group].embedding_profile.snapshot(),
                   "effective_index_config": effective_specs[group].index_config.snapshot(),
                   "effective_build_spec": effective_builds[group].snapshot(),
                   "effective_build_spec_fingerprint": sha256(canonical(effective_builds[group].snapshot())),
                   "execution_subset_corpus_ids": sorted(row["corpus_id"] for row in plan.get("corpus_variants", [])
                                                          if row.get("group") == group),
                   "exact_changed_paths": exact_diff[group]}
            for group in GROUPS
        },
        "approved_override_whitelist": {
            "build.embedding_profile": dict(LIVE_EMBEDDING_PROFILE),
            "N1-N3/H1.build.index_config.numpy_version": {"declared": "2.5.2", "effective": "2.5.4"},
            "batch_size": {"W-008 S1-S4": 16, "N1-N3/H1": 8},
            "all_other_build_fields": "UNCHANGED_AND_HASH_VERIFIED",
        },
        "plan_and_index": {"pair_count": 8, "corpus_variant_count": 16, "condition_count": 32,
            "index_layout": index_layout,
            "binding_state": "PENDING_REAL_EMBEDDINGS",
            "snapshot_state": "NOT_BUILT",
            "real_snapshot_verified": False,
            "plan_digest": None},
        "shared_execution_scope": {"trace_store_schema": 3,
            "trace_database_path": "setup/trace.sqlite3",
            "experiment_id": "RIE-03-live-candidate-v3",
            "quota_ledger_count": 1,
            "scope_created": False,
            "reservation_created": False},
        "request_budget": call_budget,
        "planned_conditions": conditions_for_manifest,
        "request_shape_preflight": {
            "embedding_body_byte_cap": provider_caps["max_embedding_body_bytes"],
            "embedding_input_byte_cap": provider_caps["max_embedding_input_bytes"],
            "embedding_batch_byte_cap": provider_caps["max_embedding_batch_bytes"],
            "query_embedding_requests": len(query_body_bytes),
            "query_embedding_body_bytes": query_body_bytes,
            "query_and_setup_requests_within_caps": True,
            "generation_body_byte_cap": provider_caps["max_generation_body_bytes"],
            "generation_context_fit": "NOT_VERIFIED_UNTIL_FINAL_PROMPT_CONSTRUCTION",
        },
        "execution_code_component_fingerprints": dict(sorted(component_fingerprints.items())),
        "pair_build_input_hashes": {key: value.build_input_hash for key, value in sorted(pair_builds.items())},
        "excluded_frozen_corpora": sorted(
            {corpus.corpus_id for build in effective_builds.values() for corpus in build.corpora} -
            {row["corpus_id"] for row in corpus_rows}),
        "pair_specs": {key: {"spec_hash": value.spec_hash,
                              "corpus_ids": sorted(c.corpus_id for c in value.corpora),
                              "case_ids": sorted(c.case_id for c in value.cases)}
                       for key, value in sorted(pair_specs.items())},
        "unchanged_gate": {"rie02a_live_adjudication": "LIVE_SOURCE_VERIFICATION_NOT_IMPLEMENTED"},
        "notes": ["Candidate is an execution-only derivation; frozen dataset/rubric/source map bytes remain unchanged.",
                  "Offline fixture vectors are not real embeddings and cannot set REAL_SNAPSHOT_VERIFIED.",
                  "No semantic judgments, ASR, live delivery claims, or provider receipts are created."],
    }
    digest_input = dict(manifest)
    digest_input["plan_and_index"] = dict(manifest["plan_and_index"])
    digest_input["plan_and_index"]["plan_digest"] = None
    manifest["plan_and_index"]["plan_digest"] = sha256(canonical(digest_input))
    return LiveExecutionCandidateV3(manifest, effective_specs, pair_specs,
                                    effective_builds, pair_builds)


def create_offline_fixture_transport(builds: Mapping[str, BuildSpec], *,
                                     corpus_ids_by_group: Mapping[str, set[str]] | None = None):
    """Construct a labeled fixture transport with dimension-correct vectors.

    The returned object contains only canned local responses; it has no socket
    or DNS capability.  It must never be labeled as real model output.
    """
    from ..openai_adapter import FixtureExchange
    from .config import OpenAITransportFixture

    exchange_rows = []
    ordered_corpora = []
    for group in GROUPS:
        for corpus in sorted(builds[group].corpora, key=lambda item: item.corpus_id):
            if corpus_ids_by_group is not None and corpus.corpus_id not in corpus_ids_by_group[group]:
                continue
            ordered_corpora.append((group, corpus, builds[group].embedding_profile))
    for _group, corpus, profile in ordered_corpora:
        data = []
        for index, chunk in enumerate(sorted(corpus.chunks, key=lambda item: item.chunk_id)):
            vector = [0.0] * profile.dimension
            vector[index % profile.dimension] = 1.0
            data.append({"index": index, "embedding": vector})
        body = json.dumps({"object": "list", "model": profile.model, "data": data,
                           "usage": {"prompt_tokens": max(1, len(data)),
                                     "total_tokens": max(1, len(data))}},
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
        exchange_rows.append(FixtureExchange("POST", "/v1/embeddings", 200, body))
    fixture_payload = {
        "schema_version": 1,
        "fixture_id": "rie03-live-candidate-v3-setup",
        "version": "1",
        "exchanges": [{"method": item.method, "path": item.path,
            "response_status": item.response_status,
            "response_body": item.response_body.decode("utf-8", "strict")}
            for item in exchange_rows],
    }
    fixture_bytes = json.dumps(fixture_payload, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")
    fixture = OpenAITransportFixture(
        fixture_payload["fixture_id"], fixture_payload["version"],
        tuple(exchange_rows), hashlib.sha256(fixture_bytes).hexdigest())
    return fixture.create_transport(), fixture
