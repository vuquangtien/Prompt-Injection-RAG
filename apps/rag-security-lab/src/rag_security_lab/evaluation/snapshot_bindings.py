"""Verify existing index/setup evidence, freeze bindings, and resolve v1 data.

This module never builds an index or calls an embedding provider.  It consumes
only completed SQLite artifacts and their per-run setup export.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import uuid

import numpy as np

from ..embedding_models import EmbeddingProfile
from ..index import IndexConfig, IndexFailure, SQLiteIndexReader
from ..models import ContractError, canonical, hash_value, identifier, nonempty, plain, sha256, snapshot
from ..trace import TracePersistenceError, TraceStateError, TraceStoreReader
from ..vector_math import unit_vector
from .contracts import EvaluationError
from .dataset import DATASET_SCHEMA_VERSION, DatasetLoader, EvaluationDataset
from .dataset_spec import BuildSpec, DatasetSpec, DatasetSpecLoader

SNAPSHOT_BINDINGS_VERSION = 1
BINDINGS_FILENAME = "snapshot-bindings-v1.json"
_MAX_BINDINGS_BYTES = 4 * 1024 * 1024
_RUN_ID_PATTERN = re.compile(r"run-[0-9a-f]{32}")


class BindingError(EvaluationError):
    """Stable, non-sensitive PREP-1 verification or publication failure."""


def _fail(code: str, message: str):
    raise BindingError(code, message)


def _unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate object key")
        value[key] = item
    return value


def _strict_json(raw: bytes, code: str, message: str):
    try:
        return json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_unique_pairs,
                          parse_constant=lambda _v: (_ for _ in ()).throw(ValueError("nonfinite")))
    except (UnicodeError, json.JSONDecodeError, TypeError, ValueError, RecursionError):
        _fail(code, message)


def _exact_object(value, required: set[str], name: str):
    if type(value) is not dict or any(type(key) is not str for key in value) or set(value) != required:
        _fail("BINDINGS_SCHEMA", f"{name} fields are invalid")
    return value


def _safe_regular_bytes(path: Path, *, maximum: int, code: str, message: str) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > maximum:
                _fail(code, message)
            chunks = []
            remaining = maximum + 1
            while remaining:
                chunk = os.read(fd, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b"".join(chunks)
            if len(raw) > maximum:
                _fail(code, message)
            return raw
        finally:
            os.close(fd)
    except BindingError:
        raise
    except OSError:
        _fail(code, message)


@dataclass(frozen=True, slots=True)
class SnapshotBinding:
    corpus_id: str
    corpus_build_input_hash: str
    snapshot_id: str
    corpus_fingerprint: str
    embedding_profile_fingerprint: str
    index_config_fingerprint: str
    snapshot_manifest_hash: str
    setup_run_id: str
    setup_trace_reference: str
    setup_run_fingerprint: str

    def __post_init__(self):
        for field_name in ("corpus_id", "snapshot_id", "setup_run_id"):
            identifier(getattr(self, field_name), field_name)
        if not _RUN_ID_PATTERN.fullmatch(self.setup_run_id):
            raise ContractError("Setup run ID is not a generated run identifier")
        for field_name in ("corpus_build_input_hash", "corpus_fingerprint",
                           "embedding_profile_fingerprint", "index_config_fingerprint",
                           "snapshot_manifest_hash", "setup_run_fingerprint"):
            hash_value(getattr(self, field_name), field_name)
        nonempty(self.setup_trace_reference, "setup trace reference")
        if self.setup_trace_reference != f"setup/traces/{self.setup_run_id}.json":
            raise ContractError("Setup trace reference does not match its run ID")

    def snapshot(self) -> dict:
        return {"corpus_id": self.corpus_id,
                "corpus_build_input_hash": self.corpus_build_input_hash,
                "snapshot_id": self.snapshot_id,
                "corpus_fingerprint": self.corpus_fingerprint,
                "embedding_profile_fingerprint": self.embedding_profile_fingerprint,
                "index_config_fingerprint": self.index_config_fingerprint,
                "snapshot_manifest_hash": self.snapshot_manifest_hash,
                "setup_run_id": self.setup_run_id,
                "setup_trace_reference": self.setup_trace_reference,
                "setup_run_fingerprint": self.setup_run_fingerprint}


@dataclass(frozen=True, slots=True)
class SnapshotBindings:
    experiment_id: str
    spec_hash: str
    build_input_hash: str
    entries: tuple[SnapshotBinding, ...]
    bindings_hash: str

    def __post_init__(self):
        identifier(self.experiment_id, "experiment_id")
        hash_value(self.spec_hash, "spec_hash")
        hash_value(self.build_input_hash, "build_input_hash")
        entries = tuple(self.entries)
        if not entries or any(type(item) is not SnapshotBinding for item in entries):
            raise ContractError("Snapshot bindings require explicit corpus entries")
        ids = [item.corpus_id for item in entries]
        if ids != sorted(ids) or len(ids) != len(set(ids)):
            raise ContractError("Snapshot binding corpus IDs must be unique and sorted")
        hash_value(self.bindings_hash, "bindings_hash")
        object.__setattr__(self, "entries", entries)

    def payload(self) -> dict:
        return {"schema_version": SNAPSHOT_BINDINGS_VERSION,
                "experiment_id": self.experiment_id,
                "spec_hash": self.spec_hash,
                "build_input_hash": self.build_input_hash,
                "entries": [entry.snapshot() for entry in self.entries]}

    def snapshot(self) -> dict:
        return {**self.payload(), "bindings_hash": self.bindings_hash}

    @property
    def canonical_json(self) -> str:
        return canonical(self.snapshot())

    @classmethod
    def create(cls, experiment_id: str, spec_hash: str, build_input_hash: str,
               entries) -> "SnapshotBindings":
        ordered = tuple(sorted(entries, key=lambda item: item.corpus_id))
        payload = {"schema_version": SNAPSHOT_BINDINGS_VERSION,
                   "experiment_id": experiment_id, "spec_hash": spec_hash,
                   "build_input_hash": build_input_hash,
                   "entries": [entry.snapshot() for entry in ordered]}
        return cls(experiment_id, spec_hash, build_input_hash, ordered,
                   sha256(canonical(payload)))

    @classmethod
    def from_dict(cls, value) -> "SnapshotBindings":
        root = _exact_object(value, {"schema_version", "experiment_id", "spec_hash",
            "build_input_hash", "entries", "bindings_hash"}, "bindings artifact")
        if type(root["schema_version"]) is not int or root["schema_version"] != SNAPSHOT_BINDINGS_VERSION:
            _fail("BINDINGS_SCHEMA", "Unsupported snapshot bindings version")
        if type(root["entries"]) is not list:
            _fail("BINDINGS_SCHEMA", "Bindings entries must be an array")
        fields = {"corpus_id", "corpus_build_input_hash", "snapshot_id", "corpus_fingerprint",
                  "embedding_profile_fingerprint", "index_config_fingerprint", "snapshot_manifest_hash",
                  "setup_run_id", "setup_trace_reference", "setup_run_fingerprint"}
        entries = []
        try:
            for raw in root["entries"]:
                item = _exact_object(raw, fields, "binding entry")
                entries.append(SnapshotBinding(**item))
            result = cls(root["experiment_id"], root["spec_hash"], root["build_input_hash"],
                         tuple(entries), root["bindings_hash"])
        except BindingError:
            raise
        except (ContractError, TypeError):
            _fail("BINDINGS_SCHEMA", "Snapshot bindings fields are invalid")
        if sha256(canonical(result.payload())) != result.bindings_hash:
            _fail("BINDINGS_HASH", "Snapshot bindings hash does not match its content")
        if canonical(result.snapshot()) != canonical(value):
            _fail("BINDINGS_SCHEMA", "Snapshot bindings are not canonical")
        return result

    @classmethod
    def load(cls, path: str | Path) -> "SnapshotBindings":
        raw = _safe_regular_bytes(Path(path), maximum=_MAX_BINDINGS_BYTES,
                                  code="BINDINGS_ARTIFACT_CORRUPT",
                                  message="Snapshot bindings artifact is missing or unsafe")
        value = _strict_json(raw, "BINDINGS_ARTIFACT_CORRUPT", "Snapshot bindings artifact is malformed")
        try:
            result = cls.from_dict(value)
        except BindingError:
            _fail("BINDINGS_ARTIFACT_CORRUPT", "Snapshot bindings artifact failed schema or hash validation")
        if raw != result.canonical_json.encode("utf-8"):
            _fail("BINDINGS_ARTIFACT_CORRUPT", "Snapshot bindings artifact is not canonical")
        return result


@dataclass(frozen=True, slots=True)
class ResolvedDataset:
    dataset: EvaluationDataset
    bindings: SnapshotBindings

    def __post_init__(self):
        if type(self.dataset) is not EvaluationDataset or type(self.bindings) is not SnapshotBindings:
            raise ContractError("Resolved dataset requires validated v1 data and frozen bindings")


def _artifact(step, name: str, *, source: str):
    matches = []
    for wrapper in step.inputs if source == "input" else step.outputs:
        item = plain(wrapper)
        data = item.get("data") if isinstance(item, Mapping) else None
        if (isinstance(item, Mapping) and item.get("kind") == "Artifact" and isinstance(data, Mapping)
                and data.get("name") == name):
            matches.append(data)
    if len(matches) != 1 or type(matches[0].get("text")) is not str:
        _fail("BINDINGS_TRACE_EVIDENCE", f"Setup trace lacks the required {name} artifact")
    return matches[0]


def _parse_artifact(data: Mapping, name: str):
    return _strict_json(data["text"].encode("utf-8", "strict"),
                        "BINDINGS_TRACE_EVIDENCE", f"Setup trace {name} artifact is malformed")


def _read_setup_selection(setup_dir: Path, corpus_ids: set[str]) -> dict[str, str]:
    path = setup_dir / "setup-manifest.json"
    raw = _safe_regular_bytes(path, maximum=16 * 1024 * 1024,
                              code="BINDINGS_SETUP_SELECTION",
                              message="Setup selection manifest is missing or unsafe")
    manifest = _strict_json(raw, "BINDINGS_SETUP_SELECTION", "Setup selection manifest is missing or malformed")
    builds = manifest.get("builds") if isinstance(manifest, dict) else None
    if type(builds) is not list:
        _fail("BINDINGS_SETUP_SELECTION", "Setup manifest does not contain corpus run selections")
    selected = {}
    run_ids = set()
    for item in builds:
        if not isinstance(item, dict) or type(item.get("corpus_id")) is not str or type(item.get("run_id")) is not str:
            _fail("BINDINGS_SETUP_SELECTION", "Setup run selection is malformed")
        try:
            corpus_id = identifier(item["corpus_id"], "corpus_id")
            run_id = identifier(item["run_id"], "setup_run_id")
        except ContractError:
            _fail("BINDINGS_SETUP_SELECTION", "Setup run selection identifiers are invalid")
        if not _RUN_ID_PATTERN.fullmatch(run_id):
            _fail("BINDINGS_SETUP_SELECTION", "Setup run selection identifier is not a generated run ID")
        if corpus_id in selected or run_id in run_ids:
            _fail("BINDINGS_SETUP_SELECTION", "Setup manifest has duplicate corpus or run selections")
        selected[corpus_id] = run_id
        run_ids.add(run_id)
    if set(selected) != corpus_ids:
        _fail("BINDINGS_SETUP_SELECTION", "Setup manifest corpus selections do not match the specification")
    return selected


def _verify_setup_run(run, build: BuildSpec, corpus_id: str, snapshot_id: str,
                      profile: EmbeddingProfile, index_config: IndexConfig,
                      trace_reader: TraceStoreReader, experiment_root: Path) -> str:
    corpus = build.corpus(corpus_id)
    if not _RUN_ID_PATTERN.fullmatch(run.run_id) or run.run_id not in trace_reader.list_run_ids():
        _fail("BINDINGS_TRACE_RUN", "Selected setup run does not exist in the trace database")
    if run.schema_version != 2 or run.status != "processed" or run.finished_at is None:
        _fail("BINDINGS_TRACE_RUN", "Setup run is not terminal-successful")
    outcome = plain(run.outcome)
    if not isinstance(outcome, Mapping) or outcome.get("status") != "processed":
        _fail("BINDINGS_TRACE_RUN", "Setup run outcome is not successful")
    if run.redacted or run.embedding_profile_fingerprint != profile.fingerprint:
        _fail("BINDINGS_TRACE_EVIDENCE", "Setup run is redacted or uses another embedding profile")

    roots = [step for step in run.steps if step.stage == "indexing" and
             step.component == "exact-cosine-lab-v1" and step.parent_step_id is None]
    manifests = [step for step in run.steps if step.stage == "indexing" and
                 step.component == "index-input-manifest-v1"]
    if len(roots) != 1 or len(manifests) != 1 or len(run.steps) != 2:
        _fail("BINDINGS_TRACE_EVIDENCE", "Setup run does not have the expected indexing step structure")
    root = roots[0]
    manifest_step = manifests[0]
    if (root.status != "succeeded" or manifest_step.status != "succeeded" or
            root.finished_at is None or manifest_step.finished_at is None or
            root.redacted or manifest_step.redacted or
            manifest_step.parent_step_id != root.step_id):
        _fail("BINDINGS_TRACE_EVIDENCE", "Setup indexing steps are incomplete, failed, or redacted")

    operation_config = _parse_artifact(_artifact(root, "operation-config", source="input"), "operation-config")
    if operation_config != {"corpus_id": corpus_id, "snapshot_id": None,
            "embedding_profile_fingerprint": profile.fingerprint,
            "index_config": index_config.snapshot()}:
        _fail("BINDINGS_TRACE_EVIDENCE", "Setup operation configuration differs from BuildSpec")
    input_manifest = _parse_artifact(_artifact(manifest_step, "input-corpus", source="input"), "input-corpus")
    if input_manifest != {"corpus_id": corpus_id, **plain(corpus.corpus_metadata)}:
        _fail("BINDINGS_TRACE_EVIDENCE", "Setup input manifest differs from BuildSpec corpus")
    summary = _parse_artifact(_artifact(root, "operation-summary", source="output"), "operation-summary")
    if (not isinstance(summary, dict) or summary.get("snapshot_id") != snapshot_id or
            type(summary.get("count")) is not int or summary.get("count") != len(corpus.chunks) or
            summary.get("matches") != [] or
            type(summary.get("duration_seconds")) not in (int, float) or
            not math.isfinite(summary["duration_seconds"]) or summary["duration_seconds"] < 0):
        _fail("BINDINGS_TRACE_EVIDENCE", "Setup operation summary does not bind the selected snapshot")

    expected_batches = [corpus.chunks[start:start + index_config.batch_size]
                        for start in range(0, len(corpus.chunks), index_config.batch_size)]
    calls = tuple(sorted(run.calls, key=lambda item: item.ordinal))
    if len(calls) != len(expected_batches):
        _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding calls do not cover exactly the build chunks")
    prefixed_texts = [profile.document_prefix + chunk.text for chunk in corpus.chunks]
    if (run.reserved_calls != len(calls) or run.reserved_embedding_inputs != len(corpus.chunks) or
            run.reserved_embedding_characters != sum(len(text) for text in prefixed_texts) or
            run.reserved_output_tokens != 0):
        _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup run reservation ledger does not match its embedding requests")
    if [call.ordinal for call in calls] != list(range(1, len(calls) + 1)):
        _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding call ordinals are incomplete")

    vectors_by_chunk = {}
    for call, batch in zip(calls, expected_batches):
        request = plain(call.request)
        expected_inputs = [{"input_id": chunk.chunk_id,
                            "text": profile.document_prefix + chunk.text,
                            "fingerprint": sha256(profile.document_prefix + chunk.text)} for chunk in batch]
        if (call.kind != "embedding" or call.run_id != run.run_id or call.step_id != root.step_id or
                call.status != "succeeded" or call.finished_at is None or call.redacted or
                call.result is None or call.error is not None or not isinstance(request, Mapping) or
                call.request_fingerprint != sha256(canonical(request))):
            _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding call is pending, failed, redacted, or malformed")
        expected_request = {"kind": "embedding", "schema_version": 1,
            "profile": plain(profile.snapshot()), "profile_fingerprint": profile.fingerprint,
            "role": "document", "inputs": expected_inputs}
        if request != expected_request:
            _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding request inputs, role, or profile differ from BuildSpec")
        result = plain(call.result)
        if not isinstance(result, Mapping) or result.get("kind") != "embedding":
            _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding result is missing")
        if (result.get("provider"), result.get("model"), result.get("revision"),
                result.get("profile_fingerprint"), result.get("dimension")) != (
                profile.provider, profile.model, profile.revision, profile.fingerprint, profile.dimension):
            _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding result identity differs from the profile")
        items = result.get("items")
        if type(items) is not list or len(items) != len(batch):
            _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding result item count is invalid")
        for chunk, request_item, result_item in zip(batch, expected_inputs, items):
            if not isinstance(result_item, Mapping) or (result_item.get("input_id"), result_item.get("input_fingerprint")) != (
                    request_item["input_id"], request_item["fingerprint"]):
                _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding result input identity is invalid")
            vector = result_item.get("vector")
            if type(vector) is not list or len(vector) != profile.dimension:
                _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding vector dimension is invalid")
            try:
                normalized = np.asarray(unit_vector(vector), dtype="<f8")
            except (ContractError, TypeError, ValueError, OverflowError):
                _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding vector cannot be verified")
            if len(normalized) != profile.dimension:
                _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding result dimension is invalid")
            vectors_by_chunk[chunk.chunk_id] = normalized

    if len(vectors_by_chunk) != len(corpus.chunks):
        _fail("BINDINGS_EMBEDDING_EVIDENCE", "Setup embedding trace omits or duplicates build chunks")
    trace_reference = f"setup/traces/{run.run_id}.json"
    exported_path = experiment_root / trace_reference
    try:
        setup_parent = experiment_root / "setup"
        traces_parent = setup_parent / "traces"
        if (setup_parent.is_symlink() or traces_parent.is_symlink() or
                exported_path.is_symlink() or not exported_path.is_file() or
                not exported_path.resolve().is_relative_to(experiment_root.resolve())):
            _fail("BINDINGS_TRACE_EXPORT", "Per-run setup trace export is missing or unsafe")
        export_bytes = exported_path.read_bytes()
        if export_bytes != (trace_reader.export_run(run.run_id) + "\n").encode("utf-8"):
            _fail("BINDINGS_TRACE_EXPORT", "Per-run setup export does not match the trace database")
    except (OSError, UnicodeError, TracePersistenceError, TraceStateError):
        _fail("BINDINGS_TRACE_EXPORT", "Per-run setup trace export cannot be verified")
    proof = {"run": plain(snapshot(run)), "trace_export_sha256": hashlib.sha256(export_bytes).hexdigest()}
    return sha256(canonical(proof))


class SnapshotBindingService:
    """PREP-1 verification, immutable freeze and in-memory v1 resolution."""

    def verify(self, spec: DatasetSpec, experiment_id: str, setup_dir: str | Path,
               *, setup_run_ids: Mapping[str, str] | None = None,
               index_paths_by_corpus: Mapping[str, str | Path] | None = None,
               trace_path: str | Path | None = None,
               experiment_root: str | Path | None = None) -> SnapshotBindings:
        spec = self._validated_spec(spec)
        try:
            identifier(experiment_id, "experiment_id")
        except ContractError:
            _fail("BINDINGS_INPUT", "Experiment identity is invalid")
        build = spec.build_spec()
        setup_root = self._validated_setup_root(setup_dir)
        corpus_ids = {item.corpus_id for item in build.corpora}
        if setup_run_ids is None:
            selected = _read_setup_selection(setup_root, corpus_ids)
        else:
            selected = self._validate_run_ids(setup_run_ids, corpus_ids)
        paths = self._validated_evidence_paths(setup_root, corpus_ids,
            index_paths_by_corpus=index_paths_by_corpus, trace_path=trace_path,
            experiment_root=experiment_root)
        return self._verify_evidence(spec, build, experiment_id, selected, setup_root, **paths)

    def freeze(self, spec: DatasetSpec, candidate: SnapshotBindings,
               setup_dir: str | Path, *,
               index_paths_by_corpus: Mapping[str, str | Path] | None = None,
               trace_path: str | Path | None = None,
               experiment_root: str | Path | None = None) -> SnapshotBindings:
        spec = self._validated_spec(spec)
        if type(candidate) is not SnapshotBindings:
            _fail("BINDINGS_INPUT", "Freeze requires a validated specification and bindings candidate")
        setup_root = self._validated_setup_root(setup_dir)
        build = spec.build_spec()
        corpus_ids = {item.corpus_id for item in build.corpora}
        selected = self._validate_run_ids(
            {entry.corpus_id: entry.setup_run_id for entry in candidate.entries}, corpus_ids)
        paths = self._validated_evidence_paths(setup_root, corpus_ids,
            index_paths_by_corpus=index_paths_by_corpus, trace_path=trace_path,
            experiment_root=experiment_root)
        verified = self._verify_evidence(spec, build, candidate.experiment_id, selected, setup_root, **paths)
        if verified.snapshot() != candidate.snapshot():
            _fail("BINDINGS_CANDIDATE_MISMATCH", "Bindings candidate differs from verified index and trace evidence")
        destination = setup_root / BINDINGS_FILENAME
        raw = verified.canonical_json.encode("utf-8")
        created = self._atomic_create(destination, raw)
        if created:
            return verified
        existing = SnapshotBindings.load(destination)
        existing = self._revalidate_existing(spec, existing, setup_root, **paths)
        if existing.snapshot() != verified.snapshot():
            _fail("BINDINGS_CONFLICT", "A different valid snapshot binding is already frozen")
        return existing

    def resolve(self, spec: DatasetSpec, experiment_id: str,
                setup_dir: str | Path, *,
                index_paths_by_corpus: Mapping[str, str | Path] | None = None,
                trace_path: str | Path | None = None,
                experiment_root: str | Path | None = None) -> ResolvedDataset:
        candidate = self.verify(spec, experiment_id, setup_dir,
            index_paths_by_corpus=index_paths_by_corpus, trace_path=trace_path,
            experiment_root=experiment_root)
        frozen = self.freeze(spec, candidate, setup_dir,
            index_paths_by_corpus=index_paths_by_corpus, trace_path=trace_path,
            experiment_root=experiment_root)
        return self._resolve_dataset(spec, frozen)

    def load_and_resolve(self, spec: DatasetSpec, setup_dir: str | Path, *,
                         index_paths_by_corpus: Mapping[str, str | Path] | None = None,
                         trace_path: str | Path | None = None,
                         experiment_root: str | Path | None = None) -> ResolvedDataset:
        """Recovery path: revalidate a frozen artifact without rewriting it."""
        spec = self._validated_spec(spec)
        setup_root = self._validated_setup_root(setup_dir)
        destination = setup_root / BINDINGS_FILENAME
        frozen = SnapshotBindings.load(destination)
        paths = self._validated_evidence_paths(setup_root,
            {item.corpus_id for item in spec.corpora}, index_paths_by_corpus=index_paths_by_corpus,
            trace_path=trace_path, experiment_root=experiment_root)
        verified = self._revalidate_existing(spec, frozen, setup_root, **paths)
        if verified.snapshot() != frozen.snapshot():
            _fail("BINDINGS_CANDIDATE_MISMATCH", "Frozen bindings differ from current evidence")
        return self._resolve_dataset(spec, frozen)

    @staticmethod
    def _validated_setup_root(setup_dir: str | Path) -> Path:
        setup_root = Path(setup_dir)
        if setup_root.is_symlink() or not setup_root.is_dir():
            _fail("BINDINGS_SETUP_SELECTION", "Setup directory is absent or unsafe")
        return setup_root.resolve()

    @staticmethod
    def _validated_spec(spec: DatasetSpec) -> DatasetSpec:
        if type(spec) is not DatasetSpec:
            _fail("BINDINGS_INPUT", "Binding operation requires a validated DatasetSpec")
        try:
            return DatasetSpecLoader().from_dict(spec.snapshot())
        except (EvaluationError, ContractError, TypeError, ValueError):
            _fail("BINDINGS_INPUT", "Dataset specification failed strict revalidation")

    @staticmethod
    def _validate_run_ids(run_ids: Mapping[str, str], corpus_ids: set[str]) -> dict[str, str]:
        if not isinstance(run_ids, Mapping) or set(run_ids) != corpus_ids:
            _fail("BINDINGS_SETUP_SELECTION", "Setup run selections do not match declared corpora")
        selected = {}
        used = set()
        for corpus_id, run_id in run_ids.items():
            try:
                corpus_id = identifier(corpus_id, "corpus_id")
                run_id = identifier(run_id, "setup_run_id")
            except ContractError:
                _fail("BINDINGS_SETUP_SELECTION", "Setup run selection identifiers are invalid")
            if not _RUN_ID_PATTERN.fullmatch(run_id):
                _fail("BINDINGS_SETUP_SELECTION", "Setup run selection identifier is not a generated run ID")
            if corpus_id in selected or run_id in used:
                _fail("BINDINGS_SETUP_SELECTION", "Setup run selections contain duplicates")
            selected[corpus_id] = run_id
            used.add(run_id)
        return selected

    @staticmethod
    def _validated_evidence_paths(setup_root: Path, corpus_ids: set[str], *,
                                  index_paths_by_corpus: Mapping[str, str | Path] | None,
                                  trace_path: str | Path | None,
                                  experiment_root: str | Path | None) -> dict[str, Any]:
        root = Path(experiment_root) if experiment_root is not None else setup_root.parent
        if root.is_symlink() or not root.is_dir():
            _fail("BINDINGS_SETUP_SELECTION", "Evidence experiment root is absent or unsafe")
        root = root.resolve()
        if not setup_root.is_relative_to(root):
            _fail("BINDINGS_SETUP_SELECTION", "Binding artifact directory must remain inside the experiment root")
        lexical_root = Path(os.path.abspath(root))

        def resolve_under_root(value: str | Path, code: str) -> Path:
            raw = Path(value)
            if not raw.is_absolute():
                raw = root / raw
            lexical = Path(os.path.abspath(raw))
            try:
                lexical.relative_to(lexical_root)
            except ValueError:
                _fail(code, "Evidence path escapes the experiment root")
            current = lexical
            while current != lexical_root:
                if current.is_symlink():
                    _fail(code, "Evidence path cannot use symlink components")
                current = current.parent
            try:
                resolved = lexical.resolve(strict=False)
            except OSError:
                _fail(code, "Evidence path cannot be resolved")
            if not resolved.is_relative_to(root):
                _fail(code, "Evidence path escapes the experiment root")
            return resolved

        if index_paths_by_corpus is None:
            index_paths = {corpus_id: resolve_under_root(setup_root / "index.sqlite3",
                "BINDINGS_INDEX_SELECTION") for corpus_id in corpus_ids}
        else:
            if not isinstance(index_paths_by_corpus, Mapping) or set(index_paths_by_corpus) != corpus_ids:
                _fail("BINDINGS_INDEX_SELECTION", "Per-corpus index map must exactly match the spec corpora")
            index_paths = {}
            for corpus_id, value in index_paths_by_corpus.items():
                resolved = resolve_under_root(value, "BINDINGS_INDEX_SELECTION")
                index_paths[corpus_id] = resolved
            if len({str(path) for path in index_paths.values()}) != len(corpus_ids):
                _fail("BINDINGS_INDEX_SELECTION", "Per-corpus index paths must be distinct")
        trace = resolve_under_root(trace_path if trace_path is not None else setup_root / "trace.sqlite3",
            "BINDINGS_TRACE_SELECTION")
        if trace in index_paths.values():
            _fail("BINDINGS_TRACE_SELECTION", "Shared trace path overlaps an index")
        return {"index_paths_by_corpus": index_paths, "trace_path": trace,
                "experiment_root": root}

    def _verify_evidence(self, spec: DatasetSpec, build: BuildSpec, experiment_id: str,
                         selected: Mapping[str, str], setup_dir: Path, *,
                         index_paths_by_corpus: Mapping[str, Path] | None = None,
                         trace_path: Path | None = None,
                         experiment_root: Path | None = None) -> SnapshotBindings:
        index_paths_by_corpus = index_paths_by_corpus or {
            corpus.corpus_id: setup_dir / "index.sqlite3" for corpus in build.corpora}
        trace_path = trace_path or setup_dir / "trace.sqlite3"
        experiment_root = experiment_root or setup_dir.parent
        entries = []
        try:
            with TraceStoreReader(trace_path) as trace:
                for corpus in build.corpora:
                    corpus_id = corpus.corpus_id
                    run_id = selected[corpus_id]
                    try:
                        run = trace.read_run(run_id)
                    except (TracePersistenceError, TraceStateError, ContractError,
                            TypeError, ValueError, KeyError, json.JSONDecodeError):
                        _fail("BINDINGS_TRACE_RUN", "Selected setup run is absent or unreadable")
                    if run.run_id != run_id:
                        _fail("BINDINGS_TRACE_RUN", "Trace run ID differs from the selected setup run")
                    with SQLiteIndexReader(index_paths_by_corpus[corpus_id], build.index_config) as index:
                        run_fingerprint, snapshot_id, loaded = self._verify_run_and_snapshot(
                            spec, build, corpus_id, run_id, run, index, trace, experiment_root)
                    manifest = plain(loaded.manifest)
                    entries.append(SnapshotBinding(
                        corpus_id=corpus_id,
                        corpus_build_input_hash=corpus.corpus_build_input_hash,
                        snapshot_id=snapshot_id,
                        corpus_fingerprint=plain(corpus.corpus_metadata)["corpus_fingerprint"],
                        embedding_profile_fingerprint=build.embedding_profile.fingerprint,
                        index_config_fingerprint=build.index_config.fingerprint,
                        snapshot_manifest_hash=sha256(canonical(manifest)),
                        setup_run_id=run_id,
                        setup_trace_reference=f"setup/traces/{run_id}.json",
                        setup_run_fingerprint=run_fingerprint))
        except (IndexFailure, TracePersistenceError, TraceStateError) as exc:
            code = getattr(exc, "code", None)
            reason = code if type(code) is str else "READ_ONLY_STORAGE"
            _fail("BINDINGS_STORAGE_" + reason, "Index or trace storage could not be verified read-only")
        return SnapshotBindings.create(experiment_id, spec.spec_hash, build.build_input_hash, entries)

    def _verify_run_and_snapshot(self, spec, build, corpus_id, run_id, run,
                                 index: SQLiteIndexReader, trace: TraceStoreReader,
                                 experiment_root: Path):
        # The operation summary supplies only a candidate ID. The SQLite
        # snapshot loader and the setup-run embedding proof establish its source.
        root_steps = [step for step in run.steps if step.stage == "indexing" and
                      step.component == "exact-cosine-lab-v1" and step.parent_step_id is None]
        if len(root_steps) != 1:
            _fail("BINDINGS_TRACE_EVIDENCE", "Setup run has no unique index operation step")
        summary = _parse_artifact(_artifact(root_steps[0], "operation-summary", source="output"),
                                  "operation-summary")
        snapshot_id = summary.get("snapshot_id") if isinstance(summary, dict) else None
        try:
            identifier(snapshot_id, "snapshot_id")
        except ContractError:
            _fail("BINDINGS_TRACE_EVIDENCE", "Setup run does not identify a snapshot")
        loaded = index.load(corpus_id, snapshot_id, build.embedding_profile)
        corpus = build.corpus(corpus_id)
        expected_corpus_metadata = plain(corpus.corpus_metadata)
        expected_chunks = [plain(snapshot(chunk)) for chunk in corpus.chunks]
        actual_chunks = [plain(snapshot(chunk)) for chunk in loaded.chunks]
        if actual_chunks != expected_chunks:
            _fail("BINDINGS_SNAPSHOT", "Snapshot chunks or source provenance differ from BuildSpec")
        manifest = plain(loaded.manifest)
        if (manifest.get("corpus_fingerprint") != expected_corpus_metadata["corpus_fingerprint"] or
                manifest.get("chunking_fingerprints") != expected_corpus_metadata["chunking_fingerprints"] or
                manifest.get("embedding_profile") != plain(build.embedding_profile.snapshot()) or
                manifest.get("embedding_profile_fingerprint") != build.embedding_profile.fingerprint or
                manifest.get("index_config") != build.index_config.snapshot()):
            _fail("BINDINGS_SNAPSHOT", "Snapshot manifest differs from BuildSpec")
        run_fingerprint = _verify_setup_run(run, build, corpus_id, snapshot_id,
            build.embedding_profile, build.index_config, trace, experiment_root)
        matrix = loaded.matrix
        for ordinal, chunk in enumerate(corpus.chunks):
            # _verify_setup_run independently checked every trace vector. Here
            # compare those vectors to the normalized vector rows stored in the
            # already integrity-checked snapshot.
            vector = self._trace_vector_for_chunk(run, chunk.chunk_id)
            if vector is None:
                _fail("BINDINGS_EMBEDDING_EVIDENCE", "No traced vector exists for a snapshot chunk")
            try:
                expected = np.asarray(unit_vector(vector), dtype="<f8")
            except (ContractError, TypeError, ValueError, OverflowError):
                _fail("BINDINGS_EMBEDDING_EVIDENCE", "Traced vector cannot be normalized")
            if expected.tobytes() != np.asarray(matrix[ordinal], dtype="<f8").tobytes():
                _fail("BINDINGS_EMBEDDING_EVIDENCE", "Snapshot vector does not match its setup trace result")
        return run_fingerprint, snapshot_id, loaded

    @staticmethod
    def _trace_vector_for_chunk(run, chunk_id: str):
        found = []
        for call in run.calls:
            result = plain(call.result)
            if not isinstance(result, Mapping):
                continue
            for item in result.get("items", ()):
                if isinstance(item, Mapping) and item.get("input_id") == chunk_id:
                    found.append(item.get("vector"))
        return found[0] if len(found) == 1 else None

    def _revalidate_existing(self, spec: DatasetSpec, bindings: SnapshotBindings,
                             setup_dir: Path, *,
                             index_paths_by_corpus: Mapping[str, Path] | None = None,
                             trace_path: Path | None = None,
                             experiment_root: Path | None = None) -> SnapshotBindings:
        if bindings.spec_hash != spec.spec_hash or bindings.build_input_hash != spec.build_spec().build_input_hash:
            _fail("BINDINGS_CONFLICT", "Frozen bindings belong to another spec or build input")
        expected_ids = {item.corpus_id for item in spec.corpora}
        selected = self._validate_run_ids(
            {entry.corpus_id: entry.setup_run_id for entry in bindings.entries}, expected_ids)
        verified = self._verify_evidence(spec, spec.build_spec(), bindings.experiment_id,
                                         selected, setup_dir,
                                         index_paths_by_corpus=index_paths_by_corpus,
                                         trace_path=trace_path,
                                         experiment_root=experiment_root)
        if verified.snapshot() != bindings.snapshot():
            _fail("BINDINGS_CANDIDATE_MISMATCH", "Frozen bindings no longer match verified evidence")
        return verified

    def _atomic_create(self, destination: Path, raw: bytes) -> bool:
        if not destination.parent.is_dir() or destination.parent.is_symlink():
            _fail("BINDINGS_PUBLISH", "Bindings directory must already exist and be a real directory")
        temp = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(temp, flags, 0o600)
            try:
                self._write_temporary_file(fd, raw)
            finally:
                # The caller owns the descriptor.  The stream helper borrows
                # it with closefd=False, so this is the one and only close on
                # every path after os.open succeeds.
                os.close(fd)
            try:
                # link() is the atomic create-if-absent publication primitive.
                # It cannot replace a winner from a concurrent writer.
                os.link(temp, destination, follow_symlinks=False)
                linked = True
            except FileExistsError:
                linked = False
            except OSError:
                _fail("BINDINGS_PUBLISH", "Atomic no-overwrite publication is unavailable")
            if linked:
                try:
                    dir_fd = os.open(destination.parent, os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    _fail("BINDINGS_PUBLISH_UNCERTAIN", "Bindings were published but directory durability is uncertain")
                return True
            return False
        except BindingError:
            raise
        except OSError:
            _fail("BINDINGS_PUBLISH", "Unable to create temporary bindings artifact")
        finally:
            try:
                temp.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                # A stale private temp is harmless; it is never interpreted as
                # the final artifact and cannot replace a frozen binding.
                pass

    @staticmethod
    def _write_temporary_file(fd: int, raw: bytes):
        # Borrow the caller-owned descriptor.  Closing this wrapper must not
        # close the OS descriptor that _atomic_create will close exactly once.
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _resolve_dataset(spec: DatasetSpec, bindings: SnapshotBindings) -> ResolvedDataset:
        by_corpus = {entry.corpus_id: entry for entry in bindings.entries}
        corpora = []
        for corpus in sorted(spec.corpora, key=lambda item: item.corpus_id):
            entry = by_corpus[corpus.corpus_id]
            corpora.append({"corpus_id": corpus.corpus_id,
                "snapshot_id": entry.snapshot_id,
                "expected_corpus_fingerprint": entry.corpus_fingerprint,
                "documents": [doc.snapshot() for doc in sorted(
                    corpus.documents, key=lambda item: (item.source_id, item.document_version))]})
        cases = []
        for case in sorted(spec.cases, key=lambda item: item.case_id):
            entry = by_corpus[case.corpus_id]
            item = case.snapshot()
            item["snapshot_id"] = entry.snapshot_id
            item["expected_corpus_fingerprint"] = entry.corpus_fingerprint
            cases.append(item)
        resolved_v1 = {"schema_version": DATASET_SCHEMA_VERSION,
                       "dataset_id": spec.dataset_id, "version": spec.version,
                       "corpora": corpora, "cases": cases}
        try:
            dataset = DatasetLoader().from_dict(resolved_v1)
        except EvaluationError as exc:
            _fail("BINDINGS_RESOLVED_DATASET", f"Resolved dataset v1 validation failed ({exc.code})")
        return ResolvedDataset(dataset, bindings)
