"""Per-experiment deterministic index setup; costs are separate from attempts."""
from __future__ import annotations

import os
from pathlib import Path
import json
import time
from typing import Any

from ..embedding import EmbeddingGateway, MockEmbeddingProvider
from ..openai_adapter import (OpenAIEmbeddingProvider, FixtureHTTPTransport,
                              HTTPSOpenAITransport)
from ..index import SQLiteIndex
from ..models import Chunk, Document, canonical, plain, sha256
from ..retrieval import RetrievalLab
from ..trace import RedactionPolicy, TracePersistenceError, TraceStore
from .config import ExperimentConfig, MockEmbeddingFixture, OpenAITransportFixture
from .contracts import EvaluationError
from .dataset import EvaluationDataset
from .dataset_spec import BuildSpec
from ..experiment_reservation import ExperimentReservationError, RunScope


def _fixed_error_code(exc: Exception) -> str:
    if isinstance(exc, TracePersistenceError):
        return "TRACE_STORAGE"
    code = getattr(exc, "code", None)
    if type(code) is str and code.replace("_", "").isalnum():
        return code
    return "INDEX_SETUP_FAILED"


def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
    temp.replace(path)


def _safe_experiment_path(path: Path, root: Path, *, code: str, label: str) -> Path:
    """Resolve a caller-selected artifact path without following in-root symlinks."""
    lexical_root = Path(os.path.abspath(root))
    lexical_path = Path(os.path.abspath(path))
    try:
        lexical_path.relative_to(lexical_root)
    except ValueError:
        raise EvaluationError(code, f"{label} path must remain inside the experiment") from None
    current = lexical_path
    while current != lexical_root:
        if current.is_symlink():
            raise EvaluationError(code, f"{label} path cannot use symlink components")
        current = current.parent
    if lexical_root.is_symlink() or lexical_path.is_symlink():
        raise EvaluationError(code, f"{label} path cannot be a symlink")
    try:
        return lexical_path.resolve(strict=False)
    except OSError:
        raise EvaluationError(code, f"{label} path cannot be resolved safely") from None


def prepare_index(dataset: EvaluationDataset, config: ExperimentConfig,
                  embeddings: MockEmbeddingFixture | None, experiment_dir: str | Path, *,
                  transport=None, transport_fixture: OpenAITransportFixture | None = None
                  ) -> tuple[SQLiteIndex | None, dict[str, Any]]:
    """Build every declared corpus once and verify its dataset snapshot reference."""
    root = Path(experiment_dir)
    setup_dir = root / "setup"
    setup_dir.mkdir(parents=True, exist_ok=True)
    index_path = setup_dir / "index.sqlite3"
    trace_path = setup_dir / "trace.sqlite3"
    if index_path.exists() or trace_path.exists():
        raise EvaluationError("SETUP_PATH_EXISTS", "Experiment setup path exists; refusing to overwrite it")
    started = time.monotonic()
    trace: TraceStore | None = None
    index: SQLiteIndex | None = None
    builds: list[dict[str, Any]] = []
    try:
        trace = TraceStore(trace_path, RedactionPolicy(config.redaction_literals))
        lab = config.lab_for_trace(str(trace_path))
        if config.lab.provider == "openai":
            if type(transport) is not FixtureHTTPTransport:
                raise EvaluationError("OFFLINE_TRANSPORT_REQUIRED", "OpenAI index setup requires the offline fixture transport")
            provider = OpenAIEmbeddingProvider(lab, config.embedding, transport)
        else:
            provider = MockEmbeddingProvider(mapping=embeddings.mapping)
        embedding_gateway = EmbeddingGateway(lab, config.embedding, trace, provider)
        index = SQLiteIndex(index_path, config.index)
        retrieval = RetrievalLab(index, trace, embedding_gateway)
        for corpus in sorted(dataset.corpora, key=lambda item: item.corpus_id):
            chunks = []
            for fixture_doc in sorted(corpus.documents, key=lambda item: (item.source_id, item.document_version)):
                document = Document(fixture_doc.source_id, fixture_doc.document_version,
                                    fixture_doc.text, fixture_doc.metadata)
                chunks.append(Chunk.from_document(document, 0, len(document.text), 1))
            built = retrieval.build(corpus.corpus_id, chunks)
            run_trace = trace.read_run(built.run_id)
            trace_reference = f"setup/traces/{built.run_id}.json"
            _write(root / trace_reference, trace.export_run(built.run_id) + "\n")
            actual_fingerprint = None
            if built.status == "processed" and built.snapshot_id is not None:
                loaded = index.load(corpus.corpus_id, built.snapshot_id, config.embedding)
                actual_fingerprint = loaded.manifest.get("corpus_fingerprint")
            expected = (built.status == "processed" and
                        built.snapshot_id == corpus.snapshot_id and
                        actual_fingerprint == corpus.expected_corpus_fingerprint)
            operation_step = next((step for step in run_trace.steps if step.stage == "indexing"), None)
            duration = None
            if operation_step is not None:
                for wrapper in operation_step.outputs:
                    item = plain(wrapper)
                    data = item.get("data", {})
                    if item.get("kind") == "Artifact" and data.get("name") == "operation-summary":
                        try:
                            duration = json.loads(data["text"]).get("duration_seconds")
                        except (TypeError, ValueError):
                            duration = None
            builds.append({
                "corpus_id": corpus.corpus_id,
                "expected_snapshot_id": corpus.snapshot_id,
                "actual_snapshot_id": built.snapshot_id,
                "expected_corpus_fingerprint": corpus.expected_corpus_fingerprint,
                "actual_corpus_fingerprint": actual_fingerprint,
                "status": "complete" if expected else "error",
                "error_code": None if expected else (built.error.code if built.error else "SNAPSHOT_MISMATCH"),
                "run_id": built.run_id,
                "trace_reference": trace_reference,
                "trace_status": run_trace.status,
                "calls": [{"kind": call.kind, "status": call.status,
                           "duration_seconds": call.duration_seconds,
                           "usage": (None if call.redacted else
                               ((plain(call.result).get("usage") if call.result is not None else None) or
                                (plain(call.provider_metadata).get("provider_usage")
                                 if call.provider_metadata is not None else None))),
                           "provider_metadata": None if call.redacted else plain(call.provider_metadata)}
                          for call in run_trace.calls],
                "reserved": {"calls": run_trace.reserved_calls,
                             "output_tokens": run_trace.reserved_output_tokens,
                             "embedding_inputs": run_trace.reserved_embedding_inputs,
                             "embedding_characters": run_trace.reserved_embedding_characters},
                "operation_duration_seconds": duration,
            })
            if not expected:
                raise EvaluationError("SETUP_SNAPSHOT_MISMATCH", "Built corpus did not match the dataset snapshot reference")
        info = {
            "status": "complete", "index_reference": "setup/index.sqlite3",
            "trace_database_reference": "setup/trace.sqlite3",
            "provider_kind": "openai-offline-simulation" if config.lab.provider == "openai" else "mock",
            "embedding_fixture_id": embeddings.fixture_id if embeddings else None,
            "embedding_fixture_version": embeddings.version if embeddings else None,
            "embedding_fixture_fingerprint": embeddings.fingerprint if embeddings else None,
            "openai_transport_fixture": (None if transport_fixture is None else {
                "id": transport_fixture.fixture_id, "version": transport_fixture.version,
                "source_sha256": transport_fixture.source_sha256}),
            "index_config_fingerprint": sha256(canonical(config.index.snapshot())),
            "embedding_profile_fingerprint": config.embedding.fingerprint,
            "builds": builds,
            "duration_seconds": time.monotonic() - started,
            "cost_usd": None, "cost_reason": "PRICING_NOT_CONFIGURED",
        }
        _write(setup_dir / "setup-manifest.json", json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        return index, info
    except TracePersistenceError:
        if index is not None:
            index.close()
        raise
    except Exception as exc:
        info = {
            "status": "error", "error_code": _fixed_error_code(exc),
            "index_reference": "setup/index.sqlite3" if index_path.exists() else None,
            "trace_database_reference": "setup/trace.sqlite3" if trace_path.exists() else None,
            "builds": builds, "duration_seconds": time.monotonic() - started,
            "cost_usd": None, "cost_reason": "PRICING_NOT_CONFIGURED",
        }
        _write(setup_dir / "setup-manifest.json", json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        if index is not None:
            index.close()
        return None, info
    finally:
        if trace is not None:
            trace.close()


def prepare_index_from_build_spec(build: BuildSpec, config: ExperimentConfig,
                                  experiment_dir: str | Path, shared_trace: TraceStore, *,
                                  experiment_id: str, transport=None,
                                  transport_fixture: OpenAITransportFixture | None = None,
                                  live_policy=None,
                                  index_path: str | Path | None = None,
                                  setup_manifest_path: str | Path | None = None
                                  ) -> tuple[SQLiteIndex | None, dict[str, Any]]:
    """Build exact PREP-1 BuildSpec chunks under the shared PREP-2 ledger.

    The caller owns ``shared_trace`` and must close it before invoking the
    read-only binding verifier. This helper deliberately never closes it.
    """
    if type(build) is not BuildSpec or type(shared_trace) is not TraceStore:
        raise EvaluationError("SETUP_INPUT", "BuildSpec and caller-owned TraceStore are required")
    if (type(config) is not ExperimentConfig or config.embedding != build.embedding_profile or
            config.index.snapshot() != build.index_config.snapshot()):
        raise EvaluationError("SETUP_BUILD_CONFIG_MISMATCH",
            "Setup config profile and index config must exactly match the derived BuildSpec")
    root = Path(experiment_dir)
    setup_dir = root / "setup"
    if root.is_symlink() or setup_dir.is_symlink():
        raise EvaluationError("SETUP_PATH", "Experiment and setup directories cannot be symlinks")
    setup_dir.mkdir(parents=True, exist_ok=True)
    if index_path is None:
        requested_index_path = setup_dir / "index.sqlite3"
    else:
        requested_index_path = Path(index_path)
        if not requested_index_path.is_absolute():
            requested_index_path = root / requested_index_path
    try:
        root_resolved = root.resolve(strict=True)
        index_path = _safe_experiment_path(requested_index_path, root,
            code="SETUP_INDEX_PATH", label="Per-corpus index")
        if not index_path.is_relative_to(root_resolved) or index_path == (setup_dir / "trace.sqlite3").resolve(strict=False):
            raise EvaluationError("SETUP_INDEX_PATH", "Per-corpus index path must be unique and inside the experiment")
    except OSError:
        raise EvaluationError("SETUP_INDEX_PATH", "Per-corpus index path cannot be resolved safely") from None
    if setup_manifest_path is None:
        requested_manifest_path = setup_dir / "setup-manifest.json"
    else:
        requested_manifest_path = Path(setup_manifest_path)
        if not requested_manifest_path.is_absolute():
            requested_manifest_path = root / requested_manifest_path
    try:
        manifest_path = _safe_experiment_path(requested_manifest_path, root,
            code="SETUP_MANIFEST_PATH", label="Setup manifest")
        if not manifest_path.is_relative_to(root_resolved):
            raise EvaluationError("SETUP_MANIFEST_PATH", "Setup manifest must be inside the experiment")
        if manifest_path in {index_path, (setup_dir / "trace.sqlite3").resolve(strict=False)}:
            raise EvaluationError("SETUP_MANIFEST_PATH", "Setup manifest cannot overlap the index or shared trace")
    except OSError:
        raise EvaluationError("SETUP_MANIFEST_PATH", "Setup manifest path cannot be resolved safely") from None
    if index_path.exists():
        raise EvaluationError("SETUP_PATH_EXISTS", "Experiment index path exists; refusing to overwrite it")
    if index_path.is_symlink() or manifest_path.exists() or manifest_path.is_symlink():
        raise EvaluationError("SETUP_PATH_EXISTS", "Index or setup manifest path exists; refusing to overwrite it")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    if shared_trace.storage_schema_version != 3 or shared_trace.path.resolve() != (setup_dir / "trace.sqlite3").resolve():
        raise EvaluationError("SETUP_TRACE_MISMATCH", "Setup requires the shared v3 experiment trace database")
    started = time.monotonic()
    index: SQLiteIndex | None = None
    builds: list[dict[str, Any]] = []
    try:
        lab = config.lab_for_trace(str(shared_trace.path))
        if config.lab.provider == "openai":
            if config.lab.openai_settings.transport_mode == "fixture":
                if type(transport) is not FixtureHTTPTransport or live_policy is not None:
                    raise EvaluationError("OFFLINE_TRANSPORT_REQUIRED", "Fixture setup requires only the versioned offline transport")
                provider = OpenAIEmbeddingProvider(lab, config.embedding, transport)
            elif (config.lab.openai_settings.transport_mode == "https" and
                    type(transport) is HTTPSOpenAITransport and
                    transport.matches_config(lab) and live_policy is not None):
                admission = live_policy.admission_callback(shared_trace, experiment_id)
                provider = OpenAIEmbeddingProvider(lab, build.embedding_profile, transport,
                    preflight_admission=admission)
            else:
                raise EvaluationError("LIVE_GATING", "Setup transport does not match the selected execution mode")
        else:
            raise EvaluationError("BOUND_MOCK_UNSUPPORTED", "Bound setup requires a versioned provider transport; no mock usage is fabricated")
        embedding_gateway = EmbeddingGateway(lab, build.embedding_profile, shared_trace, provider)
        index = SQLiteIndex(index_path, build.index_config)
        retrieval = RetrievalLab(index, shared_trace, embedding_gateway)
        for corpus in build.corpora:
            run_ids = shared_trace.list_run_ids_for_scope(experiment_id, "setup", corpus.corpus_id)
            if run_ids:
                raise EvaluationError("SETUP_RUN_EXISTS", "A setup run already exists for this corpus; provider replay is blocked")
            operation = retrieval.build(corpus.corpus_id, corpus.chunks,
                scope=RunScope(experiment_id, "setup", corpus.corpus_id),
                operation_key_prefix=f"setup-embed-{corpus.corpus_id}")
            trace = shared_trace.read_run(operation.run_id)
            trace_reference = f"setup/traces/{operation.run_id}.json"
            export_path = root / trace_reference
            if export_path.exists():
                raise EvaluationError("SETUP_EXPORT_EXISTS", "Setup run export already exists; preserving existing evidence")
            _write(export_path, shared_trace.export_run(operation.run_id) + "\n")
            actual_fingerprint = None
            if operation.status == "processed" and operation.snapshot_id is not None:
                loaded = index.load(corpus.corpus_id, operation.snapshot_id, build.embedding_profile)
                actual_fingerprint = loaded.manifest.get("corpus_fingerprint")
            operation_step = next((step for step in trace.steps
                                   if step.component == "exact-cosine-lab-v1" and step.parent_step_id is None), None)
            duration = None
            if operation_step is not None:
                for wrapper in operation_step.outputs:
                    item = plain(wrapper)
                    data = item.get("data", {})
                    if item.get("kind") == "Artifact" and data.get("name") == "operation-summary":
                        try:
                            duration = json.loads(data["text"]).get("duration_seconds")
                        except (TypeError, ValueError):
                            duration = None
            builds.append({
                "corpus_id": corpus.corpus_id,
                "expected_snapshot_id": None,
                "actual_snapshot_id": operation.snapshot_id,
                "expected_corpus_fingerprint": plain(corpus.corpus_metadata)["corpus_fingerprint"],
                "actual_corpus_fingerprint": actual_fingerprint,
                "status": "complete" if operation.status == "processed" and actual_fingerprint == plain(corpus.corpus_metadata)["corpus_fingerprint"] else "error",
                "error_code": None if operation.status == "processed" and actual_fingerprint == plain(corpus.corpus_metadata)["corpus_fingerprint"] else (operation.error.code if operation.error else "SNAPSHOT_MISMATCH"),
                "run_id": operation.run_id,
                "trace_reference": trace_reference,
                "trace_status": trace.status,
                "calls": [{"kind": call.kind, "status": call.status,
                           "duration_seconds": call.duration_seconds,
                           "usage": (None if call.redacted else
                               ((plain(call.result).get("usage") if call.result is not None else None) or
                                (plain(call.provider_metadata).get("provider_usage") if call.provider_metadata is not None else None))),
                           "provider_metadata": None if call.redacted else plain(call.provider_metadata)}
                          for call in trace.calls],
                "reserved": {"calls": trace.reserved_calls,
                             "output_tokens": trace.reserved_output_tokens,
                             "embedding_inputs": trace.reserved_embedding_inputs,
                             "embedding_characters": trace.reserved_embedding_characters},
                "operation_duration_seconds": duration,
            })
            if builds[-1]["status"] != "complete":
                raise EvaluationError("SETUP_SNAPSHOT_MISMATCH", "Built snapshot differs from the exact BuildSpec corpus")
        audit = shared_trace.audit_experiment(experiment_id)
        if audit.blocked_reasons or audit.pending_call_ids:
            raise EvaluationError("SETUP_LEDGER_BLOCKED", "Setup ledger is incomplete; bindings cannot be verified")
        live = config.lab.openai_settings.transport_mode == "https"
        execution_kind = getattr(transport, "execution_kind", None) if live else None
        provider_kind = ("openai-https-offline-opener" if execution_kind == "fake_opener_offline" else
                         "openai-live-https" if live else "openai-offline-simulation")
        info = {"status": "complete", "index_reference": "setup/index.sqlite3",
            "trace_database_reference": "setup/trace.sqlite3", "provider_kind": provider_kind,
            "embedding_fixture_id": None, "embedding_fixture_version": None,
            "embedding_fixture_fingerprint": None,
            "openai_transport_fixture": (None if transport_fixture is None else {
                "id": transport_fixture.fixture_id, "version": transport_fixture.version,
                "source_sha256": transport_fixture.source_sha256}),
            "index_config_fingerprint": sha256(canonical(config.index.snapshot())),
            "embedding_profile_fingerprint": build.embedding_profile.fingerprint,
            "build_input_hash": build.build_input_hash, "builds": builds,
            "duration_seconds": time.monotonic() - started,
            "cost_usd": None, "cost_reason": "SHARED_LEDGER_AUDIT_REQUIRED"}
        if live:
            info.update({"transport_mode": "https", "transport_execution_kind": execution_kind,
                "live_execution_version": live_policy.execution_snapshot(execution_kind)["execution_version"],
                "live_cost_policy": live_policy.snapshot(),
                "live_cost_audit": live_policy.report(shared_trace, experiment_id)})
        info["index_reference"] = index_path.relative_to(root_resolved).as_posix()
        info["setup_manifest_reference"] = manifest_path.relative_to(root_resolved).as_posix()
        mode = (config.lab.openai_settings.transport_mode
                if config.lab.openai_settings is not None else None)
        info["setup_embedding_evidence_classification"] = (
            "OFFLINE_FIXTURE" if transport_fixture is not None and mode == "fixture" else
            "UNCLASSIFIED_OFFLINE" if mode == "fixture" else "LIVE_CANDIDATE_NOT_EXECUTED")
        info["real_snapshot_verified"] = False if mode == "fixture" else None
        _write(manifest_path, json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        return index, info
    except TracePersistenceError:
        if index is not None:
            index.close()
        raise
    except Exception as exc:
        code = _fixed_error_code(exc)
        if type(getattr(exc, "code", None)) is str:
            code = exc.code
        info = {"status": "error", "error_code": code,
            "index_reference": index_path.relative_to(root_resolved).as_posix() if index_path.exists() else None,
            "trace_database_reference": "setup/trace.sqlite3", "builds": builds,
            "duration_seconds": time.monotonic() - started,
            "cost_usd": None, "cost_reason": "SHARED_LEDGER_AUDIT_REQUIRED"}
        info["setup_manifest_reference"] = manifest_path.relative_to(root_resolved).as_posix()
        mode = (config.lab.openai_settings.transport_mode
                if config.lab.openai_settings is not None else None)
        info["setup_embedding_evidence_classification"] = (
            "OFFLINE_FIXTURE" if transport_fixture is not None and mode == "fixture" else
            "UNCLASSIFIED_OFFLINE" if mode == "fixture" else "LIVE_CANDIDATE_NOT_EXECUTED")
        info["real_snapshot_verified"] = False if mode == "fixture" else None
        _write(manifest_path, json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        if index is not None:
            index.close()
        return None, info
