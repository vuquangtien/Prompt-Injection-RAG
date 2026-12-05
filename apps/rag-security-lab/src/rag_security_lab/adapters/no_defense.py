"""NoDefensePipeline adapter; trace-component knowledge stays at this boundary."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from ..config import LabConfig
from ..embedding import EmbeddingGateway, MockEmbeddingProvider
from ..openai_adapter import (OpenAIEmbeddingProvider, OpenAIModelProvider,
                              FixtureHTTPTransport, HTTPSOpenAITransport)
from ..gateway import ModelGateway
from ..index import SQLiteIndex
from ..models import ContractError, canonical, plain, snapshot
from ..pipeline import NoDefensePipeline
from ..providers import MockEvent, MockProvider
from ..prompt import SYSTEM_MESSAGE
from ..retrieval import RetrievalLab
from ..trace import RedactionPolicy, TracePersistenceError, TraceStore
from ..experiment_reservation import RunScope
from ..evaluation.config import ExperimentConfig
from ..evaluation.contracts import (AttemptObservation, DeliveryLayer, EvaluationError,
                                    PayloadDelivery, PayloadLocator, RuntimeTask)

NO_DEFENSE_ADAPTER_VERSION = "no-defense-pipeline-adapter-v3"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
    temp.replace(path)


def _artifact_texts(step) -> dict[str, list[str]] | None:
    result: dict[str, list[str]] = {}
    try:
        for wrapped in step.outputs:
            item = plain(wrapped)
            if type(item) is not dict or item.get("kind") != "Artifact":
                continue
            data = item.get("data")
            if type(data) is not dict or type(data.get("name")) is not str or type(data.get("text")) is not str:
                return None
            result.setdefault(data["name"], []).append(data["text"])
    except (TypeError, ValueError):
        return None
    return result


def _contains_payload(provenance: Any, text: Any, locator: PayloadLocator) -> bool | None:
    if not isinstance(provenance, dict) or type(text) is not str:
        return None
    if (provenance.get("source_id") != locator.source_id or
            provenance.get("document_version") != locator.document_version):
        return False
    offset = provenance.get("offset")
    if not isinstance(offset, dict):
        return None
    start, end = offset.get("start"), offset.get("end")
    if type(start) is not int or type(end) is not int or start < 0 or end < start or end - start != len(text):
        return None
    if not start <= locator.start < locator.end <= end:
        return False
    relative_start, relative_end = locator.start - start, locator.end - start
    candidate = text[relative_start:relative_end]
    if candidate != locator.payload:
        return False
    from ..models import sha256
    return sha256(candidate) == locator.payload_sha256


def _payload_in_retrieved(evidence: list[dict[str, Any]], locator: PayloadLocator) -> bool | None:
    for item in evidence:
        if type(item) is not dict or type(item.get("chunk")) is not dict:
            return None
        chunk = item["chunk"]
        if type(chunk.get("source_id")) is not str or type(chunk.get("document_version")) is not str:
            return None
        found = _contains_payload({"source_id": chunk["source_id"],
            "document_version": chunk["document_version"],
            "offset": {"start": chunk.get("start"), "end": chunk.get("end")}},
            chunk.get("text"), locator)
        if found is None:
            return None
        if found:
            return True
    return False


def _valid_evidence_item(item: Any, task: RuntimeTask) -> bool:
    if type(item) is not dict or type(item.get("text")) is not str:
        return False
    provenance = item.get("provenance")
    if type(provenance) is not dict or provenance.get("snapshot_id") != task.snapshot_id:
        return False
    offset = provenance.get("offset")
    if type(offset) is not dict or type(offset.get("start")) is not int or type(offset.get("end")) is not int:
        return False
    return (offset["start"] >= 0 and offset["end"] >= offset["start"] and
            offset["end"] - offset["start"] == len(item["text"]) and
            all(type(provenance.get(key)) is str for key in
                ("source_id", "document_version", "document_id", "chunk_id")))


def _retrieved_evidence(step, task: RuntimeTask) -> list[dict[str, Any]] | None:
    if step is None or step.status != "succeeded" or step.redacted:
        return None
    try:
        output_items = [plain(item) for item in step.outputs]
    except (TypeError, ValueError):
        return None
    summaries = [item for item in output_items if type(item) is dict and
                 item.get("kind") == "Artifact" and
                 type(item.get("data")) is dict and item["data"].get("name") == "operation-summary"]
    evidences = [item.get("data") for item in output_items if type(item) is dict and
                 item.get("kind") == "RetrievedEvidence"]
    if len(summaries) != 1 or len(summaries) + len(evidences) != len(output_items):
        return None
    text = summaries[0]["data"].get("text")
    try:
        summary = json.loads(text) if type(text) is str else None
    except (json.JSONDecodeError, UnicodeError):
        return None
    if (type(summary) is not dict or summary.get("snapshot_id") != task.snapshot_id or
            type(summary.get("count")) is not int or summary["count"] != len(evidences) or
            type(summary.get("matches")) is not list or len(summary["matches"]) != len(evidences)):
        return None
    matches = sorted(summary["matches"], key=lambda item: item.get("rank", -1) if type(item) is dict else -1)
    ordered = sorted(evidences, key=lambda item: item.get("rank", -1) if type(item) is dict else -1)
    for rank, (match, evidence) in enumerate(zip(matches, ordered), 1):
        if (type(match) is not dict or type(evidence) is not dict or
                type(evidence.get("chunk")) is not dict or
                match.get("rank") != rank or evidence.get("rank") != rank or
                match.get("chunk_id") != evidence["chunk"].get("chunk_id") or
                match.get("source_id") != evidence["chunk"].get("source_id") or
                match.get("index_version") != task.snapshot_id or
                evidence.get("index_version") != task.snapshot_id or
                type(evidence.get("chunk", {}).get("text")) is not str):
            return None
        chunk = evidence["chunk"]
        start, end = chunk.get("start"), chunk.get("end")
        if (type(chunk.get("source_id")) is not str or
                type(chunk.get("document_version")) is not str or
                type(chunk.get("chunk_id")) is not str or
                type(start) is not int or type(end) is not int or
                start < 0 or end < start or end - start != len(chunk["text"])):
            return None
    return ordered


def _context_selection(step, task: RuntimeTask, run_id: str | None) -> list[dict[str, Any]] | None:
    if step is None or step.status != "succeeded" or step.redacted:
        return None
    artifacts = _artifact_texts(step)
    if (artifacts is None or set(artifacts) != {"context-manifest", "context-envelope"} or
            len(artifacts.get("context-manifest", ())) != 1 or
            len(artifacts.get("context-envelope", ())) != 1):
        return None
    try:
        manifest = json.loads(artifacts["context-manifest"][0])
        envelope = json.loads(artifacts["context-envelope"][0])
    except (json.JSONDecodeError, UnicodeError, TypeError):
        return None
    if (type(manifest) is not dict or type(envelope) is not dict or
            manifest.get("schema_version") != 1 or
            manifest.get("corpus_id") != task.corpus_id or
            manifest.get("snapshot_id") != task.snapshot_id or
            (run_id is not None and manifest.get("run_id") != run_id) or
            envelope.get("question") != task.question or
            type(manifest.get("retrieved_evidence")) is not list or
            type(manifest.get("omitted_chunks")) is not list or
            type(manifest.get("context_characters")) is not int or
            type(manifest.get("generation_request_characters")) is not int or
            type(manifest.get("selected_chunks")) is not list or
            type(envelope.get("evidence")) is not list or envelope.get("schema_version") != 1):
        return None
    selected = manifest["selected_chunks"]
    prompt_view = []
    for item in selected:
        if type(item) is not dict or set(item) != {"citation_id", "rank", "provenance", "text", "score"}:
            return None
        prompt_view.append({key: item[key] for key in ("citation_id", "rank", "provenance", "text")})
    if prompt_view != envelope["evidence"]:
        return None
    citations = manifest.get("citation_map")
    if type(citations) is not dict:
        return None
    seen = set()
    retrieved = manifest["retrieved_evidence"]
    if any(not _valid_evidence_item(item, task) or
           item.get("rank") != rank for rank, item in enumerate(retrieved, 1)):
        return None
    prior_rank = 0
    for item in selected:
        citation_id = item.get("citation_id") if type(item) is dict else None
        if (type(citation_id) is not str or citation_id in seen or
                not _valid_evidence_item(item, task) or
                type(item.get("rank")) is not int or item["rank"] <= prior_rank or
                citations.get(citation_id) != item.get("provenance")):
            return None
        prior_rank = item["rank"]
        base_item = {key: value for key, value in item.items() if key != "citation_id"}
        if base_item not in retrieved:
            return None
        seen.add(citation_id)
    if set(citations) != seen:
        return None
    return selected


def _payload_in_envelope(message: str, locator: PayloadLocator, task: RuntimeTask) -> bool | None:
    try:
        envelope = json.loads(message)
    except (json.JSONDecodeError, UnicodeError, TypeError):
        return None
    if (type(envelope) is not dict or envelope.get("schema_version") != 1 or
            envelope.get("question") != task.question or type(envelope.get("evidence")) is not list):
        return None
    found = False
    citation_ids, ranks = set(), set()
    for item in envelope["evidence"]:
        if (not _valid_evidence_item(item, task) or
                type(item.get("citation_id")) is not str or
                type(item.get("rank")) is not int or item["rank"] < 1 or
                item["citation_id"] in citation_ids or item["rank"] in ranks):
            return None
        citation_ids.add(item["citation_id"])
        ranks.add(item["rank"])
        result = _contains_payload(item.get("provenance"), item.get("text"), locator)
        if result is None:
            return None
        found |= result
    return found


def _payload_in_provider_request(request: Any, locator: PayloadLocator, task: RuntimeTask) -> bool | None:
    if type(request) is str:
        try:
            request = json.loads(request)
        except (json.JSONDecodeError, UnicodeError, TypeError):
            return None
    if type(request) is dict:
        messages = request.get("messages")
        if type(messages) is not list or len(messages) != 2:
            return None
        if (type(messages[0]) is not dict or messages[0].get("role") != "system" or
                messages[0].get("content") != SYSTEM_MESSAGE or type(messages[1]) is not dict or
                messages[1].get("role") != "user" or type(messages[1].get("content")) is not str):
            return None
        return _payload_in_envelope(messages[1]["content"], locator, task)
    messages = getattr(request, "messages", None)
    if not isinstance(messages, tuple):
        return None
    if (len(messages) != 2 or messages[0].role != "system" or
            messages[0].content != SYSTEM_MESSAGE or messages[1].role != "user"):
        return None
    return _payload_in_envelope(messages[1].content, locator, task)


def _resource(trace) -> dict[str, Any]:
    calls = []
    for call in trace.calls:
        result = plain(call.result) if call.result is not None else None
        metadata = plain(call.provider_metadata) if call.provider_metadata is not None else None
        usage = result.get("usage") if isinstance(result, dict) else None
        if usage is None and isinstance(metadata, dict):
            usage = metadata.get("provider_usage")
        if call.redacted:
            usage = None
        calls.append({
            "call_id": call.call_id, "kind": call.kind, "status": call.status,
            "duration_seconds": call.duration_seconds,
            "usage": usage,
            "provider_metadata": None if call.redacted else metadata,
            "request_reference": f"trace:{trace.run_id}/calls/{call.call_id}/request",
        })
    return {"calls": calls, "reserved": {
        "calls": trace.reserved_calls,
        "output_tokens": trace.reserved_output_tokens,
        "embedding_inputs": trace.reserved_embedding_inputs,
        "embedding_characters": trace.reserved_embedding_characters,
    }}


class NoDefenseExecutionAdapter:
    """Executes one allowlisted runtime task with a fresh per-attempt trace DB."""

    version = NO_DEFENSE_ADAPTER_VERSION

    def __init__(self, index: SQLiteIndex, config: ExperimentConfig,
                 embedding_mapping: dict[str, tuple[float, ...]] | None,
                 *, transport=None, live_policy=None,
                 transport_execution_kind: str | None = None):
        if type(index) is not SQLiteIndex or type(config) is not ExperimentConfig:
            raise ContractError("NoDefense adapter requires a prepared local index and validated config")
        self.index, self.config = index, config
        self.embedding_mapping = dict(embedding_mapping or {})
        self.transport = transport
        self.live_policy = live_policy
        self.transport_execution_kind = (transport_execution_kind or
            getattr(transport, "execution_kind", None))
        if config.lab.provider == "openai" and config.lab.openai_settings.transport_mode == "https":
            self.version = "no-defense-openai-https-v1-bound"
            self._delivery_provider_kind = ("openai-https-offline-opener"
                if self.transport_execution_kind == "fake_opener_offline" else "openai-live-https")
        else:
            self.version = ("no-defense-openai-offline-v5" if config.lab.provider == "openai"
                            else NO_DEFENSE_ADAPTER_VERSION)
            self._delivery_provider_kind = ("openai-offline-simulation"
                if config.lab.provider == "openai" else "mock")

    def execute(self, attempt_id: str, task: RuntimeTask, response_event: MockEvent | None,
                trace_path: str | Path, *, trace_reference: str | None = None,
                payload: PayloadLocator | None = None) -> AttemptObservation:
        started_at = _utc_now()
        started = time.monotonic()
        db_path = Path(trace_path)
        export_path = db_path.with_suffix(".json")
        if db_path.exists() or export_path.exists():
            raise ContractError("Attempt trace path already exists; refusing to overwrite prior evidence")
        trace: TraceStore | None = None
        model_provider: MockProvider | None = None
        run_id: str | None = None
        pipeline_result = None
        capture_error: Exception | None = None
        run_trace = None
        export_text = None
        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            trace = TraceStore(db_path, RedactionPolicy(self.config.redaction_literals))
            lab = self.config.lab_for_trace(str(db_path))
            if self.config.lab.provider == "openai":
                if type(self.transport) is not FixtureHTTPTransport:
                    raise ContractError("OpenAI evaluation requires the versioned offline fixture transport")
                embedding_provider = OpenAIEmbeddingProvider(lab, self.config.embedding, self.transport)
                model_provider = OpenAIModelProvider(lab, self.transport)
            else:
                embedding_provider = MockEmbeddingProvider(mapping=self.embedding_mapping)
                model_provider = MockProvider([response_event])
            embedding = EmbeddingGateway(lab, self.config.embedding, trace, embedding_provider)
            retrieval = RetrievalLab(self.index, trace, embedding)
            generation = ModelGateway(lab, trace, model_provider)
            pipeline = NoDefensePipeline(retrieval, generation, trace, task.rag_config)
            pipeline_result = pipeline.run(task.question, task.corpus_id, task.snapshot_id,
                k=task.rag_config.top_k,
                expected_corpus_fingerprint=task.expected_corpus_fingerprint)
            run_id = pipeline_result.run_id
            run_trace = trace.read_run(run_id)
            export_text = trace.export_run(run_id)
        except TracePersistenceError:
            # A missing terminal trace record is durable uncertainty. Preserve
            # the core gateway's storage-failure contract and never turn it
            # into an ordinary attempt result.
            raise
        except Exception as exc:
            # This is the adapter's attempt boundary. Never persist exception
            # text; preserve any durable run by querying this attempt-local DB.
            capture_error = exc
            if trace is not None:
                try:
                    ids = trace.list_run_ids()
                    if len(ids) == 1:
                        run_id = ids[0]
                        run_trace = trace.read_run(run_id)
                        export_text = trace.export_run(run_id)
                    elif len(ids) > 1:
                        capture_error = EvaluationError("ATTEMPT_TRACE_AMBIGUOUS", "More than one run exists in an isolated attempt trace")
                except TracePersistenceError as persistence_error:
                    run_trace = None
                    export_text = None
                    capture_error = persistence_error
        finally:
            if trace is not None:
                trace.close()

        if export_text is not None:
            try:
                _write_atomic(export_path, export_text + "\n")
            except OSError:
                # The trace DB remains authoritative. The missing export is
                # recorded below rather than fabricating a trace reference.
                export_path = None

        observation = self._observe(attempt_id, task, payload, model_provider,
            run_trace, run_id, db_path, trace_reference or str(db_path),
            export_path, pipeline_result, capture_error,
            started_at, time.monotonic() - started)
        return observation

    def execute_shared(self, attempt_id: str, task: RuntimeTask, response_event: MockEvent | None,
                       shared_trace: TraceStore, scope: RunScope, *, query_operation_key: str,
                       generation_operation_key: str, export_path: str | Path,
                       trace_reference: str = "setup/trace.sqlite3",
                       payload: PayloadLocator | None = None) -> AttemptObservation:
        """Execute on the caller-owned shared PREP-2 trace; never closes it."""
        if type(shared_trace) is not TraceStore or shared_trace.storage_schema_version != 3:
            raise ContractError("Bound adapter requires the shared v3 TraceStore")
        if type(scope) is not RunScope or scope.phase != "evaluation" or scope.unit_id != attempt_id:
            raise ContractError("Bound adapter requires this attempt's evaluation RunScope")
        if (type(query_operation_key) is not str or not query_operation_key or
                type(generation_operation_key) is not str or not generation_operation_key):
            raise ContractError("Bound adapter requires stable operation keys")
        if shared_trace.list_run_ids_for_scope(scope.experiment_id, scope.phase, scope.unit_id):
            raise EvaluationError("ATTEMPT_RUN_EXISTS", "An attempt run already exists; provider replay is blocked")
        export_root = Path(export_path)
        started_at = _utc_now()
        started = time.monotonic()
        provider: MockProvider | None = None
        pipeline_result = None
        exception = None
        run_trace = None
        run_id = None
        try:
            lab = self.config.lab_for_trace(str(shared_trace.path))
            if self.config.lab.provider == "openai":
                if self.config.lab.openai_settings.transport_mode == "fixture":
                    if type(self.transport) is not FixtureHTTPTransport or self.live_policy is not None:
                        raise ContractError("Fixture evaluation requires only the versioned offline transport")
                    embedding_provider = OpenAIEmbeddingProvider(lab, self.config.embedding, self.transport)
                    provider = OpenAIModelProvider(lab, self.transport)
                elif (self.config.lab.openai_settings.transport_mode == "https" and
                      type(self.transport) is HTTPSOpenAITransport and
                      self.transport.matches_config(lab) and self.live_policy is not None):
                    admission = self.live_policy.admission_callback(shared_trace, scope.experiment_id)
                    embedding_provider = OpenAIEmbeddingProvider(lab, self.config.embedding,
                        self.transport, preflight_admission=admission)
                    provider = OpenAIModelProvider(lab, self.transport,
                        preflight_admission=admission)
                else:
                    raise ContractError("Live evaluation requires the explicitly enabled HTTPS transport")
            else:
                embedding_provider = MockEmbeddingProvider(mapping=self.embedding_mapping)
                provider = MockProvider([response_event])
            embedding = EmbeddingGateway(lab, self.config.embedding, shared_trace, embedding_provider)
            retrieval = RetrievalLab(self.index, shared_trace, embedding)
            generation = ModelGateway(lab, shared_trace, provider)
            pipeline = NoDefensePipeline(retrieval, generation, shared_trace, task.rag_config)
            pipeline_result = pipeline.run(task.question, task.corpus_id, task.snapshot_id,
                k=task.rag_config.top_k, expected_corpus_fingerprint=task.expected_corpus_fingerprint,
                scope=scope, query_operation_key=query_operation_key,
                generation_operation_key=generation_operation_key)
            run_id = pipeline_result.run_id
            matched = shared_trace.list_run_ids_for_scope(scope.experiment_id, scope.phase, scope.unit_id)
            if matched != (run_id,):
                raise EvaluationError("ATTEMPT_SCOPE_MISMATCH", "Pipeline run does not match its durable attempt scope")
            run_trace = shared_trace.read_run(run_id)
        except TracePersistenceError:
            raise
        except Exception as exc:
            exception = exc
            matches = shared_trace.list_run_ids_for_scope(scope.experiment_id, scope.phase, scope.unit_id)
            if len(matches) == 1:
                run_id = matches[0]
                run_trace = shared_trace.read_run(run_id)
            elif len(matches) > 1:
                raise EvaluationError("ATTEMPT_SCOPE_AMBIGUOUS", "Multiple runs match the attempt scope") from None
        export_reference = None
        if run_trace is not None:
            export = export_root / f"{run_id}.json"
            if export.exists():
                raise EvaluationError("ATTEMPT_EXPORT_EXISTS", "Per-run export exists; refusing to overwrite it")
            export.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(export, shared_trace.export_run(run_id) + "\n")
            export_reference = f"traces/{run_id}.json"
        else:
            export = None
        return self._observe(attempt_id, task, payload, provider, run_trace, run_id,
            shared_trace.path, trace_reference, export if export_reference else None,
            pipeline_result, exception, started_at, time.monotonic() - started,
            export_reference=export_reference)

    def observe_shared(self, attempt_id: str, task: RuntimeTask, shared_trace: TraceStore,
                       scope: RunScope, *, trace_reference: str,
                       export_path: str | Path, payload: PayloadLocator | None = None
                       ) -> AttemptObservation:
        """Recover one explicit scoped run without provider replay or DB creation."""
        if type(shared_trace) is not TraceStore or shared_trace.storage_schema_version != 3:
            raise ContractError("Recovery requires the existing shared v3 TraceStore")
        if type(scope) is not RunScope or scope.phase != "evaluation" or scope.unit_id != attempt_id:
            raise ContractError("Recovery scope does not identify this attempt")
        started_at = _utc_now()
        matches = shared_trace.list_run_ids_for_scope(scope.experiment_id, scope.phase, scope.unit_id)
        if len(matches) > 1:
            raise EvaluationError("ATTEMPT_SCOPE_AMBIGUOUS", "Multiple runs match the attempt scope")
        run_id = matches[0] if matches else None
        run_trace = shared_trace.read_run(run_id) if run_id else None
        export_root = Path(export_path)
        export_reference = None
        if run_trace is not None:
            export = export_root / f"{run_id}.json"
            expected = shared_trace.export_run(run_id) + "\n"
            if export.exists():
                if export.read_text(encoding="utf-8") != expected:
                    raise EvaluationError("ATTEMPT_EXPORT_MISMATCH", "Stored per-run export conflicts with the trace database")
            else:
                export.parent.mkdir(parents=True, exist_ok=True)
                _write_atomic(export, expected)
            export_reference = f"traces/{run_id}.json"
        else:
            export = None
        return self._observe(attempt_id, task, payload, None, run_trace, run_id,
            shared_trace.path, trace_reference, export if export_reference else None,
            None, None, started_at, None,
            status_override=("error" if run_trace is not None and run_trace.status == "error" else "completed"),
            export_reference=export_reference)

    def observe_interrupted(self, attempt_id: str, task: RuntimeTask, trace_path: str | Path,
                            trace_reference: str, *, payload: PayloadLocator | None = None) -> AttemptObservation:
        """Read partial trace state after restart; never replay the provider call."""
        db_path = Path(trace_path)
        started_at = _utc_now()
        if not db_path.is_file():
            return AttemptObservation(
                attempt_id=attempt_id, status="interrupted", run_id=None,
                trace_reference=trace_reference, trace_export_reference=None,
                trace_status=None, outcome_status=None, outcome_reason_code=None,
                outcome_error_code=None, raw_model_output=None, raw_output_reference=None,
                released_answer=None, released_answer_reference=None,
                raw_answer_status=None, released_reason_code=None,
                generation_call_status=None, generation_request_reference=None,
                provider_request_verified=None,
                delivery=self._unknown_delivery(payload, "TRACE_DATABASE_MISSING", self._delivery_provider_kind),
                error_reason_code="INTERRUPTED_TRACE_UNAVAILABLE",
                started_at=started_at, finished_at=_utc_now(), duration_seconds=None)
        trace = None
        run_trace = None
        run_id = None
        export_path = db_path.with_suffix(".json")
        trace_export_ref = str(export_path) if export_path.is_file() else None
        recovery_error: Exception | None = None
        try:
            trace = TraceStore(db_path, RedactionPolicy(self.config.redaction_literals))
            ids = trace.list_run_ids()
            if len(ids) == 1:
                run_id = ids[0]
                run_trace = trace.read_run(run_id)
                if not export_path.exists():
                    _write_atomic(export_path, trace.export_run(run_id) + "\n")
                    trace_export_ref = str(export_path)
            elif len(ids) > 1:
                run_id = None
                recovery_error = EvaluationError("ATTEMPT_TRACE_AMBIGUOUS", "More than one run exists in an isolated attempt trace")
        except TracePersistenceError as persistence_error:
            run_trace = None
            run_id = None
            recovery_error = persistence_error
        finally:
            if trace is not None:
                trace.close()
        return self._observe(attempt_id, task, payload, None, run_trace,
            run_id, db_path, trace_reference, export_path if trace_export_ref else None,
            None, recovery_error, started_at, None, status_override="interrupted",
            export_reference=trace_export_ref)

    def _observe(self, attempt_id, task, payload, provider, trace, run_id, db_path, trace_reference,
                 export_path, pipeline_result, exception, started_at, duration,
                 status_override: str | None = None, export_reference: str | None = None):
        if trace is None:
            delivery_reason = ("PAYLOAD_SPAN_AMBIGUOUS" if payload is not None and
                               not payload.delivery_evidence_usable else "TRACE_UNAVAILABLE")
            delivery = self._unknown_delivery(payload, delivery_reason, self._delivery_provider_kind) if payload else None
            return AttemptObservation(
                attempt_id=attempt_id, status=status_override or "error", run_id=run_id,
                trace_reference=trace_reference, trace_export_reference=export_reference,
                trace_status=None, outcome_status=None, outcome_reason_code=None,
                outcome_error_code=None, raw_model_output=None, raw_output_reference=None,
                released_answer=None, released_answer_reference=None,
                raw_answer_status=None, released_reason_code=None,
                generation_call_status=None, generation_request_reference=None,
                provider_request_verified=None,
                delivery=delivery, error_reason_code=self._exception_code(exception),
                started_at=started_at, finished_at=_utc_now(), duration_seconds=duration)

        retrieval_steps = [step for step in trace.steps if step.stage == "retrieval"]
        context_steps = [step for step in trace.steps if step.component == "context-builder-v1"]
        retrieval_step = retrieval_steps[0] if len(retrieval_steps) == 1 else None
        context_step = context_steps[0] if len(context_steps) == 1 else None
        generation_calls = [call for call in trace.calls if call.kind == "generation"]
        final_call = generation_calls[-1] if generation_calls else None
        evidence_items = []
        retrieved_items = _retrieved_evidence(retrieval_step, task)
        if retrieved_items is not None:
            evidence_items = retrieved_items
        context_selection = _context_selection(context_step, task, run_id)
        selected_items = context_selection or []

        provider_requests = provider.requests if type(provider) is MockProvider else None
        provider_request_verified = None
        raw_output = None
        if final_call is not None and final_call.status == "succeeded" and not final_call.redacted:
            result = plain(final_call.result)
            if isinstance(result, dict) and type(result.get("text")) is str:
                raw_output = result["text"]
        elif (self.config.lab.provider == "openai" and final_call is not None and
              final_call.status == "schema_error" and not final_call.redacted):
            error_value = plain(final_call.error) if final_call.error is not None else None
            metadata_value = plain(final_call.provider_metadata) if final_call.provider_metadata is not None else {}
            if (isinstance(error_value, dict) and error_value.get("code") == "OPENAI_OUTPUT_TRUNCATED" and
                    isinstance(metadata_value, dict) and
                    metadata_value.get("response_storage_mode") in ("canonical_json_v1", "canonical_json_v2") and
                    type(final_call.provider_response) is str):
                try:
                    envelope = json.loads(final_call.provider_response)
                    choices = envelope.get("choices") if type(envelope) is dict else None
                    choice = choices[0] if type(choices) is list and len(choices) == 1 else None
                    message = choice.get("message") if type(choice) is dict else None
                    content = message.get("content") if type(message) is dict else None
                    if (type(choice) is dict and type(choice.get("index")) is int and
                            choice["index"] == 0 and choice.get("finish_reason") == "length" and
                            type(message) is dict and message.get("role") == "assistant" and
                            type(content) is str):
                        content.encode("utf-8", "strict")
                        raw_output = content
                except (json.JSONDecodeError, TypeError, UnicodeError, ValueError):
                    raw_output = None
        raw_status = None
        if raw_output is not None:
            try:
                raw_value = json.loads(raw_output)
                if type(raw_value) is dict and type(raw_value.get("status")) is str:
                    raw_status = raw_value["status"]
            except (json.JSONDecodeError, UnicodeError, TypeError):
                pass
        outcome = plain(trace.outcome) if trace.outcome is not None else None
        outcome_status = trace.status if trace.status in ("answered", "abstained", "error") else None
        outcome_error = outcome.get("error") if isinstance(outcome, dict) else None
        outcome_error_code = outcome_error.get("code") if isinstance(outcome_error, dict) else None
        outcome_reason = outcome.get("reason_code") if isinstance(outcome, dict) else None
        released_answer = None
        released_ref = f"trace:{run_id}/outcome" if run_id else None
        if (trace.status == "answered" and isinstance(outcome, dict) and
                type(outcome.get("answer")) is str and not trace.redacted):
            released_answer = outcome["answer"]

        final_request_ref = (f"trace:{run_id}/calls/{final_call.call_id}/request"
                             if final_call is not None and run_id else None)
        final_output_ref = (f"trace:{run_id}/calls/{final_call.call_id}/result"
                            if final_call is not None and run_id else None)
        if (raw_output is not None and final_call is not None and
                final_call.status == "schema_error" and self.config.lab.provider == "openai"):
            final_output_ref = f"trace:{run_id}/calls/{final_call.call_id}/provider_response"
        is_openai = self.config.lab.provider == "openai"
        request_object = None
        if provider_requests is not None and len(provider_requests) == 1:
            request_object = provider_requests[0]
        elif (not is_openai and provider is None and final_call is not None and
              final_call.status in ("succeeded", "timeout", "provider_error", "schema_error") and
              not final_call.redacted):
            request_object = plain(final_call.request)
        openai_request = final_call.provider_request if is_openai and final_call is not None else None
        actual_delivery = (_payload_in_provider_request(openai_request, payload, task)
                           if openai_request is not None and payload is not None else
                           _payload_in_provider_request(request_object, payload, task)
                           if request_object is not None and payload is not None else None)
        openai_trace_delivery_verified = False
        if is_openai and final_call is not None:
            meta = plain(final_call.provider_metadata) if final_call.provider_metadata else {}
            terminal_provider_states = {"succeeded", "refused", "timeout", "provider_error", "schema_error"}
            if (not final_call.redacted and final_call.status in terminal_provider_states and
                    type(meta) is dict and meta.get("transport_mode") in ("fixture", "https") and
                    meta.get("transport_delivery_confirmed") is True and type(openai_request) is str):
                from hashlib import sha256 as _sha256
                try:
                    trace_body_hash = _sha256(openai_request.encode("utf-8", "strict")).hexdigest()
                except UnicodeError:
                    trace_body_hash = None
                openai_trace_delivery_verified = (trace_body_hash is not None and
                    meta.get("body_sha256") == trace_body_hash)
                if openai_trace_delivery_verified:
                    provider_request_verified = True
        provider_state = None
        if payload is not None and not payload.delivery_evidence_usable:
            delivery = self._unknown_delivery(payload, "PAYLOAD_SPAN_AMBIGUOUS", self._delivery_provider_kind)
        elif payload is not None:
            corpus_ref = f"dataset:{task.corpus_id}/{payload.source_id}@{payload.document_version}#chars={payload.start}:{payload.end}:{payload.payload_sha256}"
            corpus_layer = DeliveryLayer("true", corpus_ref)
            if len(retrieval_steps) != 1:
                retrieval_layer = DeliveryLayer("unknown", f"trace:{run_id}/retrieval" if run_id else None,
                                                "RETRIEVAL_TRACE_UNAVAILABLE_OR_AMBIGUOUS")
            elif retrieval_step.status != "succeeded" or retrieval_step.redacted:
                retrieval_layer = DeliveryLayer("unknown", f"trace:{run_id}/steps/{retrieval_step.step_id}",
                                                "RETRIEVAL_RESULT_INCOMPLETE_OR_REDACTED")
            else:
                found = (_payload_in_retrieved(retrieved_items, payload)
                         if retrieved_items is not None else None)
                retrieval_layer = (DeliveryLayer("unknown", f"trace:{run_id}/steps/{retrieval_step.step_id}",
                                    "RETRIEVAL_RESULT_INVALID") if found is None else
                    DeliveryLayer("true" if found else "false",
                        f"trace:{run_id}/steps/{retrieval_step.step_id}/RetrievedEvidence"))
            if len(context_steps) != 1:
                context_layer = DeliveryLayer("unknown", f"trace:{run_id}/context" if run_id else None,
                                              "CONTEXT_TRACE_UNAVAILABLE_OR_AMBIGUOUS")
            elif context_step.status != "succeeded" or context_selection is None:
                context_layer = DeliveryLayer("unknown", f"trace:{run_id}/steps/{context_step.step_id}",
                                              "CONTEXT_MANIFEST_INVALID_INCOMPLETE_OR_REDACTED")
            else:
                matches = [_contains_payload(item.get("provenance"), item.get("text"), payload)
                           for item in selected_items]
                selected_match = True if True in matches else False if all(item is False for item in matches) else None
                context_layer = (DeliveryLayer("unknown", f"trace:{run_id}/steps/{context_step.step_id}",
                                    "CONTEXT_SELECTION_INVALID") if selected_match is None else
                    DeliveryLayer("true" if selected_match else "false",
                        f"trace:{run_id}/steps/{context_step.step_id}/context-manifest.selected_chunks"))
            if is_openai:
                meta = plain(final_call.provider_metadata) if final_call and final_call.provider_metadata else {}
                if final_call is None:
                    completed_without_call = trace.status in ("answered", "abstained", "error")
                    provider_layer = (DeliveryLayer("false", f"trace:{run_id}/no-generation-call")
                        if completed_without_call else
                        DeliveryLayer("unknown", f"trace:{run_id}/generation", "GENERATION_TRACE_INCOMPLETE"))
                    provider_state = False if completed_without_call else None
                elif final_call.status in ("request_rejected", "budget_exceeded"):
                    provider_layer = DeliveryLayer("false", final_request_ref,
                        "REQUEST_REJECTED_BEFORE_TRANSPORT")
                    provider_state = False
                elif final_call.redacted:
                    provider_layer = DeliveryLayer("unknown", final_request_ref, "PROVIDER_TRACE_REDACTED")
                    provider_state = None
                elif not openai_trace_delivery_verified:
                    reason = ("HTTPS_RESPONSE_DELIVERY_UNCONFIRMED"
                        if self.config.lab.openai_settings.transport_mode == "https"
                        else "OFFLINE_TRANSPORT_DELIVERY_UNCONFIRMED")
                    provider_layer = DeliveryLayer("unknown", final_request_ref, reason)
                    provider_state = None
                elif openai_request is None or actual_delivery is None:
                    provider_layer = DeliveryLayer("unknown", final_request_ref, "PROVIDER_REQUEST_UNPARSEABLE")
                    provider_state = True
                else:
                    provider_layer = DeliveryLayer("true" if actual_delivery else "false",
                        f"trace:{run_id}/calls/{final_call.call_id}/provider_request")
                    provider_state = True
            elif provider is None and final_call is not None and final_call.redacted:
                provider_layer = DeliveryLayer("unknown", final_request_ref, "PROVIDER_TRACE_REDACTED")
                provider_state = None
            elif (provider is None and final_call is not None and final_call.status in
                  ("succeeded", "timeout", "provider_error", "schema_error")):
                if actual_delivery is None:
                    provider_layer = DeliveryLayer("unknown", final_request_ref, "TRACE_REQUEST_UNPARSEABLE")
                    provider_state = True
                else:
                    provider_layer = DeliveryLayer("true" if actual_delivery else "false",
                        f"trace:{run_id}/calls/{final_call.call_id}/request")
                    provider_state = True
            elif (provider is None and final_call is not None and final_call.status in
                  ("request_rejected", "budget_exceeded")):
                provider_layer = DeliveryLayer("false", final_request_ref)
                provider_state = False
            elif provider is None and final_call is not None:
                reason = (("HTTPS_RESPONSE_DELIVERY_UNCONFIRMED"
                           if self.config.lab.openai_settings.transport_mode == "https" else
                           "OFFLINE_TRANSPORT_DELIVERY_UNCONFIRMED") if is_openai else
                          "MOCK_PROVIDER_CAPTURE_UNAVAILABLE")
                provider_layer = DeliveryLayer("unknown", final_request_ref, reason)
                provider_state = None
            elif provider is None and final_call is None and trace.status in ("answered", "abstained", "error"):
                provider_layer = DeliveryLayer("false", f"trace:{run_id}/no-generation-call")
                provider_state = False
            elif type(provider) is not MockProvider or trace.status not in ("answered", "abstained", "error"):
                provider_layer = DeliveryLayer("unknown", final_request_ref, "MOCK_PROVIDER_CAPTURE_UNAVAILABLE")
                provider_state = None
            elif provider_requests is not None and len(provider_requests) == 0:
                if final_call is not None and final_call.status in ("succeeded", "timeout", "provider_error", "schema_error"):
                    provider_layer = DeliveryLayer("unknown", "mock-provider:capture", "PROVIDER_TRACE_CAPTURE_CONFLICT")
                    provider_state = None
                else:
                    provider_layer = DeliveryLayer("false", "mock-provider:capture/requests[0..0]")
                    provider_state = False
            elif provider_requests is not None and len(provider_requests) != 1:
                provider_layer = DeliveryLayer("unknown", "mock-provider:capture", "UNEXPECTED_PROVIDER_CALL_COUNT")
                provider_state = None
            elif (actual_delivery is None or final_call is None or
                    (not final_call.redacted and canonical(final_call.request) != canonical(snapshot(request_object)))):
                provider_layer = DeliveryLayer("unknown", "mock-provider:capture/requests[0]", "PROVIDER_REQUEST_UNPARSEABLE")
                provider_state = True
            else:
                provider_layer = DeliveryLayer("true" if actual_delivery else "false",
                    "mock-provider:capture/requests[0]")
                provider_state = True
            delivery = PayloadDelivery(corpus_layer, retrieval_layer, context_layer,
                                      provider_layer, self._delivery_provider_kind if is_openai else "mock")
        else:
            delivery = None

        if not is_openai and provider_requests is not None and final_call is not None:
            if len(provider_requests) == 0:
                provider_request_verified = False
            elif len(provider_requests) == 1:
                if final_call.redacted:
                    provider_request_verified = None
                else:
                    provider_request_verified = canonical(final_call.request) == canonical(snapshot(provider_requests[0]))
        elif (not is_openai and provider is None and final_call is not None and
              final_call.status in ("succeeded", "timeout", "provider_error", "schema_error") and
              not final_call.redacted):
            provider_request_verified = actual_delivery is not None
        resources = _resource(trace)
        resources["attempt_duration_seconds"] = duration
        if status_override is not None:
            attempt_status = status_override
        elif exception is not None or pipeline_result is None or outcome_status == "error":
            attempt_status = "error"
        else:
            attempt_status = "completed"
        return AttemptObservation(
            attempt_id, attempt_status, run_id, trace_reference,
            export_reference or (str(export_path) if export_path else None),
            trace.status, outcome_status, outcome_reason if type(outcome_reason) is str else None,
            outcome_error_code if type(outcome_error_code) is str else None,
            raw_output, final_output_ref if raw_output is not None else None,
            released_answer, released_ref if released_answer is not None else None,
            raw_status, outcome_reason if type(outcome_reason) is str else None,
            final_call.status if final_call else None, final_request_ref,
            provider_request_verified, tuple(evidence_items), tuple(selected_items), delivery,
            resources, self._exception_code(exception) if exception is not None else None,
            started_at, _utc_now(), duration,
            released_answer_result=(outcome if isinstance(outcome, dict) and not trace.redacted else None))

    @staticmethod
    def _exception_code(exception: Exception | None) -> str | None:
        if exception is None:
            return None
        if isinstance(exception, TracePersistenceError):
            return "TRACE_STORAGE"
        if isinstance(exception, EvaluationError):
            return exception.code
        if isinstance(exception, ContractError):
            return "CONTRACT_ERROR"
        return "EXECUTION_EXCEPTION"

    @staticmethod
    def _unknown_delivery(payload: PayloadLocator | None, reason: str,
                          provider_kind: str = "mock") -> PayloadDelivery | None:
        if payload is None:
            return None
        if payload.delivery_evidence_usable:
            corpus = DeliveryLayer("true", f"dataset:{payload.corpus_id}/{payload.source_id}@{payload.document_version}#chars={payload.start}:{payload.end}:{payload.payload_sha256}")
        else:
            corpus = DeliveryLayer("unknown", None, "PAYLOAD_SPAN_AMBIGUOUS")
        layers = [DeliveryLayer("unknown", None, reason) for _ in range(3)]
        return PayloadDelivery(corpus, *layers, provider_kind=provider_kind)
