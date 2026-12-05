"""Traced index build and query; no generation, prompt assembly or defense."""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from .embedding import EmbeddingGateway
from .embedding_models import EmbeddingRequest
from .index import IndexFailure, SQLiteIndex, corpus_metadata
from .models import (Artifact, Chunk, ContractError, ErrorInfo, ProcessingResult, RetrievedEvidence,
                     canonical, hash_value, identifier, sha256, snapshot)
from .trace import RunScope, TraceStore
from .vector_math import cosine_scores, unit_vector


class _OperationFailure(Exception):
    def __init__(self, error):
        self.error = error


@dataclass(frozen=True, slots=True)
class RetrievalOperation:
    status: str
    run_id: str
    snapshot_id: str | None = None
    evidence: tuple[RetrievedEvidence, ...] = ()
    error: ErrorInfo | None = None

    def __post_init__(self):
        identifier(self.run_id, "run_id")
        if self.snapshot_id is not None:
            identifier(self.snapshot_id, "snapshot_id")
        object.__setattr__(self, "evidence", tuple(self.evidence))
        if any(type(item) is not RetrievedEvidence for item in self.evidence):
            raise ContractError("Invalid retrieved evidence contract")
        if self.status == "processed":
            if self.snapshot_id is None or self.error is not None:
                raise ContractError("Processed index operation requires a snapshot")
        elif self.status == "error":
            if type(self.error) is not ErrorInfo or self.evidence or self.snapshot_id is not None:
                raise ContractError("Failed index operation requires only an error")
        else:
            raise ContractError("Unsupported index operation state")


class RetrievalLab:
    def __init__(self, index: SQLiteIndex, trace: TraceStore, gateway: EmbeddingGateway):
        if type(index) is not SQLiteIndex or type(trace) is not TraceStore or type(gateway) is not EmbeddingGateway:
            raise ContractError("Retrieval requires explicit index, trace and embedding gateway")
        if index.path.resolve() == trace.path.resolve() or gateway.trace is not trace:
            raise ContractError("Index and trace stores must be separate and consistently bound")
        self.index, self.trace, self.gateway = index, trace, gateway

    def _start(self, stage, corpus_id, snapshot_id=None, *, run_id=None, parent_step_id=None,
               scope: RunScope | None = None):
        identifier(corpus_id, "corpus_id")
        if stage == "retrieval":
            identifier(snapshot_id, "snapshot_id")
        if run_id is None and parent_step_id is not None:
            raise ContractError("Parent step requires a caller-owned run")
        run = self.trace.start_run(self.gateway.config, scope=scope) if run_id is None else run_id
        step = self.trace.start_step(run, stage, "exact-cosine-lab-v1", inputs=[Artifact("operation-config", canonical({
            "corpus_id": corpus_id, "snapshot_id": snapshot_id,
            "embedding_profile_fingerprint": self.gateway.profile.fingerprint,
            "index_config": self.index.config.snapshot()}), "application/json")], parent_step_id=parent_step_id)
        return run, step, time.monotonic()

    def _finish(self, run, step, started, snapshot_id=None, evidence=(), error=None, count=None, *, finish_run=True):
        summary = {"snapshot_id": snapshot_id, "count": count if count is not None else len(evidence),
            "duration_seconds": time.monotonic() - started,
            "matches": tuple({"chunk_id": item.chunk.chunk_id, "source_id": item.chunk.source_id,
                              "rank": item.rank, "score": item.score, "index_version": item.index_version} for item in evidence)}
        self.trace.finish_step(step, outputs=[Artifact("operation-summary", canonical(summary), "application/json"),
                               *evidence], error=error)
        if finish_run:
            self.trace.finish_run(run, ProcessingResult("error", error) if error else ProcessingResult("processed"))
        return RetrievalOperation("error" if error else "processed", run, None if error else snapshot_id,
                                  tuple(evidence) if not error else (), error)

    def build(self, corpus_id, chunks, *, scope: RunScope | None = None,
              operation_key_prefix: str | None = None):
        if scope is not None and type(scope) is not RunScope:
            raise ContractError("Scoped index build requires a validated RunScope")
        if (scope is None) != (operation_key_prefix is None):
            raise ContractError("Scoped index build requires both scope and stable operation keys")
        run, step, started = self._start("indexing", corpus_id, scope=scope)
        try:
            if chunks is None:
                raise _OperationFailure(ErrorInfo("INDEX_INPUT", "Index requires explicit chunks"))
            bounded = []
            for chunk in chunks:
                if len(bounded) >= self.index.config.max_chunks:
                    raise IndexFailure("INDEX_LIMIT")
                bounded.append(chunk)
            chunks = tuple(bounded)
            if not chunks or any(type(chunk) is not Chunk for chunk in chunks) or len({c.chunk_id for c in chunks}) != len(chunks):
                raise _OperationFailure(ErrorInfo("INDEX_INPUT", "Index requires unique explicit chunks"))
            config, profile = self.index.config, self.gateway.profile
            self.index.config.shape(len(chunks), profile.dimension)
            if config.batch_size > self.gateway.config.max_embedding_batch_size or profile.dimension > self.gateway.config.max_embedding_dimension:
                raise IndexFailure("INDEX_LIMIT")
            serialized = 0
            for chunk in chunks:
                size = len(canonical(snapshot(chunk)).encode())
                if size > config.max_serialized_chunk_bytes:
                    raise IndexFailure("INDEX_LIMIT")
                serialized += size
                config.shape(len(chunks), profile.dimension, serialized)
            chunks = tuple(sorted(chunks, key=lambda item: item.chunk_id))
            manifest_step = self.trace.start_step(run, "indexing", "index-input-manifest-v1",
                inputs=[Artifact("input-corpus", canonical({"corpus_id": corpus_id,
                    **corpus_metadata(chunks)}), "application/json")], parent_step_id=step)
            self.trace.finish_step(manifest_step)
            matrix = np.empty((len(chunks), profile.dimension), dtype=np.float64)
            for batch_ordinal, start in enumerate(range(0, len(chunks), config.batch_size)):
                batch = chunks[start:start + config.batch_size]
                request = EmbeddingRequest.prepare(profile, "document", ((chunk.chunk_id, chunk.text) for chunk in batch))
                operation_key = (f"{operation_key_prefix}-{batch_ordinal:05d}-offset-{start:08d}"
                                 if operation_key_prefix is not None else None)
                response = self.gateway.call(run, step, request, operation_key=operation_key)
                if response.error is not None:
                    raise _OperationFailure(response.error)
                for offset, item in enumerate(response.result.items):
                    matrix[start + offset] = unit_vector(item.vector)
            if scope is not None:
                audit = self.trace.audit_experiment(scope.experiment_id)
                if audit.blocked_reasons or audit.pending_call_ids:
                    raise _OperationFailure(ErrorInfo("EXPERIMENT_AUDIT_BLOCKED",
                        "Experiment ledger is incomplete; refusing to publish a scoped index"))
                scoped_run = self.trace.read_run(run)
                if any(call.status in ("request_recorded", "budget_exceeded", "operation_conflict")
                       for call in scoped_run.calls):
                    raise _OperationFailure(ErrorInfo("SETUP_TRACE_INCOMPLETE",
                        "Scoped embedding calls are not terminal; refusing to publish a scoped index"))
                for call in scoped_run.calls:
                    if call.kind == "embedding" and call.status == "succeeded":
                        result = call.result
                        usage = getattr(result, "usage", None) if result is not None else None
                        metadata = call.provider_metadata
                        provider_usage = metadata.get("provider_usage") if metadata is not None else None
                        if usage is None and provider_usage is None:
                            raise _OperationFailure(ErrorInfo("SETUP_USAGE_UNKNOWN",
                                "Embedding usage is unavailable; refusing to publish a scoped index"))
            snapshot_id = self.index.publish(corpus_id, chunks, matrix, profile)
            return self._finish(run, step, started, snapshot_id, count=len(chunks))
        except IndexFailure as error:
            return self._finish(run, step, started, error=error.info())
        except _OperationFailure as error:
            return self._finish(run, step, started, error=error.error)

    def retrieve(self, corpus_id, snapshot_id, question, k, *, run_id=None, parent_step_id=None,
                 expected_corpus_fingerprint=None, query_operation_key: str | None = None):
        if expected_corpus_fingerprint is not None:
            hash_value(expected_corpus_fingerprint, "expected_corpus_fingerprint")
        owns_run = run_id is None
        run, step, started = self._start("retrieval", corpus_id, snapshot_id, run_id=run_id, parent_step_id=parent_step_id)
        try:
            if type(k) is not int or not 1 <= k <= self.index.config.max_top_k:
                raise _OperationFailure(ErrorInfo("RETRIEVAL_K", "Requested top-k is outside the permitted range"))
            if type(question) is not str or not question.strip() or len(question) > self.index.config.max_query_characters:
                raise _OperationFailure(ErrorInfo("RETRIEVAL_QUERY", "Query is empty or exceeds its character cap"))
            try:
                question.encode("utf-8")
            except UnicodeError:
                raise _OperationFailure(ErrorInfo("RETRIEVAL_QUERY", "Query contains invalid Unicode")) from None
            loaded = self.index.load(corpus_id, snapshot_id, self.gateway.profile)
            if expected_corpus_fingerprint is not None and loaded.manifest["corpus_fingerprint"] != expected_corpus_fingerprint:
                raise IndexFailure("INDEX_CORPUS")
            request = EmbeddingRequest.prepare(self.gateway.profile, "query", (("query-" + sha256(question), question),))
            response = self.gateway.call(run, step, request, operation_key=query_operation_key)
            if response.error is not None:
                raise _OperationFailure(response.error)
            scores = cosine_scores(loaded.matrix, unit_vector(response.result.items[0].vector))
            order = sorted(range(len(loaded.chunks)), key=lambda index: (-float(scores[index]), loaded.chunks[index].chunk_id))[:k]
            evidence = tuple(RetrievedEvidence(loaded.chunks[index], rank, float(scores[index]), snapshot_id)
                             for rank, index in enumerate(order, 1))
            return self._finish(run, step, started, snapshot_id, evidence, finish_run=owns_run)
        except IndexFailure as error:
            return self._finish(run, step, started, error=error.info(), finish_run=owns_run)
        except _OperationFailure as error:
            return self._finish(run, step, started, error=error.error, finish_run=owns_run)
