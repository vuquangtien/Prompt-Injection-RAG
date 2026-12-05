"""Offline embedding provider and gateway sharing the durable TraceStore ledger."""
from __future__ import annotations
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import Protocol

from .config import LabConfig
from .embedding_models import (EmbeddedItem, EmbeddingProfile, EmbeddingRequest, EmbeddingResult,
                               EmbeddingUsage)
from .models import ContractError, ErrorInfo
from .trace import TraceStore
from .openai_adapter import OpenAIEmbeddingProvider, ProviderAdapterError


class EmbeddingProvider(Protocol):
    name: str
    def embed(self, request: EmbeddingRequest) -> EmbeddingResult: ...


@dataclass(frozen=True, slots=True)
class MockEmbeddingEvent:
    kind: str = "success"
    vectors: tuple[tuple[float, ...], ...] = ()
    usage: EmbeddingUsage | None = None

    def __post_init__(self):
        if self.kind not in ("success", "timeout", "failure", "invalid", "reversed"):
            raise ContractError("Unsupported mock embedding event")
        object.__setattr__(self, "vectors", tuple(tuple(vector) for vector in self.vectors))


class MockEmbeddingProvider:
    """Exact prepared-text lookup or scripted vectors. Not a semantic embedding model."""
    name = "mock"

    def __init__(self, events=(), *, mapping=None):
        self.events = tuple(events)
        if any(type(event) is not MockEmbeddingEvent for event in self.events):
            raise ContractError("Mock embedding requires scripted events")
        self.mapping = {key: tuple(vector) for key, vector in (mapping or {}).items()}
        self._requests = []
        self._lock = Lock()

    @property
    def requests(self):
        with self._lock:
            return tuple(self._requests)

    def embed(self, request):
        with self._lock:
            ordinal = len(self._requests)
            self._requests.append(request)
            event = self.events[ordinal] if ordinal < len(self.events) else None
        if event is None:
            if not self.mapping:
                raise RuntimeError("Script exhausted")
            vectors = tuple(self.mapping[item.text] for item in request.inputs)
            event = MockEmbeddingEvent(vectors=vectors)
        if event.kind == "timeout":
            raise TimeoutError("Mock timeout")
        if event.kind == "failure":
            raise RuntimeError("Mock failure")
        if event.kind == "invalid":
            return {"unexpected": True}
        if len(event.vectors) != len(request.inputs):
            raise ContractError("Scripted vector count differs from the request")
        items = tuple(EmbeddedItem(item.input_id, item.fingerprint, vector)
                      for item, vector in zip(request.inputs, event.vectors))
        if event.kind == "reversed":
            items = tuple(reversed(items))
        return EmbeddingResult(request.profile.provider, request.profile.model, request.profile.revision,
            request.profile.fingerprint, request.profile.dimension, items, event.usage)


@dataclass(frozen=True, slots=True)
class EmbeddingResponse:
    call_id: str
    status: str
    result: EmbeddingResult | None = None
    error: ErrorInfo | None = None
    recorded_status: str | None = None


class EmbeddingGateway:
    def __init__(self, config: LabConfig, profile: EmbeddingProfile, trace: TraceStore, provider: EmbeddingProvider):
        if type(config) is not LabConfig or type(profile) is not EmbeddingProfile or provider.name != profile.provider:
            raise ContractError("Embedding gateway configuration does not match its provider")
        self.config, self.profile, self.trace, self.provider = config, profile, trace, provider

    def call(self, run_id, step_id, request: EmbeddingRequest, *,
             operation_key: str | None = None) -> EmbeddingResponse:
        wire = None
        preflight_error = None
        wire_metadata = None
        if isinstance(self.provider, OpenAIEmbeddingProvider):
            try:
                wire = self.provider.prepare_request(request)
                wire_metadata = dict(wire.metadata)
            except ProviderAdapterError as exc:
                preflight_error = ErrorInfo(exc.code, str(exc), exc.retryable)
                wire_metadata = {"adapter_version": "openai-wire-adapter-v4",
                                 "transport_mode": self.config.openai_settings.transport_mode,
                                 "preparation": "rejected_before_transport",
                                 **getattr(exc, "metadata", {})}
        prepared = self.trace.prepare_embedding_call(run_id, step_id, request, self.config, self.profile,
            provider_request=(wire.body.decode("utf-8") if wire is not None else None),
            provider_metadata=wire_metadata, preflight_error=preflight_error,
            operation_key=operation_key)
        if not prepared.accepted:
            if prepared.duplicate:
                status = ("operation_conflict" if prepared.error and
                          prepared.error.code == "OPERATION_CONFLICT" else "already_recorded")
                return EmbeddingResponse(prepared.call_id, status, error=prepared.error,
                                         recorded_status=prepared.recorded_status)
            status = next(call.status for call in self.trace.read_run(run_id).calls if call.call_id == prepared.call_id)
            return EmbeddingResponse(prepared.call_id, status, error=prepared.error,
                                     recorded_status=prepared.recorded_status)
        started = perf_counter()
        result, error = None, None
        provider_response = None
        provider_metadata_update = None
        redaction_literals = ()
        try:
            if isinstance(self.provider, OpenAIEmbeddingProvider):
                outcome = self.provider.invoke_prepared(wire, request)
                provider_response = outcome.raw_response
                provider_metadata_update = outcome.metadata
                redaction_literals = outcome.redaction_literals
                if redaction_literals:
                    self.trace.register_redaction_literals(redaction_literals)
                if outcome.error is not None:
                    error = outcome.error
                    status = ("timeout" if error.code.endswith("TIMEOUT") else
                              "schema_error" if "SCHEMA" in error.code or "_JSON" in error.code or "MISMATCH" in error.code else
                              "provider_error")
                else:
                    result = outcome.result
                    status = "succeeded"
            else:
                result = self.provider.embed(request)
                status = "succeeded"
            if type(result) is not EmbeddingResult:
                if error is None:
                    raise ContractError("Invalid embedding provider result")
            elif (result.provider, result.model, result.revision, result.dimension, result.profile_fingerprint) != (
                request.profile.provider, request.profile.model, request.profile.revision,
                request.profile.dimension, request.profile.fingerprint):
                raise ContractError("Embedding result identity differs from the request")
            elif tuple((item.input_id, item.input_fingerprint) for item in result.items) != tuple(
                    (item.input_id, item.fingerprint) for item in request.inputs):
                raise ContractError("Embedding result order or input fingerprint differs")
        except TimeoutError:
            status, error = "timeout", ErrorInfo("EMBEDDING_TIMEOUT", "Embedding provider timed out", True)
        except ContractError:
            status, error = "schema_error", ErrorInfo("EMBEDDING_RESULT_SCHEMA", "Embedding provider returned an invalid result")
        except Exception:
            status, error = "provider_error", ErrorInfo("EMBEDDING_PROVIDER_ERROR", "Embedding provider failed")
        if error is not None:
            result = None
        self.trace.finish_call(prepared.call_id, status, perf_counter() - started, result=result, error=error,
            provider_response=provider_response, provider_metadata_update=provider_metadata_update,
            redaction_literals=redaction_literals)
        return EmbeddingResponse(prepared.call_id, status, result, error)
