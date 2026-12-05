"""One model boundary for baseline and future defense calls; never retries."""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
from .config import LabConfig
from .models import ContractError, ErrorInfo, ModelRequest, ModelResult
from .providers import ModelProvider
from .openai_adapter import OpenAIModelProvider, ProviderAdapterError
from .trace import TraceStore


@dataclass(frozen=True, slots=True)
class GatewayResponse:
    call_id: str
    status: str
    result: ModelResult | None = None
    error: ErrorInfo | None = None
    refusal_reason_code: str | None = None
    recorded_status: str | None = None


class ModelGateway:
    def __init__(self, config: LabConfig, trace: TraceStore, provider: ModelProvider):
        if type(config) is not LabConfig or provider.name != config.provider:
            raise ContractError("Provider does not match the explicit configuration")
        self.config, self.trace, self.provider = config, trace, provider

    def call(self, run_id: str, step_id: str, request: ModelRequest, *,
             operation_key: str | None = None) -> GatewayResponse:
        wire = None
        preflight_error = None
        wire_metadata = None
        if isinstance(self.provider, OpenAIModelProvider):
            try:
                wire = self.provider.prepare_request(request)
                wire_metadata = dict(wire.metadata)
            except ProviderAdapterError as exc:
                preflight_error = ErrorInfo(exc.code, str(exc), exc.retryable)
                wire_metadata = {"adapter_version": "openai-wire-adapter-v4",
                                 "transport_mode": self.config.openai_settings.transport_mode,
                                 "preparation": "rejected_before_transport",
                                 **getattr(exc, "metadata", {})}
        # Persistence and budget reservation MUST succeed before any provider
        # activity. The trace redactor never changes the provider's request.
        prepared = self.trace.prepare_call(run_id, step_id, request, self.config,
            provider_request=(wire.body.decode("utf-8") if wire is not None else None),
            provider_metadata=wire_metadata, preflight_error=preflight_error,
            operation_key=operation_key)
        if not prepared.accepted:
            if prepared.duplicate:
                status = ("operation_conflict" if prepared.error and
                          prepared.error.code == "OPERATION_CONFLICT" else "already_recorded")
                return GatewayResponse(prepared.call_id, status, error=prepared.error,
                                       recorded_status=prepared.recorded_status)
            trace = self.trace.read_run(run_id)
            status = next(call.status for call in trace.calls if call.call_id == prepared.call_id)
            return GatewayResponse(prepared.call_id, status, error=prepared.error,
                                   recorded_status=prepared.recorded_status)
        started = perf_counter()
        result = None
        error = None
        provider_response = None
        provider_metadata_update = None
        redaction_literals = ()
        refusal_reason_code = None
        try:
            if isinstance(self.provider, OpenAIModelProvider):
                outcome = self.provider.invoke_prepared(wire)
                provider_response = outcome.raw_response
                provider_metadata_update = outcome.metadata
                redaction_literals = outcome.redaction_literals
                if redaction_literals:
                    self.trace.register_redaction_literals(redaction_literals)
                wire_metadata = {**(wire_metadata or {}), **outcome.metadata}
                if outcome.refusal_reason_code is not None:
                    refusal_reason_code = outcome.refusal_reason_code
                    status = "refused"
                elif outcome.error is not None:
                    status = ("timeout" if outcome.error.code.endswith("TIMEOUT") else
                              "schema_error" if any(token in outcome.error.code for token in
                                  ("SCHEMA", "_JSON", "TRUNCATED", "IDENTITY_MISMATCH", "TOOL_CALL", "REFUSAL")) else
                              "provider_error")
                    error = outcome.error
                else:
                    result = outcome.result
                    status = "succeeded"
            else:
                result = self.provider.generate(request)
                status = "succeeded"
            if refusal_reason_code is not None:
                pass
            elif type(result) is not ModelResult:
                if error is None:
                    raise ContractError("Provider result is outside the result contract")
            elif result.provider != request.provider or result.model != request.model:
                raise ContractError("Provider result identity differs from the request")
            elif result.usage is not None and result.usage.output_tokens is not None and result.usage.output_tokens > request.parameters.max_output_tokens:
                raise ContractError("Provider reported output beyond the requested allowance")
        except TimeoutError:
            status = "timeout"
            error = ErrorInfo("MODEL_TIMEOUT", "Model provider timed out", retryable=True)
        except ContractError:
            status = "schema_error"
            error = ErrorInfo("MODEL_RESULT_SCHEMA", "Model provider returned an invalid result")
        except Exception:
            # Never persist exception str/repr: upstream exceptions can contain
            # authorization headers, secrets, request bodies or local paths.
            status = "provider_error"
            error = ErrorInfo("MODEL_PROVIDER_ERROR", "Model provider failed")
        if error is not None:
            result = None
        self.trace.finish_call(prepared.call_id, status, perf_counter() - started, result=result, error=error,
            provider_response=provider_response, provider_metadata_update=provider_metadata_update,
            redaction_literals=redaction_literals)
        return GatewayResponse(prepared.call_id, status, result=result, error=error,
                               refusal_reason_code=refusal_reason_code)
