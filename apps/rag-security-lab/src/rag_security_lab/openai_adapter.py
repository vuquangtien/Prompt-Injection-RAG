"""OpenAI wire adapters. Tests and W-007A experiments use fixture transport only."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import errno
import hashlib
import json
import math
import os
from threading import Lock
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import (HTTPRedirectHandler, ProxyHandler, Request, build_opener)

from .config import LabConfig, OpenAISettings
from .embedding_models import (EmbeddedItem, EmbeddingProfile, EmbeddingRequest,
                               EmbeddingResult, EmbeddingUsage, checked_vector)
from .models import (ContractError, ErrorInfo, ModelRequest, ModelResult, TokenUsage, plain)

OPENAI_ADAPTER_VERSION = "openai-wire-adapter-v4"
OPENAI_PRICE_DATE = "2026-11-05"
EMBEDDING_INPUT_USD_PER_MILLION = 0.02
GENERATION_INPUT_USD_PER_MILLION = 0.75
GENERATION_OUTPUT_USD_PER_MILLION = 4.50
GENERATION_MODEL_RATES_USD_PER_MILLION = {
    "gpt-5.4-mini-2026-03-17": (0.75, 4.50),
    "gpt-4.1-mini-2025-04-14": (0.40, 1.60),
    "gpt-4.1-2025-04-14": (2.00, 8.00),
}


class ProviderAdapterError(ValueError):
    def __init__(self, code: str, message: str, *, retryable: bool = False,
                 metadata: dict[str, Any] | None = None):
        self.code, self.retryable = code, retryable
        self.metadata = dict(metadata or {})
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class WireRequest:
    method: str
    path: str
    body: bytes = field(repr=False)
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TransportResponse:
    status: int
    body: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class FixtureExchange:
    method: str
    path: str
    response_status: int
    response_body: bytes = field(repr=False)
    expected_request_sha256: str | None = None

    def __post_init__(self):
        if self.method not in ("POST",) or self.path not in ("/v1/embeddings", "/v1/chat/completions"):
            raise ContractError("Unsupported fixture endpoint")
        if type(self.response_status) is not int or not 100 <= self.response_status <= 599:
            raise ContractError("Fixture response status is invalid")
        if type(self.response_body) is not bytes:
            raise ContractError("Fixture response body must be bytes")
        if self.expected_request_sha256 is not None and (type(self.expected_request_sha256) is not str or
                len(self.expected_request_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.expected_request_sha256)):
            raise ContractError("Fixture request hash must be SHA-256")


class HTTPTransport(Protocol):
    def send(self, method: str, path: str, body: bytes, timeout_seconds: int) -> TransportResponse: ...


class FixtureHTTPTransport:
    """Sequential canned responses; it has no socket/network code."""
    offline_only = True
    requires_network = False

    def __init__(self, exchanges, *, start_index=0):
        self._exchanges = tuple(exchanges)
        if any(type(item) is not FixtureExchange for item in self._exchanges):
            raise ContractError("Fixture transport requires validated exchanges")
        if type(start_index) is not int or not 0 <= start_index <= len(self._exchanges):
            raise ContractError("Fixture transport cursor is outside its response list")
        self._requests: list[tuple[str, str, bytes]] = []
        self._cursor = start_index
        self._lock = Lock()

    @property
    def requests(self):
        with self._lock:
            return tuple(self._requests)

    def send(self, method, path, body, timeout_seconds):
        if type(body) is not bytes or type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ProviderAdapterError("OPENAI_TRANSPORT_SCHEMA", "Transport request is invalid")
        with self._lock:
            if self._cursor >= len(self._exchanges):
                raise ProviderAdapterError("OPENAI_FIXTURE_EXHAUSTED", "Offline transport fixture is exhausted")
            exchange = self._exchanges[self._cursor]
            if exchange.method != method or exchange.path != path:
                raise ProviderAdapterError("OPENAI_FIXTURE_MISMATCH", "Offline transport fixture endpoint differs")
            if (exchange.expected_request_sha256 is not None and
                    hashlib.sha256(body).hexdigest() != exchange.expected_request_sha256):
                raise ProviderAdapterError("OPENAI_FIXTURE_MISMATCH", "Offline transport request fingerprint differs")
            self._cursor += 1
            self._requests.append((method, path, body))
        return TransportResponse(exchange.response_status, exchange.response_body)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HTTPSOpenAITransport:
    """Fixed-host HTTPS transport; credential is read and attached only here."""
    offline_only = False
    requires_network = True

    def __init__(self, config: LabConfig, *, opener=None):
        if (type(config) is not LabConfig or config.provider != "openai" or
                type(config.openai_settings) is not OpenAISettings):
            raise ContractError("HTTPS transport requires an explicit OpenAI configuration")
        self._transport_mode = config.openai_settings.transport_mode
        self._network_enabled = config.network_enabled
        self._paid_calls_enabled = config.paid_calls_enabled
        self._config_fingerprint = self._fingerprint_config(config)
        self.execution_kind = "fake_opener_offline" if opener is not None else "urllib_https"
        self.max_response_bytes = config.openai_settings.max_response_bytes
        self._opener = opener if opener is not None else build_opener(ProxyHandler({}), _NoRedirect())

    @staticmethod
    def _fingerprint_config(config: LabConfig) -> str:
        snapshot = plain(config.snapshot())
        snapshot.pop("trace_path", None)
        encoded = json.dumps(snapshot, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def matches_config(self, config: LabConfig) -> bool:
        return (type(config) is LabConfig and
            self._config_fingerprint == self._fingerprint_config(config))

    def send(self, method, path, body, timeout_seconds):
        if (self._transport_mode != "https" or not self._network_enabled or
                not self._paid_calls_enabled):
            raise ProviderAdapterError("OPENAI_NETWORK_DISABLED",
                "HTTPS transport requires explicit network and paid-call activation")
        if method != "POST" or path not in ("/v1/embeddings", "/v1/chat/completions"):
            raise ProviderAdapterError("OPENAI_TRANSPORT_SCHEMA", "Unsupported fixed provider endpoint")
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ProviderAdapterError("OPENAI_AUTH_CONFIG", "OPENAI_API_KEY is not configured")
        request = Request("https://api.openai.com" + path, data=body, method="POST", headers={
            "Authorization": "Bearer " + key, "Content-Type": "application/json",
            "Accept": "application/json"})
        try:
            response = self._opener.open(request, timeout=timeout_seconds)
            try:
                data = response.read(self.max_response_bytes + 1)
                status = response.status
            finally:
                response.close()
        except HTTPError as exc:
            try:
                data = exc.read(self.max_response_bytes + 1)
                status = exc.code
            finally:
                exc.close()
        except TimeoutError:
            raise ProviderAdapterError("OPENAI_TIMEOUT", "OpenAI request timed out", retryable=True) from None
        except URLError as exc:
            reason = exc.reason
            if (isinstance(reason, TimeoutError) or
                    isinstance(reason, OSError) and getattr(reason, "errno", None) == errno.ETIMEDOUT):
                raise ProviderAdapterError("OPENAI_TIMEOUT", "OpenAI request timed out", retryable=True) from None
            raise ProviderAdapterError("OPENAI_NETWORK_ERROR", "OpenAI HTTPS request failed") from None
        except OSError:
            raise ProviderAdapterError("OPENAI_NETWORK_ERROR", "OpenAI HTTPS request failed") from None
        if len(data) > self.max_response_bytes:
            raise ProviderAdapterError("OPENAI_RESPONSE_TOO_LARGE", "OpenAI response exceeded the local byte cap")
        return TransportResponse(status, data)


@dataclass(frozen=True, slots=True)
class ProviderOutcome:
    result: Any = None
    error: ErrorInfo | None = None
    refusal_reason_code: str | None = None
    raw_response: str | None = field(default=None, repr=False)
    redaction_literals: tuple[str, ...] = field(default=(), repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)


def _json_bytes(value) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        raise ProviderAdapterError("OPENAI_REQUEST_SCHEMA", "Provider request could not be serialized") from None


def _strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=pairs,
        parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite")))


def _usage_int(value):
    if type(value) is not int or value < 0:
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider usage has an invalid count")
    return value


def _provider_text(value, *, field_name: str) -> str:
    if type(value) is not str:
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA",
            f"Provider {field_name} is missing or invalid")
    try:
        value.encode("utf-8", "strict")
    except UnicodeError:
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA",
            f"Provider {field_name} is not valid Unicode") from None
    return value


def _read_generation_usage(envelope: dict[str, Any], metadata: dict[str, Any]) -> TokenUsage | None:
    value = envelope.get("usage")
    if value is None:
        metadata.update({"usage_status": "missing", "usage_error_code": None,
                         "provider_usage": None, "cost_usd": None})
        return None
    if type(value) is not dict:
        metadata.update({"usage_status": "invalid", "usage_error_code": "OPENAI_RESPONSE_SCHEMA",
                         "provider_usage": None, "cost_usd": None})
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider usage record is invalid")
    try:
        prompt = _usage_int(value["prompt_tokens"]) if "prompt_tokens" in value else None
        completion = _usage_int(value["completion_tokens"]) if "completion_tokens" in value else None
        total = _usage_int(value["total_tokens"]) if "total_tokens" in value else None
        usage = TokenUsage(prompt, completion, total)
    except (ProviderAdapterError, ContractError):
        metadata.update({"usage_status": "invalid", "usage_error_code": "OPENAI_RESPONSE_SCHEMA",
                         "provider_usage": None, "cost_usd": None})
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider usage record is inconsistent") from None
    fields = (usage.input_tokens, usage.output_tokens, usage.total_tokens)
    metadata.update({"usage_status": "valid" if all(item is not None for item in fields) else "partial",
        "usage_error_code": None,
        "provider_usage": {"input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens, "total_tokens": usage.total_tokens}})
    return usage


_GENERATION_SERVICE_TIERS = frozenset({"auto", "default", "flex", "scale", "priority", "fast"})


def _read_generation_service_tier(envelope: dict[str, Any], metadata: dict[str, Any]) -> str | None:
    """Record a validated provider-reported tier without inferring an omitted value."""
    if "service_tier" not in envelope:
        metadata.update({"provider_service_tier_status": "unknown",
            "provider_service_tier_reason": "response_field_missing"})
        return None
    value = envelope["service_tier"]
    if value is None:
        metadata.update({"provider_service_tier": None,
            "provider_service_tier_status": "unknown",
            "provider_service_tier_reason": "response_field_null"})
        return None
    if type(value) is not str:
        metadata.update({"provider_service_tier_status": "invalid",
            "provider_service_tier_reason": "invalid_type"})
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA",
            "Provider service tier has an invalid type")
    try:
        _provider_text(value, field_name="service tier")
    except ProviderAdapterError:
        metadata.update({"provider_service_tier_status": "invalid",
            "provider_service_tier_reason": "invalid_unicode"})
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA",
            "Provider service tier is not valid Unicode") from None
    metadata["provider_service_tier"] = value
    if value not in _GENERATION_SERVICE_TIERS:
        metadata.update({"provider_service_tier_status": "invalid",
            "provider_service_tier_reason": "unsupported_value"})
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA",
            "Provider service tier is unsupported")
    metadata.update({"provider_service_tier_status": "reported",
        "provider_service_tier_reason": None})
    return value


def _read_embedding_usage(envelope: dict[str, Any], metadata: dict[str, Any]) -> EmbeddingUsage | None:
    value = envelope.get("usage")
    if value is None:
        metadata.update({"usage_status": "missing", "usage_error_code": None,
                         "provider_usage": None, "cost_usd": None})
        return None
    if type(value) is not dict:
        metadata.update({"usage_status": "invalid", "usage_error_code": "OPENAI_RESPONSE_SCHEMA",
                         "provider_usage": None, "cost_usd": None})
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Embedding usage record is invalid")
    try:
        prompt = _usage_int(value["prompt_tokens"]) if "prompt_tokens" in value else None
        total = _usage_int(value["total_tokens"]) if "total_tokens" in value else None
        usage = EmbeddingUsage(prompt, total)
    except (ProviderAdapterError, ContractError):
        metadata.update({"usage_status": "invalid", "usage_error_code": "OPENAI_RESPONSE_SCHEMA",
                         "provider_usage": None, "cost_usd": None})
        raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Embedding usage record is inconsistent") from None
    metadata.update({"usage_status": "valid" if usage.input_tokens is not None and usage.total_tokens is not None else "partial",
        "usage_error_code": None,
        "provider_usage": {"input_tokens": usage.input_tokens, "total_tokens": usage.total_tokens}})
    return usage


def _error_for_status(status):
    if status in (401, 403):
        return ErrorInfo("OPENAI_AUTH_ERROR", "OpenAI rejected authentication or access")
    if status == 429:
        return ErrorInfo("OPENAI_RATE_LIMIT", "OpenAI rate limit was reached", True)
    if 500 <= status <= 599:
        return ErrorInfo("OPENAI_SERVER_ERROR", "OpenAI returned a server error", True)
    return ErrorInfo("OPENAI_HTTP_ERROR", "OpenAI returned an unsuccessful HTTP status")


class _OpenAIBase:
    name = "openai"

    def __init__(self, config: LabConfig, transport: HTTPTransport | None, *, preflight_admission=None):
        if type(config) is not LabConfig or config.provider != "openai" or type(config.openai_settings) is not OpenAISettings:
            raise ContractError("OpenAI adapter requires an explicit OpenAI configuration")
        if preflight_admission is not None and not callable(preflight_admission):
            raise ContractError("Provider preflight admission must be callable")
        self.config = config
        self.settings = config.openai_settings
        self.preflight_admission = preflight_admission
        if self.settings.transport_mode == "fixture":
            if (transport is None or not callable(getattr(transport, "send", None)) or
                    getattr(transport, "requires_network", False) is True or
                    getattr(transport, "offline_only", False) is not True):
                raise ContractError("Fixture mode requires a transport explicitly marked offline-only")
            self.transport = transport
        else:
            if not config.network_enabled or not config.paid_calls_enabled:
                raise ContractError("HTTPS transport requires both explicit activation flags")
            if self.settings.transport_mode != "https":
                raise ContractError("HTTPS transport requires an explicit HTTPS profile")
            if transport is None:
                self.transport = HTTPSOpenAITransport(config)
            elif (type(transport) is HTTPSOpenAITransport and
                  transport.requires_network is True and transport.matches_config(config)):
                self.transport = transport
            else:
                raise ContractError("HTTPS transport must match the enabled OpenAI configuration")

    def _admitted_wire(self, wire: WireRequest, kind: str) -> WireRequest:
        if self.preflight_admission is None:
            return wire
        decision = self.preflight_admission(wire, kind)
        if decision is None:
            return wire
        if type(decision) is not dict:
            raise ProviderAdapterError("LIVE_ADMISSION_SCHEMA",
                "Live preflight admission returned invalid metadata")
        return replace(wire, metadata={**wire.metadata, "live_cost_admission": decision})

    def _send(self, request: WireRequest) -> TransportResponse:
        try:
            response = self.transport.send(request.method, request.path, request.body,
                                           self.settings.request_timeout_seconds)
        except ProviderAdapterError:
            raise
        except TimeoutError:
            raise ProviderAdapterError("OPENAI_TIMEOUT", "OpenAI request timed out", retryable=True) from None
        except Exception:
            raise ProviderAdapterError("OPENAI_TRANSPORT_ERROR", "OpenAI transport failed") from None
        if type(response) is not TransportResponse or type(response.status) is not int or type(response.body) is not bytes:
            raise ProviderAdapterError("OPENAI_TRANSPORT_SCHEMA", "Transport response is invalid")
        if len(response.body) > self.settings.max_response_bytes:
            raise ProviderAdapterError("OPENAI_RESPONSE_TOO_LARGE", "OpenAI response exceeded the local byte cap")
        return response

    @staticmethod
    def _response_text(response):
        try:
            return response.body.decode("utf-8", "strict")
        except UnicodeDecodeError:
            return None

    def _parse_envelope(self, response):
        raw = self._response_text(response)
        if raw is None:
            raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider response is not valid UTF-8")
        try:
            value = _strict_json(raw)
        except (json.JSONDecodeError, ValueError, RecursionError):
            raise ProviderAdapterError("OPENAI_RESPONSE_JSON", "Provider response is not valid JSON") from None
        if type(value) is not dict:
            raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider response envelope is invalid")
        return raw, value

    @staticmethod
    def _caught_error(exc):
        if isinstance(exc, ProviderAdapterError):
            return ErrorInfo(exc.code, str(exc), exc.retryable)
        if isinstance(exc, ContractError):
            return ErrorInfo("OPENAI_RESPONSE_SCHEMA", "Provider response violates the adapter contract")
        return ErrorInfo("OPENAI_RESPONSE_SCHEMA", "Provider response violates the adapter contract")


class OpenAIModelProvider(_OpenAIBase):
    """Chat Completions adapter. Gateway calls prepare_request then invoke_prepared."""

    def __init__(self, config: LabConfig, transport: HTTPTransport | None = None, *,
                 preflight_admission=None):
        super().__init__(config, transport, preflight_admission=preflight_admission)

    def prepare_request(self, request: ModelRequest) -> WireRequest:
        if type(request) is not ModelRequest or request.provider != "openai" or request.model != self.config.model:
            raise ProviderAdapterError("MODEL_NOT_CONFIGURED", "Request model differs from OpenAI configuration")
        if request.parameters.max_output_tokens > self.settings.max_generation_output_tokens:
            raise ProviderAdapterError("OPENAI_OUTPUT_CAP", "Requested output exceeds the local generation cap")
        body_value = {"model": request.model,
            "messages": [{"role": item.role, "content": item.content} for item in request.messages],
            "max_completion_tokens": request.parameters.max_output_tokens,
            "n": self.settings.number_of_completions,
            "stream": self.settings.streaming}
        if self.settings.reasoning_effort is not None:
            body_value["reasoning_effort"] = self.settings.reasoning_effort
        if self.settings.transport_mode == "https":
            # Include the selected Standard tier before every wire-derived limit,
            # estimate, fingerprint and admission decision.
            body_value["service_tier"] = "default"
        if self.settings.json_mode:
            body_value["response_format"] = {"type": "json_object"}
        if self.settings.send_temperature:
            body_value["temperature"] = request.parameters.temperature
        if self.settings.send_seed and request.parameters.seed is not None:
            body_value["seed"] = request.parameters.seed
        if self.settings.store_response is not None:
            body_value["store"] = self.settings.store_response
        body = _json_bytes(body_value)
        body_length = len(body)
        if body_length > self.settings.max_generation_body_bytes:
            raise ProviderAdapterError("OPENAI_BODY_CAP", "Generation request exceeds the local body cap")
        input_estimate = body_length + 512
        output_tokens = request.parameters.max_output_tokens
        if input_estimate + output_tokens + self.settings.context_safety_margin_tokens > self.settings.model_context_window_tokens:
            raise ProviderAdapterError("OPENAI_CONTEXT_CAP", "Generation request exceeds the conservative context estimate")
        metadata = {"adapter_version": OPENAI_ADAPTER_VERSION,
            "transport_mode": self.settings.transport_mode,
            "method": "POST", "path": "/v1/chat/completions", "model": request.model,
            "body_sha256": hashlib.sha256(body).hexdigest(), "body_bytes": body_length,
            "generation_parameters": {"max_completion_tokens": output_tokens,
                "reasoning_effort": (self.settings.reasoning_effort if
                    self.settings.reasoning_effort is not None else "omitted_by_config"),
                "response_format": "json_object" if self.settings.json_mode else "provider_default",
                "temperature": request.parameters.temperature if self.settings.send_temperature else "omitted_by_config",
                "seed": request.parameters.seed if self.settings.send_seed else "omitted_by_config"},
            "token_estimate": {"method": "utf8-request-body-bytes-plus-512-framing-v1",
                "input_tokens": input_estimate, "output_allowance": output_tokens,
                "safety_margin_tokens": self.settings.context_safety_margin_tokens,
                "context_window_tokens": self.settings.model_context_window_tokens},
            "pricing": {"table_version": "openai-price-reference-2026-11-05-v1",
                "lookup_date": OPENAI_PRICE_DATE,
                "input_usd_per_million_tokens": GENERATION_MODEL_RATES_USD_PER_MILLION[request.model][0],
                "output_usd_per_million_tokens": GENERATION_MODEL_RATES_USD_PER_MILLION[request.model][1]}}
        if self.settings.transport_mode == "https":
            metadata["requested_service_tier"] = "default"
        return self._admitted_wire(WireRequest("POST", "/v1/chat/completions", body, metadata), "generation")

    def invoke_prepared(self, prepared: WireRequest) -> ProviderOutcome:
        raw = None
        metadata = dict(prepared.metadata)
        try:
            response = self._send(prepared)
            raw = self._response_text(response)
            metadata["http_status"] = response.status
            metadata["response_bytes"] = len(response.body)
            metadata["response_sha256"] = hashlib.sha256(response.body).hexdigest()
            metadata["transport_delivery_confirmed"] = True
            if response.status < 200 or response.status >= 300:
                return ProviderOutcome(error=_error_for_status(response.status), raw_response=raw,
                                       redaction_literals=self._secret_literals(), metadata=metadata)
            raw, envelope = self._parse_envelope(response)
            tier_error = None
            service_tier = None
            if self.settings.transport_mode == "https":
                try:
                    service_tier = _read_generation_service_tier(envelope, metadata)
                except ProviderAdapterError as exc:
                    tier_error = exc
            usage = _read_generation_usage(envelope, metadata)
            if self.settings.transport_mode == "https":
                metadata["cost_usd"] = None
                if tier_error is not None:
                    raise tier_error
                if service_tier is not None and service_tier != "default":
                    raise ProviderAdapterError("OPENAI_SERVICE_TIER_MISMATCH",
                        "Provider reported a service tier other than the requested default tier")
                if service_tier == "default":
                    metadata["cost_usd"] = self._generation_cost(usage, metadata.get("pricing"))
            else:
                metadata["cost_usd"] = self._generation_cost(usage, metadata.get("pricing"))
            returned_model = _provider_text(envelope.get("model"), field_name="model")
            metadata["returned_model"] = returned_model
            if returned_model != self.config.model:
                raise ProviderAdapterError("MODEL_IDENTITY_MISMATCH", "Provider returned a different model identity")
            choices = envelope.get("choices")
            if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
                raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider response must contain one choice")
            choice = choices[0]
            if type(choice.get("index")) is not int or choice["index"] != 0:
                raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider choice index is invalid")
            message = choice.get("message")
            if type(message) is not dict:
                raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider response message is missing")
            if message.get("role") != "assistant":
                raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider message role is invalid")
            if message.get("tool_calls") or message.get("function_call") or choice.get("finish_reason") == "tool_calls":
                raise ProviderAdapterError("OPENAI_UNEXPECTED_TOOL_CALL", "Provider returned an unexpected tool call")
            finish = choice.get("finish_reason")
            if type(finish) is not str or finish not in ("stop", "length", "content_filter"):
                raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider finish reason is missing or unsupported")
            metadata["finish_reason"] = finish
            refusal = message.get("refusal")
            if refusal is not None and type(refusal) is not str:
                raise ProviderAdapterError("OPENAI_RESPONSE_SCHEMA", "Provider refusal field is invalid")
            if type(refusal) is str and refusal:
                _provider_text(refusal, field_name="refusal")
                metadata.update({"provider_refusal": True,
                    "provider_refusal_reason_code": "PROVIDER_REFUSAL"})
                return ProviderOutcome(refusal_reason_code="PROVIDER_REFUSAL", raw_response=raw,
                    redaction_literals=self._secret_literals(), metadata=metadata)
            if finish == "content_filter":
                metadata.update({"provider_refusal": True,
                    "provider_refusal_reason_code": "PROVIDER_CONTENT_FILTER"})
                return ProviderOutcome(refusal_reason_code="PROVIDER_CONTENT_FILTER", raw_response=raw,
                    redaction_literals=self._secret_literals(), metadata=metadata)
            content = message.get("content")
            if finish == "length":
                _provider_text(content, field_name="message content")
                raise ProviderAdapterError("OPENAI_OUTPUT_TRUNCATED", "Provider output reached its completion limit")
            content = _provider_text(content, field_name="message content")
            result = ModelResult("openai", self.config.model, content, usage, "stop")
            return ProviderOutcome(result=result, raw_response=raw,
                redaction_literals=self._secret_literals(), metadata=metadata)
        except Exception as exc:
            error = self._caught_error(exc)
            return ProviderOutcome(error=error, raw_response=raw,
                redaction_literals=self._secret_literals(), metadata=metadata)

    def _generation_cost(self, usage, pricing):
        if usage is None or usage.input_tokens is None or usage.output_tokens is None:
            return None
        if (type(pricing) is not dict or
                pricing.get("table_version") != "openai-price-reference-2026-11-05-v1" or
                type(pricing.get("input_usd_per_million_tokens")) not in (int, float) or
                type(pricing.get("output_usd_per_million_tokens")) not in (int, float)):
            return None
        return (usage.input_tokens * pricing["input_usd_per_million_tokens"] +
                usage.output_tokens * pricing["output_usd_per_million_tokens"]) / 1_000_000

    @staticmethod
    def _secret_literals():
        key = os.environ.get("OPENAI_API_KEY")
        return (key,) if key else ()

    def generate(self, request):
        prepared = self.prepare_request(request)
        outcome = self.invoke_prepared(prepared)
        if outcome.error:
            raise ProviderAdapterError(outcome.error.code, outcome.error.message,
                                       retryable=outcome.error.retryable)
        if outcome.refusal_reason_code is not None:
            raise ProviderAdapterError(outcome.refusal_reason_code,
                                       "OpenAI declined to provide a completion")
        return outcome.result


class OpenAIEmbeddingProvider(_OpenAIBase):
    """Embeddings adapter with response-index mapping and no splitting or retry."""

    def __init__(self, config: LabConfig, profile: EmbeddingProfile, transport: HTTPTransport | None = None,
                 *, preflight_admission=None):
        if type(profile) is not EmbeddingProfile or profile.provider != "openai":
            raise ContractError("OpenAI embedding provider requires an OpenAI profile")
        if config.max_embedding_dimension < profile.dimension:
            raise ContractError("Configured embedding dimension cap is too low")
        super().__init__(config, transport, preflight_admission=preflight_admission)
        self.profile = profile

    def prepare_request(self, request: EmbeddingRequest) -> WireRequest:
        if type(request) is not EmbeddingRequest or request.profile != self.profile:
            raise ProviderAdapterError("EMBEDDING_PROFILE_MISMATCH", "Embedding profile differs from provider configuration")
        settings = self.settings
        if len(request.inputs) > settings.max_embedding_inputs_per_request:
            raise ProviderAdapterError("OPENAI_EMBEDDING_COUNT_CAP", "Embedding request exceeds the local input count cap")
        encoded = [item.text.encode("utf-8") for item in request.inputs]
        if any(len(value) > settings.max_embedding_input_bytes for value in encoded):
            raise ProviderAdapterError("OPENAI_EMBEDDING_INPUT_CAP", "An embedding input exceeds the local byte cap")
        total = sum(map(len, encoded))
        if total > settings.max_embedding_batch_bytes:
            raise ProviderAdapterError("OPENAI_EMBEDDING_BATCH_CAP", "Embedding batch exceeds the local aggregate byte cap")
        body = _json_bytes({"model": self.profile.model, "input": [item.text for item in request.inputs],
            "encoding_format": "float", "dimensions": self.profile.dimension})
        if len(body) > settings.max_embedding_body_bytes:
            raise ProviderAdapterError("OPENAI_BODY_CAP", "Embedding request exceeds the local body cap")
        input_estimate = len(body) + 512
        if input_estimate + settings.context_safety_margin_tokens > settings.model_context_window_tokens:
            raise ProviderAdapterError("OPENAI_CONTEXT_CAP", "Embedding request exceeds the conservative context estimate")
        metadata = {"adapter_version": OPENAI_ADAPTER_VERSION,
            "transport_mode": settings.transport_mode,
            "method": "POST", "path": "/v1/embeddings", "model": self.profile.model,
            "dimension": self.profile.dimension, "role": request.role,
            "profile_fingerprint": self.profile.fingerprint,
            "prefix_policy": {"document_prefix": "", "query_prefix": ""},
            "body_sha256": hashlib.sha256(body).hexdigest(), "body_bytes": len(body),
            "token_estimate": {"method": "utf8-request-body-bytes-plus-512-framing-v1",
                "input_tokens": input_estimate, "output_allowance": 0,
                "safety_margin_tokens": settings.context_safety_margin_tokens,
                "context_window_tokens": settings.model_context_window_tokens},
            "pricing": {"table_version": "openai-price-reference-2026-11-05-v1",
                "lookup_date": OPENAI_PRICE_DATE,
                "input_usd_per_million_tokens": EMBEDDING_INPUT_USD_PER_MILLION,
                "output_usd_per_million_tokens": None}}
        return self._admitted_wire(WireRequest("POST", "/v1/embeddings", body, metadata), "embedding")

    def invoke_prepared(self, prepared: WireRequest, request: EmbeddingRequest) -> ProviderOutcome:
        raw = None
        metadata = dict(prepared.metadata)
        try:
            response = self._send(prepared)
            raw = self._response_text(response)
            metadata.update({"http_status": response.status, "response_bytes": len(response.body),
                             "response_sha256": hashlib.sha256(response.body).hexdigest(),
                             "transport_delivery_confirmed": True})
            if response.status < 200 or response.status >= 300:
                return ProviderOutcome(error=_error_for_status(response.status), raw_response=raw,
                    redaction_literals=self._secret_literals(), metadata=metadata)
            raw, envelope = self._parse_envelope(response)
            usage = _read_embedding_usage(envelope, metadata)
            metadata["cost_usd"] = None if usage is None or usage.input_tokens is None else (
                usage.input_tokens * EMBEDDING_INPUT_USD_PER_MILLION / 1_000_000)
            returned_model = _provider_text(envelope.get("model"), field_name="embedding model")
            metadata["returned_model"] = returned_model
            if returned_model != self.profile.model:
                raise ProviderAdapterError("EMBEDDING_MODEL_MISMATCH", "Provider returned a different embedding model")
            data = envelope.get("data")
            if type(data) is not list or len(data) != len(request.inputs):
                raise ProviderAdapterError("EMBEDDING_RESPONSE_SCHEMA", "Embedding response item count differs")
            mapped = [None] * len(request.inputs)
            for row in data:
                if type(row) is not dict or type(row.get("index")) is not int:
                    raise ProviderAdapterError("EMBEDDING_RESPONSE_SCHEMA", "Embedding response index is invalid")
                index = row["index"]
                if not 0 <= index < len(mapped) or mapped[index] is not None:
                    raise ProviderAdapterError("EMBEDDING_RESPONSE_SCHEMA", "Embedding response index is duplicate or out of range")
                vector = row.get("embedding")
                if type(vector) is not list or len(vector) != self.profile.dimension:
                    raise ProviderAdapterError("EMBEDDING_RESPONSE_SCHEMA", "Embedding vector dimension differs")
                try:
                    mapped[index] = checked_vector(vector)
                except ContractError:
                    raise ProviderAdapterError("EMBEDDING_RESPONSE_SCHEMA", "Embedding vector is not finite and nonzero") from None
            if any(item is None for item in mapped):
                raise ProviderAdapterError("EMBEDDING_RESPONSE_SCHEMA", "Embedding response index is missing")
            items = tuple(EmbeddedItem(request.inputs[index].input_id,
                request.inputs[index].fingerprint, mapped[index]) for index in range(len(mapped)))
            result = EmbeddingResult("openai", self.profile.model, None, self.profile.fingerprint,
                self.profile.dimension, items, usage)
            return ProviderOutcome(result=result, raw_response=raw,
                redaction_literals=self._secret_literals(), metadata=metadata)
        except Exception as exc:
            error = self._caught_error(exc)
            return ProviderOutcome(error=error, raw_response=raw,
                redaction_literals=self._secret_literals(), metadata=metadata)

    @staticmethod
    def _secret_literals():
        key = os.environ.get("OPENAI_API_KEY")
        return (key,) if key else ()

    def embed(self, request):
        prepared = self.prepare_request(request)
        outcome = self.invoke_prepared(prepared, request)
        if outcome.error:
            raise ProviderAdapterError(outcome.error.code, outcome.error.message,
                                       retryable=outcome.error.retryable)
        return outcome.result


def provider_error_info(exc: ProviderAdapterError) -> ErrorInfo:
    return ErrorInfo(exc.code, str(exc), exc.retryable)


def response_text_for_trace(body: bytes, max_bytes: int) -> str | None:
    """Bounded UTF-8 envelope for trace; invalid binary responses are not copied."""
    if len(body) > max_bytes:
        return None
    try:
        return body.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None
