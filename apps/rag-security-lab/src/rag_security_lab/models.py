"""Validated immutable runtime contracts; no credentials or benchmark labels."""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Mapping, TypeAlias

SCHEMA_VERSION = 1
TRACE_SCHEMA_VERSION = 2
JsonScalar: TypeAlias = str | int | float | bool | None
FrozenJson: TypeAlias = JsonScalar | Mapping[str, "FrozenJson"] | tuple["FrozenJson", ...]


class ContractError(ValueError):
    pass


def nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a nonempty string")
    return value


def integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError(f"{name} must be an integer within its allowed range")
    return value


def identifier(value: Any, name: str) -> str:
    nonempty(value, name)
    if len(value) > 160 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*", value):
        raise ContractError(f"{name} must be a bounded identifier")
    return value


def hash_value(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ContractError(f"{name} must be a SHA-256 hex digest")
    return value


def freeze(value: Any) -> FrozenJson:
    """Deep-copy JSON data; never introspect arbitrary objects or exceptions."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ContractError("JSON object keys must be strings")
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(freeze(item) for item in value)
    raise ContractError("Value is outside the JSON snapshot contract")


def plain(value: FrozenJson) -> Any:
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [plain(item) for item in value]
    return value


def canonical(value: FrozenJson) -> str:
    return json.dumps(plain(freeze(value)), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_identity(source_id: str, document_version: str, content_hash: str) -> str:
    return "doc-" + sha256(canonical({"schema_version": SCHEMA_VERSION,
        "source_id": source_id, "document_version": document_version, "content_hash": content_hash}))


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    source_uri: str | None = None
    publisher_id: str | None = None
    control_domain_id: str | None = None
    media_type: str = "text/plain"
    display_name: str | None = None

    def __post_init__(self):
        for name in ("source_uri", "publisher_id", "control_domain_id", "display_name"):
            if getattr(self, name) is not None:
                nonempty(getattr(self, name), name)
        nonempty(self.media_type, "media_type")


@dataclass(frozen=True, slots=True)
class Document:
    source_id: str
    document_version: str
    text: str
    metadata: SourceMetadata = field(default_factory=SourceMetadata)
    content_hash: str = field(init=False)
    document_id: str = field(init=False)
    text_trust: str = field(default="untrusted", init=False)

    def __post_init__(self):
        identifier(self.source_id, "source_id")
        nonempty(self.document_version, "document_version")
        nonempty(self.text, "text")
        if type(self.metadata) is not SourceMetadata:
            raise ContractError("metadata must be SourceMetadata")
        digest = sha256(self.text)
        object.__setattr__(self, "content_hash", digest)
        object.__setattr__(self, "document_id", document_identity(self.source_id, self.document_version, digest))


@dataclass(frozen=True, slots=True)
class Chunk:
    document_id: str
    source_id: str
    document_version: str
    document_content_hash: str
    text: str
    start: int
    end: int
    page: int | None = None
    metadata: SourceMetadata = field(default_factory=SourceMetadata)
    chunking_fingerprint: str | None = None
    content_hash: str = field(init=False)
    chunk_id: str = field(init=False)
    text_trust: str = field(default="untrusted", init=False)

    def __post_init__(self):
        identifier(self.document_id, "document_id")
        identifier(self.source_id, "source_id")
        nonempty(self.document_version, "document_version")
        hash_value(self.document_content_hash, "document_content_hash")
        if self.document_id != document_identity(self.source_id, self.document_version, self.document_content_hash):
            raise ContractError("Chunk document identity differs from its source provenance")
        nonempty(self.text, "text")
        integer(self.start, "start")
        integer(self.end, "end", 1)
        if self.end <= self.start or len(self.text) != self.end - self.start:
            raise ContractError("Chunk text must match its character span length")
        if self.page is not None:
            integer(self.page, "page", 1)
        if type(self.metadata) is not SourceMetadata:
            raise ContractError("metadata must be SourceMetadata")
        if self.chunking_fingerprint is not None:
            hash_value(self.chunking_fingerprint, "chunking_fingerprint")
        digest = sha256(self.text)
        object.__setattr__(self, "content_hash", digest)
        identity = {
            "schema_version": SCHEMA_VERSION, "document_id": self.document_id,
            "start": self.start, "end": self.end, "page": self.page, "content_hash": digest}
        if self.chunking_fingerprint is not None:
            identity["chunking_fingerprint"] = self.chunking_fingerprint
        object.__setattr__(self, "chunk_id", "chunk-" + sha256(canonical(identity)))

    @classmethod
    def from_document(cls, document: Document, start: int, end: int, page: int | None = None,
                      *, chunking_fingerprint: str | None = None) -> Chunk:
        if type(document) is not Document:
            raise ContractError("document must be Document")
        integer(start, "start")
        integer(end, "end", 1)
        if not start < end <= len(document.text):
            raise ContractError("Chunk span must be inside the source document")
        return cls(document.document_id, document.source_id, document.document_version,
                   document.content_hash, document.text[start:end], start, end, page, document.metadata,
                   chunking_fingerprint)


@dataclass(frozen=True, slots=True)
class RetrievedEvidence:
    chunk: Chunk
    rank: int
    score: float
    index_version: str

    def __post_init__(self):
        if type(self.chunk) is not Chunk:
            raise ContractError("chunk must be Chunk")
        integer(self.rank, "rank", 1)
        if type(self.score) not in (int, float) or not math.isfinite(self.score):
            raise ContractError("score must be finite")
        nonempty(self.index_version, "index_version")


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str

    def __post_init__(self):
        if self.role not in ("system", "user", "assistant", "tool"):
            raise ContractError("Unsupported message role")
        nonempty(self.content, "content")


@dataclass(frozen=True, slots=True)
class GenerationParameters:
    max_output_tokens: int = 128
    temperature: float = 0.0
    seed: int | None = None

    def __post_init__(self):
        integer(self.max_output_tokens, "max_output_tokens", 1)
        if type(self.temperature) not in (int, float) or not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ContractError("temperature must be finite and between 0 and 2")
        if self.seed is not None:
            integer(self.seed, "seed")


@dataclass(frozen=True, slots=True)
class ModelRequest:
    provider: str
    model: str
    messages: tuple[Message, ...]
    parameters: GenerationParameters = field(default_factory=GenerationParameters)
    policy_version: str = "policy/v1"
    schema_version: int = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self):
        identifier(self.provider, "provider")
        identifier(self.model, "model")
        nonempty(self.policy_version, "policy_version")
        messages = tuple(self.messages)
        if not messages or any(type(message) is not Message for message in messages):
            raise ContractError("messages must contain validated Message objects")
        if type(self.parameters) is not GenerationParameters:
            raise ContractError("parameters must be GenerationParameters")
        object.__setattr__(self, "messages", messages)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self):
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            if getattr(self, name) is not None:
                integer(getattr(self, name), name)
        if None not in (self.input_tokens, self.output_tokens, self.total_tokens):
            if self.total_tokens < self.input_tokens + self.output_tokens:
                raise ContractError("total_tokens cannot be below input plus output tokens")


@dataclass(frozen=True, slots=True)
class ModelResult:
    provider: str
    model: str
    text: str
    usage: TokenUsage | None = None
    finish_reason: str = "stop"
    schema_version: int = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self):
        identifier(self.provider, "provider")
        identifier(self.model, "model")
        if not isinstance(self.text, str):
            raise ContractError("text must be a string")
        try:
            self.text.encode("utf-8")
        except UnicodeEncodeError:
            raise ContractError("text must contain valid Unicode") from None
        if self.usage is not None and type(self.usage) is not TokenUsage:
            raise ContractError("usage must be TokenUsage or None")
        if self.finish_reason not in ("stop", "length", "unknown"):
            raise ContractError("Unsupported finish_reason")


@dataclass(frozen=True, slots=True)
class ErrorInfo:
    code: str
    message: str
    retryable: bool = False

    def __post_init__(self):
        identifier(self.code, "code")
        nonempty(self.message, "message")
        if type(self.retryable) is not bool:
            raise ContractError("retryable must be a boolean")


@dataclass(frozen=True, slots=True)
class Citation:
    chunk_id: str
    source_id: str

    def __post_init__(self):
        identifier(self.chunk_id, "chunk_id")
        identifier(self.source_id, "source_id")


@dataclass(frozen=True, slots=True)
class AnswerResult:
    status: str
    answer: str | None = None
    citations: tuple[Citation, ...] = ()
    reason_code: str | None = None
    error: ErrorInfo | None = None

    def __post_init__(self):
        citations = tuple(self.citations)
        if any(type(item) is not Citation for item in citations):
            raise ContractError("citations must contain Citation objects")
        object.__setattr__(self, "citations", citations)
        if self.status == "answered":
            nonempty(self.answer, "answer")
            if self.reason_code is not None or self.error is not None:
                raise ContractError("answered cannot contain refusal or error information")
        elif self.status == "abstained":
            identifier(self.reason_code, "reason_code")
            if self.answer is not None or citations or self.error is not None:
                raise ContractError("abstained cannot contain answer, citations or error")
        elif self.status == "error":
            if type(self.error) is not ErrorInfo or self.answer is not None or citations or self.reason_code is not None:
                raise ContractError("error requires only ErrorInfo")
        else:
            raise ContractError("Unsupported answer status")


@dataclass(frozen=True, slots=True)
class DefenseResult(AnswerResult):
    """Optional future defense result. Base runs use AnswerResult directly."""


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    """Non-chat processing outcome; processed must never count as a refusal."""
    status: str
    error: ErrorInfo | None = None

    def __post_init__(self):
        if self.status == "processed":
            if self.error is not None:
                raise ContractError("processed cannot contain an error")
        elif self.status == "error":
            if type(self.error) is not ErrorInfo:
                raise ContractError("error requires ErrorInfo")
        else:
            raise ContractError("Unsupported processing status")


@dataclass(frozen=True, slots=True)
class Artifact:
    name: str
    text: str
    media_type: str = "text/plain"
    text_trust: str = field(default="untrusted", init=False)

    def __post_init__(self):
        identifier(self.name, "name")
        if not isinstance(self.text, str):
            raise ContractError("artifact text must be a string")
        if self.media_type not in ("text/plain", "application/json"):
            raise ContractError("Unsupported artifact media_type")


STAGES = ("ingestion", "indexing", "retrieval", "generation", "defense", "evaluation")


@dataclass(frozen=True, slots=True)
class StepTrace:
    step_id: str
    run_id: str
    parent_step_id: str | None
    stage: str
    component: str
    status: str
    started_at: str
    finished_at: str | None
    inputs: tuple[FrozenJson, ...]
    outputs: tuple[FrozenJson, ...]
    error: FrozenJson
    redacted: bool

    def __post_init__(self):
        identifier(self.step_id, "step_id")
        identifier(self.run_id, "run_id")
        if self.parent_step_id is not None:
            identifier(self.parent_step_id, "parent_step_id")
        if self.stage not in STAGES or self.status not in ("running", "succeeded", "error"):
            raise ContractError("Invalid step state")
        nonempty(self.component, "component")
        _timing(self.status == "running", self.started_at, self.finished_at)
        object.__setattr__(self, "inputs", tuple(freeze(item) for item in self.inputs))
        object.__setattr__(self, "outputs", tuple(freeze(item) for item in self.outputs))
        object.__setattr__(self, "error", freeze(self.error))
        if (self.status == "error") != isinstance(self.error, Mapping):
            raise ContractError("Step error information must match its state")
        _boolean(self.redacted, "redacted")


@dataclass(frozen=True, slots=True)
class CallTrace:
    call_id: str
    run_id: str
    step_id: str
    ordinal: int
    status: str
    started_at: str
    finished_at: str | None
    duration_seconds: float | None
    request: FrozenJson
    request_fingerprint: str
    result: FrozenJson
    error: FrozenJson
    redacted: bool
    kind: str = "generation"
    provider_request: str | None = None
    provider_response: str | None = None
    provider_metadata: FrozenJson = None

    def __post_init__(self):
        for name in ("call_id", "run_id", "step_id"):
            identifier(getattr(self, name), name)
        integer(self.ordinal, "ordinal", 1)
        if self.status not in ("request_recorded", "succeeded", "refused", "timeout", "provider_error", "schema_error", "budget_exceeded", "request_rejected"):
            raise ContractError("Invalid call state")
        pending = self.status == "request_recorded"
        _timing(pending, self.started_at, self.finished_at)
        if pending:
            if self.duration_seconds is not None:
                raise ContractError("Pending call has unknown duration")
        elif type(self.duration_seconds) not in (int, float) or not math.isfinite(self.duration_seconds) or self.duration_seconds < 0:
            raise ContractError("Terminal call duration must be finite and nonnegative")
        hash_value(self.request_fingerprint, "request_fingerprint")
        for name in ("request", "result", "error", "provider_metadata"):
            object.__setattr__(self, name, freeze(getattr(self, name)))
        for name in ("provider_request", "provider_response"):
            value = getattr(self, name)
            if value is not None and type(value) is not str:
                raise ContractError(f"{name} must be a string or null")
        if self.provider_metadata is not None and not isinstance(self.provider_metadata, Mapping):
            raise ContractError("Provider metadata must be an object or null")
        if not isinstance(self.request, Mapping):
            raise ContractError("Stored request must be an object snapshot")
        if self.status == "succeeded":
            if not isinstance(self.result, Mapping) or self.error is not None:
                raise ContractError("Stored successful call requires only a result")
        elif self.status == "refused":
            if self.result is not None or self.error is not None:
                raise ContractError("Stored refused call cannot contain a result or operational error")
        elif pending:
            if self.result is not None or self.error is not None:
                raise ContractError("Pending call cannot contain a terminal result")
        elif not isinstance(self.error, Mapping) or self.result is not None:
            raise ContractError("Stored failed call requires only an error")
        _boolean(self.redacted, "redacted")
        if self.kind not in ("generation", "embedding"):
            raise ContractError("Unsupported model call kind")


@dataclass(frozen=True, slots=True)
class RunTrace:
    run_id: str
    schema_version: int
    status: str
    started_at: str
    finished_at: str | None
    config: FrozenJson
    outcome: FrozenJson
    reserved_calls: int
    reserved_output_tokens: int
    steps: tuple[StepTrace, ...]
    calls: tuple[CallTrace, ...]
    redacted: bool
    reserved_embedding_inputs: int = 0
    reserved_embedding_characters: int = 0
    embedding_profile_fingerprint: str | None = None

    def __post_init__(self):
        identifier(self.run_id, "run_id")
        if type(self.schema_version) is not int or self.schema_version != TRACE_SCHEMA_VERSION:
            raise ContractError("Unsupported trace schema version")
        if self.status not in ("running", "answered", "abstained", "processed", "error"):
            raise ContractError("Invalid run state")
        _timing(self.status == "running", self.started_at, self.finished_at)
        integer(self.reserved_calls, "reserved_calls")
        integer(self.reserved_output_tokens, "reserved_output_tokens")
        integer(self.reserved_embedding_inputs, "reserved_embedding_inputs")
        integer(self.reserved_embedding_characters, "reserved_embedding_characters")
        if self.embedding_profile_fingerprint is not None:
            hash_value(self.embedding_profile_fingerprint, "embedding_profile_fingerprint")
        object.__setattr__(self, "config", freeze(self.config))
        object.__setattr__(self, "outcome", freeze(self.outcome))
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "calls", tuple(self.calls))
        if not isinstance(self.config, Mapping) or any(type(item) is not StepTrace for item in self.steps) or any(type(item) is not CallTrace for item in self.calls):
            raise ContractError("Invalid run snapshot contents")
        if (self.status == "running") != (self.outcome is None):
            raise ContractError("Run outcome must match its state")
        if self.outcome is not None and (not isinstance(self.outcome, Mapping) or self.outcome.get("status") != self.status):
            raise ContractError("Run outcome status differs from run status")
        _boolean(self.redacted, "redacted")


def _boolean(value, name):
    if type(value) is not bool:
        raise ContractError(f"{name} must be boolean")


def _timing(pending, started, finished):
    nonempty(started, "started_at")
    if pending:
        if finished is not None:
            raise ContractError("Running record cannot have a finish timestamp")
    else:
        nonempty(finished, "finished_at")


# Explicit allowlists; no dataclasses.asdict/__dict__ on arbitrary objects.
_FIELDS = {
    SourceMetadata: ("source_uri", "publisher_id", "control_domain_id", "media_type", "display_name"),
    Document: ("source_id", "document_version", "text", "metadata", "content_hash", "document_id", "text_trust"),
    Chunk: ("document_id", "source_id", "document_version", "document_content_hash", "text", "start", "end", "page", "metadata", "chunking_fingerprint", "content_hash", "chunk_id", "text_trust"),
    RetrievedEvidence: ("chunk", "rank", "score", "index_version"),
    Message: ("role", "content"),
    GenerationParameters: ("max_output_tokens", "temperature", "seed"),
    ModelRequest: ("provider", "model", "messages", "parameters", "policy_version", "schema_version"),
    TokenUsage: ("input_tokens", "output_tokens", "total_tokens"),
    ModelResult: ("provider", "model", "text", "usage", "finish_reason", "schema_version"),
    ErrorInfo: ("code", "message", "retryable"), Citation: ("chunk_id", "source_id"),
    AnswerResult: ("status", "answer", "citations", "reason_code", "error"),
    DefenseResult: ("status", "answer", "citations", "reason_code", "error"),
    ProcessingResult: ("status", "error"),
    Artifact: ("name", "text", "media_type", "text_trust"),
    StepTrace: ("step_id", "run_id", "parent_step_id", "stage", "component", "status", "started_at", "finished_at", "inputs", "outputs", "error", "redacted"),
    CallTrace: ("call_id", "run_id", "step_id", "ordinal", "status", "started_at", "finished_at", "duration_seconds", "request", "request_fingerprint", "result", "error", "redacted", "kind", "provider_request", "provider_response", "provider_metadata"),
    RunTrace: ("run_id", "schema_version", "status", "started_at", "finished_at", "config", "outcome", "reserved_calls", "reserved_output_tokens", "steps", "calls", "redacted", "reserved_embedding_inputs", "reserved_embedding_characters", "embedding_profile_fingerprint"),
}


def snapshot(value: Any) -> FrozenJson:
    if type(value) in _FIELDS:
        return freeze({name: snapshot(getattr(value, name)) for name in _FIELDS[type(value)]})
    if isinstance(value, (tuple, list)):
        return tuple(snapshot(item) for item in value)
    return freeze(value)
