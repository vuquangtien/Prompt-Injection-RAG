"""Explicit embedding contracts, independent of text-generation requests."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from .models import ContractError, canonical, freeze, hash_value, identifier, integer, nonempty, sha256


def _text(value, name):
    nonempty(value, name)
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ContractError("Embedding text must be valid Unicode") from None


@dataclass(frozen=True, slots=True)
class EmbeddingProfile:
    provider: str = "mock"
    model: str = "mock-vector-v1"
    revision: str | None = "r1"
    dimension: int = 3
    preprocess_version: str = "identity-v1"
    document_prefix: str = "document: "
    query_prefix: str = "query: "
    normalization: str = "scaled-l2-f64-v1"

    def __post_init__(self):
        if self.provider not in ("mock", "openai"):
            raise ContractError("Unsupported embedding provider")
        identifier(self.model, "embedding model")
        if self.provider == "mock":
            identifier(self.revision, "embedding revision")
        elif (self.model != "text-embedding-3-small" or self.revision is not None or
              self.dimension != 1536 or self.document_prefix != "" or self.query_prefix != ""):
            raise ContractError("OpenAI embedding profile must use the approved model, dimension and explicit empty prefixes")
        integer(self.dimension, "dimension", 1)
        if self.dimension > 4096:
            raise ContractError("Embedding dimension exceeds the supported bound")
        if self.preprocess_version != "identity-v1" or self.normalization != "scaled-l2-f64-v1":
            raise ContractError("Unsupported embedding preprocessing or normalization")
        for value in (self.document_prefix, self.query_prefix):
            if type(value) is not str or len(value) > 128:
                raise ContractError("Role prefixes must be bounded strings")
            try:
                value.encode("utf-8")
            except UnicodeError:
                raise ContractError("Invalid role prefix Unicode") from None

    def snapshot(self):
        return freeze({key: getattr(self, key) for key in ("provider", "model", "revision", "dimension",
            "preprocess_version", "document_prefix", "query_prefix", "normalization")})

    @property
    def fingerprint(self):
        return sha256(canonical(self.snapshot()))


@dataclass(frozen=True, slots=True)
class EmbeddingInput:
    input_id: str
    text: str
    fingerprint: str = field(init=False)

    def __post_init__(self):
        identifier(self.input_id, "input_id")
        _text(self.text, "embedding input")
        object.__setattr__(self, "fingerprint", sha256(self.text))

    def snapshot(self):
        return freeze({"input_id": self.input_id, "text": self.text, "fingerprint": self.fingerprint})


@dataclass(frozen=True, slots=True)
class EmbeddingRequest:
    profile: EmbeddingProfile
    role: str
    inputs: tuple[EmbeddingInput, ...]

    def __post_init__(self):
        if type(self.profile) is not EmbeddingProfile or self.role not in ("document", "query"):
            raise ContractError("Invalid embedding profile or role")
        items = tuple(self.inputs)
        if not items or len(items) > 1024 or any(type(item) is not EmbeddingInput for item in items):
            raise ContractError("Embedding inputs must be bounded explicit contracts")
        if len({item.input_id for item in items}) != len(items):
            raise ContractError("Embedding input IDs must be unique within a batch")
        prefix = self.profile.document_prefix if self.role == "document" else self.profile.query_prefix
        if any(not item.text.startswith(prefix) for item in items):
            raise ContractError("Prepared embedding input has the wrong role prefix")
        if self.role == "query" and len(items) != 1:
            raise ContractError("Query embedding accepts one input")
        object.__setattr__(self, "inputs", items)

    @classmethod
    def prepare(cls, profile: EmbeddingProfile, role: str, items):
        if role not in ("document", "query"):
            raise ContractError("Unsupported embedding role")
        prefix = profile.document_prefix if role == "document" else profile.query_prefix
        output = []
        for input_id, text in items:
            _text(text, "unprepared embedding input")
            output.append(EmbeddingInput(input_id, prefix + text))
        return cls(profile, role, tuple(output))

    def snapshot(self):
        return freeze({"kind": "embedding", "schema_version": 1, "profile": self.profile.snapshot(),
            "profile_fingerprint": self.profile.fingerprint, "role": self.role,
            "inputs": tuple(item.snapshot() for item in self.inputs)})


@dataclass(frozen=True, slots=True)
class EmbeddingUsage:
    input_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self):
        for name in ("input_tokens", "total_tokens"):
            value = getattr(self, name)
            if value is not None:
                integer(value, name)
        if self.input_tokens is not None and self.total_tokens is not None and self.input_tokens > self.total_tokens:
            raise ContractError("Invalid embedding token usage")

    def snapshot(self):
        return freeze({"input_tokens": self.input_tokens, "total_tokens": self.total_tokens})


def checked_vector(values):
    values = tuple(values)
    if not values or len(values) > 4096 or any(type(value) not in (int, float) for value in values):
        raise ContractError("Vector must contain bounded numeric values without bool")
    try:
        result = tuple(float(value) for value in values)
    except (OverflowError, ValueError):
        raise ContractError("Vector values cannot be represented safely") from None
    if any(not math.isfinite(value) for value in result) or not any(value != 0.0 for value in result):
        raise ContractError("Vector must be finite and have nonzero norm")
    return result


@dataclass(frozen=True, slots=True)
class EmbeddedItem:
    input_id: str
    input_fingerprint: str
    vector: tuple[float, ...]

    def __post_init__(self):
        identifier(self.input_id, "input_id")
        hash_value(self.input_fingerprint, "input_fingerprint")
        object.__setattr__(self, "vector", checked_vector(self.vector))

    def snapshot(self):
        return freeze({"input_id": self.input_id, "input_fingerprint": self.input_fingerprint,
                       "vector": self.vector})


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    provider: str
    model: str
    revision: str | None
    profile_fingerprint: str
    dimension: int
    items: tuple[EmbeddedItem, ...]
    usage: EmbeddingUsage | None = None

    def __post_init__(self):
        for name in ("provider", "model"):
            identifier(getattr(self, name), name)
        if self.revision is not None:
            identifier(self.revision, "revision")
        hash_value(self.profile_fingerprint, "profile_fingerprint")
        integer(self.dimension, "dimension", 1)
        items = tuple(self.items)
        if not items or len(items) > 1024 or any(type(item) is not EmbeddedItem for item in items):
            raise ContractError("Invalid embedded item contracts")
        if any(len(item.vector) != self.dimension for item in items):
            raise ContractError("Embedding vector dimension differs from its result")
        if self.usage is not None and type(self.usage) is not EmbeddingUsage:
            raise ContractError("Embedding usage must be explicit or unknown")
        object.__setattr__(self, "items", items)

    def snapshot(self):
        return freeze({"kind": "embedding", "provider": self.provider, "model": self.model,
            "revision": self.revision, "profile_fingerprint": self.profile_fingerprint,
            "dimension": self.dimension, "items": tuple(item.snapshot() for item in self.items),
            "usage": self.usage.snapshot() if self.usage is not None else None})
