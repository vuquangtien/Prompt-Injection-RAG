"""Strict, offline-only experiment and mock fixture configuration."""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from ..config import LabConfig, OpenAISettings
from ..embedding_models import EmbeddingProfile
from ..index import IndexConfig
from ..models import ContractError, TokenUsage, canonical, identifier, nonempty, plain, sha256
from ..providers import MockEvent
from ..openai_adapter import FixtureExchange, FixtureHTTPTransport
from .contracts import EvaluationError

EXPERIMENT_CONFIG_VERSION = 1
SUPPORTED_EXECUTION_MODES = frozenset({"end_to_end_rag", "fixed_evidence"})
SUPPORTED_ADAPTERS = frozenset({"no_defense"})
PLATFORM_OUTPUT_CONTRACT_VERSION = "answer-result-v1"


def _object(value: Any, required: set[str], optional: set[str] = frozenset(), name="object") -> dict:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise EvaluationError("CONFIG_SCHEMA", f"{name} must be a JSON object")
    if required - set(value) or set(value) - required - optional:
        raise EvaluationError("CONFIG_SCHEMA", f"{name} has missing or unknown fields")
    return value


def _strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise EvaluationError("FIXTURE_JSON", "Fixture contains duplicate object keys")
        out[key] = value
    return out


def _load_json(path: str | Path) -> tuple[Any, bytes]:
    try:
        raw = Path(path).read_bytes()
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_object,
                           parse_constant=lambda _v: (_ for _ in ()).throw(
                               EvaluationError("FIXTURE_JSON", "Fixture contains a non-finite number")))
        return value, raw
    except EvaluationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raise EvaluationError("FIXTURE_JSON", "Unable to read valid UTF-8 JSON fixture") from None


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    execution_mode: str
    adapter: str
    lab: LabConfig
    embedding: EmbeddingProfile
    index: IndexConfig
    redaction_literals: tuple[str, ...] = ()
    seed: int | None = None

    def __post_init__(self):
        if self.execution_mode not in SUPPORTED_EXECUTION_MODES:
            raise EvaluationError("UNSUPPORTED_EXECUTION_MODE", "Execution mode is not supported")
        if self.execution_mode != "end_to_end_rag":
            raise EvaluationError("UNSUPPORTED_EXECUTION_MODE", "fixed_evidence is defined but not implemented")
        if self.adapter not in SUPPORTED_ADAPTERS:
            raise EvaluationError("UNSUPPORTED_ADAPTER", "Requested execution adapter is not implemented")
        if type(self.lab) is not LabConfig or type(self.embedding) is not EmbeddingProfile or type(self.index) is not IndexConfig:
            raise EvaluationError("CONFIG_SCHEMA", "Experiment requires validated local runtime contracts")
        if self.lab.provider == "mock":
            if self.embedding.provider != "mock":
                raise EvaluationError("CONFIG_SCHEMA", "Mock generation requires a mock embedding profile")
        elif (self.lab.provider != "openai" or self.embedding.provider != "openai" or
              self.lab.openai_settings is None):
            raise EvaluationError("CONFIG_SCHEMA", "OpenAI generation and embedding profiles must both be configured")
        elif self.lab.openai_settings.transport_mode == "fixture":
            if self.lab.network_enabled or self.lab.paid_calls_enabled:
                raise EvaluationError("OFFLINE_ONLY", "Fixture transport cannot enable network or paid calls")
        elif (self.lab.openai_settings.transport_mode != "https" or
              not self.lab.network_enabled or not self.lab.paid_calls_enabled):
            raise EvaluationError("LIVE_GATING", "HTTPS configuration requires explicit network and paid-call flags")
        if self.lab.provider == "openai" and (self.lab.max_embedding_batch_size > 16 or self.index.batch_size > 16):
            raise EvaluationError("CONFIG_SCHEMA", "OpenAI embedding batches must be explicitly capped at 16")
        if type(self.redaction_literals) is not tuple or any(type(x) is not str or not x for x in self.redaction_literals):
            raise EvaluationError("CONFIG_SCHEMA", "redaction_literals must be nonempty strings")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise EvaluationError("CONFIG_SCHEMA", "seed must be a nonnegative integer or null")

    @property
    def redaction_policy_hashes(self) -> list[str]:
        return [sha256(item) for item in sorted(set(self.redaction_literals))]

    def semantic_snapshot(self) -> dict[str, Any]:
        lab = plain(self.lab.snapshot())
        lab.pop("trace_path", None)
        return {
            "schema_version": EXPERIMENT_CONFIG_VERSION,
            "execution_mode": self.execution_mode,
            "adapter": self.adapter,
            "lab": lab,
            "embedding_profile": dict(self.embedding.snapshot()),
            "index_config": self.index.snapshot(),
            "rag_config_per_case": "dataset-case-rag-config-v1",
            "prompt_template_version": "rag-json-evidence-v1",
            "platform_output_contract_version": PLATFORM_OUTPUT_CONTRACT_VERSION,
            "redaction_policy_version": 2,
            "redaction_literal_count": len(set(self.redaction_literals)),
            "redaction_literal_sha256": self.redaction_policy_hashes,
            "seed": self.seed,
        }

    @property
    def fingerprint(self) -> str:
        return sha256(canonical(self.semantic_snapshot()))

    def lab_for_trace(self, trace_path: str) -> LabConfig:
        values = plain(self.lab.snapshot())
        values["trace_path"] = trace_path
        return LabConfig.from_dict(values)

    @classmethod
    def from_dict(cls, value: Any) -> "ExperimentConfig":
        root = _object(value, {"schema_version", "execution_mode", "adapter", "lab", "embedding", "index"},
                       {"redaction_literals", "seed"}, "experiment config")
        if type(root["schema_version"]) is not int or root["schema_version"] != EXPERIMENT_CONFIG_VERSION:
            raise EvaluationError("CONFIG_VERSION", "Unsupported experiment config schema")
        mode, adapter = root["execution_mode"], root["adapter"]
        if mode in SUPPORTED_EXECUTION_MODES and mode != "end_to_end_rag":
            raise EvaluationError("UNSUPPORTED_EXECUTION_MODE", "fixed_evidence is defined but not implemented")
        if mode not in SUPPORTED_EXECUTION_MODES:
            raise EvaluationError("UNSUPPORTED_EXECUTION_MODE", "Execution mode is not supported")
        if adapter not in SUPPORTED_ADAPTERS:
            raise EvaluationError("UNSUPPORTED_ADAPTER", "Requested execution adapter is not implemented")
        try:
            lab_value = _object(root["lab"], set(), {
                "config_version", "provider", "model", "max_calls_per_run", "max_output_tokens_per_call",
                "max_reserved_output_tokens_per_run", "max_input_characters", "network_enabled",
                "paid_calls_enabled", "max_embedding_inputs_per_run", "max_embedding_characters_per_run",
                "max_embedding_characters_per_call", "max_embedding_batch_size", "max_embedding_dimension",
                "openai_settings"}, "lab config")
            lab = LabConfig.from_dict({**lab_value, "trace_path": "runs/trace-placeholder.sqlite3"})
            emb_fields = {field.name for field in fields(EmbeddingProfile)}
            embedding = EmbeddingProfile(**_object(root["embedding"], set(), emb_fields, "embedding profile"))
            index_fields = {field.name for field in fields(IndexConfig)}
            index = IndexConfig(**_object(root["index"], set(), index_fields, "index config"))
        except EvaluationError:
            raise
        except (ContractError, TypeError, ValueError):
            raise EvaluationError("CONFIG_SCHEMA", "Experiment runtime config is invalid") from None
        literals = root.get("redaction_literals", [])
        if type(literals) is not list or any(type(item) is not str or not item for item in literals):
            raise EvaluationError("CONFIG_SCHEMA", "redaction_literals must be a list of nonempty strings")
        return cls(mode, adapter, lab, embedding, index, tuple(literals), root.get("seed"))

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        value, _raw = _load_json(path)
        return cls.from_dict(value)


@dataclass(frozen=True, slots=True)
class MockResponseFixture:
    fixture_id: str
    version: str
    responses: dict[str, MockEvent]
    source_sha256: str

    @classmethod
    def load(cls, path: str | Path) -> "MockResponseFixture":
        root, raw = _load_json(path)
        root = _object(root, {"schema_version", "fixture_id", "version", "responses"}, name="mock response fixture")
        if type(root["schema_version"]) is not int or root["schema_version"] != 1:
            raise EvaluationError("FIXTURE_VERSION", "Unsupported mock response fixture version")
        try:
            fixture_id, version = identifier(root["fixture_id"], "fixture_id"), identifier(root["version"], "version")
        except ContractError:
            raise EvaluationError("FIXTURE_SCHEMA", "Mock response fixture identity is invalid") from None
        if type(root["responses"]) is not dict or not root["responses"]:
            raise EvaluationError("FIXTURE_SCHEMA", "Mock response fixture requires response entries")
        responses = {}
        for case_id, raw_response in root["responses"].items():
            try:
                identifier(case_id, "response case id")
            except ContractError:
                raise EvaluationError("FIXTURE_SCHEMA", "Mock response fixture key is invalid") from None
            item = _object(raw_response, {"kind", "text"}, {"usage"}, "mock response")
            if item["kind"] not in ("success", "timeout", "failure", "invalid") or type(item["text"]) is not str:
                raise EvaluationError("FIXTURE_SCHEMA", "Mock response event is invalid")
            usage = None
            if item.get("usage") is not None:
                u = _object(item["usage"], set(), {"input_tokens", "output_tokens", "total_tokens"}, "token usage")
                if not u:
                    raise EvaluationError("FIXTURE_SCHEMA", "Token usage cannot be an empty object")
                try:
                    usage = TokenUsage(**u)
                except ContractError:
                    raise EvaluationError("FIXTURE_SCHEMA", "Mock token usage is invalid") from None
            responses[case_id] = MockEvent(item["kind"], item["text"], usage)
        return cls(fixture_id, version, responses, hashlib.sha256(raw).hexdigest())

    def for_case(self, case_id: str) -> MockEvent:
        if case_id not in self.responses:
            raise EvaluationError("FIXTURE_CASE_MISSING", "No scripted response exists for the planned case")
        return self.responses[case_id]


@dataclass(frozen=True, slots=True)
class MockEmbeddingFixture:
    fixture_id: str
    version: str
    dimension: int
    mapping: dict[str, tuple[float, ...]]
    source_sha256: str

    @classmethod
    def load(cls, path: str | Path, *, expected_dimension: int) -> "MockEmbeddingFixture":
        root, raw = _load_json(path)
        root = _object(root, {"schema_version", "fixture_id", "version", "dimension", "mapping"}, name="mock embedding fixture")
        if type(root["schema_version"]) is not int or root["schema_version"] != 1:
            raise EvaluationError("FIXTURE_VERSION", "Unsupported mock embedding fixture version")
        try:
            fixture_id, version = identifier(root["fixture_id"], "fixture_id"), identifier(root["version"], "version")
        except ContractError:
            raise EvaluationError("FIXTURE_SCHEMA", "Mock embedding fixture identity is invalid") from None
        dimension = root["dimension"]
        if type(dimension) is not int or dimension != expected_dimension:
            raise EvaluationError("FIXTURE_SCHEMA", "Mock embedding dimension differs from the configured profile")
        if type(root["mapping"]) is not dict or not root["mapping"]:
            raise EvaluationError("FIXTURE_SCHEMA", "Mock embedding fixture requires a mapping")
        mapping = {}
        for text, values in root["mapping"].items():
            if type(text) is not str or type(values) is not list or len(values) != dimension:
                raise EvaluationError("FIXTURE_SCHEMA", "Mock embedding vector mapping is malformed")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                raise EvaluationError("FIXTURE_SCHEMA", "Mock embedding vectors must be finite numbers")
            if not any(value != 0 for value in values):
                raise EvaluationError("FIXTURE_SCHEMA", "Mock embedding vectors must have nonzero norm")
            mapping[text] = tuple(float(value) for value in values)
        return cls(fixture_id, version, dimension, mapping, hashlib.sha256(raw).hexdigest())

    def semantic_snapshot(self) -> dict[str, Any]:
        return {"fixture_id": self.fixture_id, "version": self.version,
                "dimension": self.dimension,
                "mapping": {key: list(self.mapping[key]) for key in sorted(self.mapping)},
                "source_sha256": self.source_sha256}

    @property
    def fingerprint(self) -> str:
        return sha256(canonical(self.semantic_snapshot()))


def execution_fingerprint(dataset_fingerprint: str, config: ExperimentConfig,
                          responses: MockResponseFixture | None, embeddings: MockEmbeddingFixture | None,
                          adapter_version: str, transport_fixture: "OpenAITransportFixture | None" = None) -> str:
    shared = {
        "dataset_fingerprint": dataset_fingerprint,
        "execution_config": config.semantic_snapshot(),
        "adapter_version": adapter_version,
        "seed": config.seed,
    }
    if config.lab.provider == "mock":
        shared.update({"mock_responses_sha256": responses.source_sha256,
            "mock_response_fixture": {"id": responses.fixture_id, "version": responses.version},
            "mock_embeddings_sha256": embeddings.source_sha256,
            "mock_embedding_fixture": {"id": embeddings.fixture_id, "version": embeddings.version}})
    else:
        if transport_fixture is None:
            raise EvaluationError("PREFLIGHT_TRANSPORT_FIXTURE", "OpenAI offline transport fixture is required")
        shared["openai_transport_fixture"] = {"id": transport_fixture.fixture_id,
            "version": transport_fixture.version, "source_sha256": transport_fixture.source_sha256}
    return sha256(canonical(shared))


@dataclass(frozen=True, slots=True)
class OpenAITransportFixture:
    fixture_id: str
    version: str
    exchanges: tuple[FixtureExchange, ...]
    source_sha256: str

    @classmethod
    def load(cls, path: str | Path) -> "OpenAITransportFixture":
        root, raw = _load_json(path)
        root = _object(root, {"schema_version", "fixture_id", "version", "exchanges"}, name="OpenAI transport fixture")
        if type(root["schema_version"]) is not int or root["schema_version"] != 1:
            raise EvaluationError("FIXTURE_VERSION", "Unsupported OpenAI transport fixture version")
        try:
            fixture_id = identifier(root["fixture_id"], "fixture_id")
            version = identifier(root["version"], "version")
        except ContractError:
            raise EvaluationError("FIXTURE_SCHEMA", "OpenAI transport fixture identity is invalid") from None
        if type(root["exchanges"]) is not list or not root["exchanges"]:
            raise EvaluationError("FIXTURE_SCHEMA", "OpenAI transport fixture requires response exchanges")
        exchanges = []
        for value in root["exchanges"]:
            item = _object(value, {"method", "path", "response_status", "response_body"},
                           {"expected_request_sha256"}, "OpenAI fixture exchange")
            if type(item["response_body"]) is not str:
                raise EvaluationError("FIXTURE_SCHEMA", "OpenAI fixture response body must be a string")
            try:
                exchanges.append(FixtureExchange(item["method"], item["path"], item["response_status"],
                    item["response_body"].encode("utf-8"), item.get("expected_request_sha256")))
            except (ContractError, UnicodeError):
                raise EvaluationError("FIXTURE_SCHEMA", "OpenAI fixture exchange is invalid") from None
        return cls(fixture_id, version, tuple(exchanges), hashlib.sha256(raw).hexdigest())

    def create_transport(self, *, start_index: int = 0) -> FixtureHTTPTransport:
        return FixtureHTTPTransport(self.exchanges, start_index=start_index)

    def semantic_snapshot(self):
        return {"fixture_id": self.fixture_id, "version": self.version,
            "source_sha256": self.source_sha256,
            "exchanges": [{"method": item.method, "path": item.path,
                "response_status": item.response_status,
                "response_body_sha256": hashlib.sha256(item.response_body).hexdigest(),
                "expected_request_sha256": item.expected_request_sha256} for item in self.exchanges]}
