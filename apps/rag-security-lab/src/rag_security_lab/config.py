"""Versioned configuration; W-002 never enables a live provider."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
from .models import ContractError, FrozenJson, freeze, identifier, integer, plain

CONFIG_VERSION = 1


@dataclass(frozen=True, slots=True)
class OpenAISettings:
    """Versioned OpenAI wire profile. Credentials are intentionally absent."""

    schema_version: int = 1
    transport_mode: str = "fixture"
    request_timeout_seconds: int = 30
    max_response_bytes: int = 1_048_576
    max_embedding_input_bytes: int = 4096
    max_embedding_inputs_per_request: int = 16
    max_embedding_batch_bytes: int = 32768
    max_embedding_body_bytes: int = 65536
    max_generation_body_bytes: int = 16384
    max_generation_output_tokens: int = 1024
    model_context_window_tokens: int = 400_000
    context_safety_margin_tokens: int = 8192
    # None means omit the field from the provider request. Existing plans keep
    # the historical default "none"; the PARSE upstream models use SDK-default
    # wire behavior and therefore explicitly omit reasoning_effort.
    reasoning_effort: str | None = "none"
    json_mode: bool = True
    streaming: bool = False
    number_of_completions: int = 1
    send_temperature: bool = False
    send_seed: bool = False
    # Optional PARSE-era wire compatibility fields. None preserves the
    # historical serialized request/configuration exactly.
    store_response: bool | None = None

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ConfigError("Unsupported OpenAI settings version")
        if self.transport_mode not in ("fixture", "https"):
            raise ConfigError("Unsupported OpenAI transport mode")
        if (self.reasoning_effort not in (None, "none") or type(self.json_mode) is not bool or
                type(self.streaming) is not bool or self.streaming or
                type(self.number_of_completions) is not int or self.number_of_completions != 1):
            raise ConfigError("Unsupported OpenAI generation profile")
        for name, maximum in (
            ("request_timeout_seconds", 300), ("max_response_bytes", 16_777_216),
            ("max_embedding_input_bytes", 4096), ("max_embedding_inputs_per_request", 16),
            ("max_embedding_batch_bytes", 32768), ("max_embedding_body_bytes", 131072),
            ("max_generation_body_bytes", 16384), ("max_generation_output_tokens", 3500),
            ("model_context_window_tokens", 400_000), ("context_safety_margin_tokens", 32_000),
        ):
            integer(getattr(self, name), name, 1)
            if getattr(self, name) > maximum:
                raise ConfigError("OpenAI cap exceeds the approved local maximum")
        if type(self.send_temperature) is not bool or type(self.send_seed) is not bool:
            raise ConfigError("OpenAI parameter policies must be booleans")
        if self.store_response is not None and type(self.store_response) is not bool:
            raise ConfigError("OpenAI response storage policy must be boolean or omitted")

    def snapshot(self) -> FrozenJson:
        value = {name: getattr(self, name) for name in self.__dataclass_fields__
                 if name != "store_response" or self.store_response is not None}
        return freeze(value)


class ConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class LabConfig:
    config_version: int = CONFIG_VERSION
    provider: str = "mock"
    model: str = "mock-v1"
    max_calls_per_run: int = 8
    max_output_tokens_per_call: int = 128
    max_reserved_output_tokens_per_run: int = 1024
    max_input_characters: int = 32768
    network_enabled: bool = False
    paid_calls_enabled: bool = False
    trace_path: str = "runs/trace-v2.sqlite3"
    max_embedding_inputs_per_run: int = 10000
    max_embedding_characters_per_run: int = 1000000
    max_embedding_characters_per_call: int = 65536
    max_embedding_batch_size: int = 64
    max_embedding_dimension: int = 2048
    openai_settings: OpenAISettings | None = None

    def __post_init__(self):
        try:
            if type(self.config_version) is not int or self.config_version != CONFIG_VERSION:
                raise ConfigError("Unsupported config version")
            if self.provider not in ("mock", "openai"):
                raise ConfigError("Unsupported model provider")
            identifier(self.model, "model")
            for name in ("max_calls_per_run", "max_output_tokens_per_call", "max_reserved_output_tokens_per_run", "max_input_characters"):
                integer(getattr(self, name), name, 1)
            if self.max_calls_per_run > 10000 or self.max_reserved_output_tokens_per_run > 100000000:
                raise ConfigError("Budget exceeds W-002 finite safety limits")
            if self.max_output_tokens_per_call > self.max_reserved_output_tokens_per_run:
                raise ConfigError("Per-call output allowance exceeds run allowance")
            for name, upper in (("max_embedding_inputs_per_run", 100000), ("max_embedding_characters_per_run", 100000000),
                                ("max_embedding_characters_per_call", 1048576), ("max_embedding_batch_size", 1024),
                                ("max_embedding_dimension", 4096)):
                integer(getattr(self, name), name, 1)
                if getattr(self, name) > upper:
                    raise ConfigError("Embedding cap exceeds its supported bound")
            if type(self.network_enabled) is not bool or type(self.paid_calls_enabled) is not bool:
                raise ConfigError("Runtime capability flags must be booleans")
            if self.provider == "mock":
                if self.network_enabled or self.paid_calls_enabled or self.openai_settings is not None:
                    raise ConfigError("Mock provider cannot enable network, paid calls or OpenAI settings")
            else:
                if type(self.openai_settings) is not OpenAISettings:
                    raise ConfigError("OpenAI provider requires a validated provider profile")
                if self.openai_settings.transport_mode == "fixture":
                    if self.network_enabled or self.paid_calls_enabled:
                        raise ConfigError("Fixture transport cannot enable network or paid calls")
                elif not self.network_enabled or not self.paid_calls_enabled:
                    raise ConfigError("HTTPS transport requires explicit network and paid-call activation")
                if self.max_embedding_batch_size > self.openai_settings.max_embedding_inputs_per_request:
                    raise ConfigError("Application embedding batch cap exceeds the OpenAI local cap")
                if self.max_output_tokens_per_call > self.openai_settings.max_generation_output_tokens:
                    raise ConfigError("Application output cap exceeds the OpenAI local cap")
                if self.model not in {
                    "gpt-5.4-mini-2026-03-17",
                    "gpt-4.1-mini-2025-04-14",
                    "gpt-4.1-2025-04-14",
                }:
                    raise ConfigError("OpenAI generation model must use an explicitly supported snapshot")
            if not isinstance(self.trace_path, str) or not self.trace_path.strip() or "\x00" in self.trace_path or len(self.trace_path) > 4096 or "://" in self.trace_path:
                raise ConfigError("trace_path must be a bounded local filesystem path")
        except ContractError as exc:
            raise ConfigError(str(exc)) from None

    def snapshot(self) -> FrozenJson:
        value = {
            "config_version": self.config_version, "provider": self.provider, "model": self.model,
            "max_calls_per_run": self.max_calls_per_run,
            "max_output_tokens_per_call": self.max_output_tokens_per_call,
            "max_reserved_output_tokens_per_run": self.max_reserved_output_tokens_per_run,
            "max_input_characters": self.max_input_characters,
            "network_enabled": self.network_enabled, "paid_calls_enabled": self.paid_calls_enabled,
            "trace_path": self.trace_path,
            **{name: getattr(self, name) for name in ("max_embedding_inputs_per_run", "max_embedding_characters_per_run",
                "max_embedding_characters_per_call", "max_embedding_batch_size", "max_embedding_dimension")},
        }
        # Preserve byte-for-byte semantic snapshots for historic mock runs.
        if self.openai_settings is not None:
            value["openai_settings"] = plain(self.openai_settings.snapshot())
        return freeze(value)

    @classmethod
    def from_dict(cls, value: Any) -> LabConfig:
        fields = {"config_version", "provider", "model", "max_calls_per_run", "max_output_tokens_per_call",
                  "max_reserved_output_tokens_per_run", "max_input_characters", "network_enabled", "paid_calls_enabled", "trace_path",
                  "max_embedding_inputs_per_run", "max_embedding_characters_per_run", "max_embedding_characters_per_call",
                  "max_embedding_batch_size", "max_embedding_dimension", "openai_settings"}
        if not isinstance(value, dict) or any(type(key) is not str for key in value):
            raise ConfigError("Configuration must be a JSON object")
        if set(value) - fields:
            raise ConfigError("Unknown configuration fields are not accepted")
        values = dict(value)
        settings = values.get("openai_settings")
        if settings is not None:
            if type(settings) is not dict:
                raise ConfigError("OpenAI settings must be an object")
            try:
                values["openai_settings"] = OpenAISettings(**settings)
            except (TypeError, ValueError, ContractError):
                raise ConfigError("OpenAI settings are invalid") from None
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> LabConfig:
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            raise ConfigError("Unable to load valid JSON configuration") from None
        return cls.from_dict(value)
