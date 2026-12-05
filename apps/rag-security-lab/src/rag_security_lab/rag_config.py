"""Versioned settings for the offline RAG generation pipeline."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .models import ContractError, canonical, freeze, identifier, integer

RAG_CONFIG_VERSION = 1
PROMPT_TEMPLATE_VERSION = "rag-json-evidence-v1"


class RAGConfigError(ContractError):
    pass


@dataclass(frozen=True, slots=True)
class RAGConfig:
    config_version: int = RAG_CONFIG_VERSION
    top_k: int = 5
    max_context_characters: int = 12000
    max_output_tokens: int = 128
    temperature: float = 0.0
    seed: int | None = 7
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION

    def __post_init__(self):
        if type(self.config_version) is not int or self.config_version != RAG_CONFIG_VERSION:
            raise RAGConfigError("Unsupported RAG configuration version")
        integer(self.top_k, "top_k", 1)
        integer(self.max_context_characters, "max_context_characters", 1)
        integer(self.max_output_tokens, "max_output_tokens", 1)
        if self.top_k > 100 or self.max_context_characters > 10_000_000:
            raise RAGConfigError("RAG configuration exceeds its supported bounds")
        if self.max_output_tokens > 100_000:
            raise RAGConfigError("Output allowance exceeds its supported bound")
        if type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2:
            raise RAGConfigError("temperature must be between 0 and 2")
        identifier(self.prompt_template_version, "prompt_template_version")
        if self.prompt_template_version != PROMPT_TEMPLATE_VERSION:
            raise RAGConfigError("Unsupported prompt template version")
        if self.seed is not None:
            integer(self.seed, "seed")

    def snapshot(self):
        return freeze({"config_version": self.config_version, "top_k": self.top_k,
            "max_context_characters": self.max_context_characters,
            "max_output_tokens": self.max_output_tokens, "temperature": self.temperature,
            "seed": self.seed, "prompt_template_version": self.prompt_template_version})

    @property
    def fingerprint(self) -> str:
        from .models import sha256
        return sha256(canonical(self.snapshot()))

    @classmethod
    def from_dict(cls, value: Any) -> "RAGConfig":
        fields = {"config_version", "top_k", "max_context_characters", "max_output_tokens",
                  "temperature", "seed", "prompt_template_version"}
        if not isinstance(value, dict) or any(type(key) is not str for key in value):
            raise RAGConfigError("RAG configuration must be a JSON object")
        if set(value) - fields:
            raise RAGConfigError("Unknown RAG configuration fields are not accepted")
        try:
            return cls(**value)
        except (TypeError, ValueError):
            raise RAGConfigError("Invalid RAG configuration") from None

    @classmethod
    def load(cls, path: str | Path) -> "RAGConfig":
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            raise RAGConfigError("Unable to load valid RAG configuration") from None
        return cls.from_dict(value)
