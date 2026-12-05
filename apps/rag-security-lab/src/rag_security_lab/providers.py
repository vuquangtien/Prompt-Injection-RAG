"""Provider boundary and a scripted offline implementation. No live client."""
from __future__ import annotations
from dataclasses import dataclass
from threading import Lock
from typing import Protocol
from .models import ModelRequest, ModelResult, TokenUsage


class ModelProvider(Protocol):
    name: str

    def generate(self, request: ModelRequest) -> ModelResult: ...


class ProviderFailure(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class MockEvent:
    kind: str = "success"
    text: str = "Offline fixture response."
    usage: TokenUsage | None = None

    def __post_init__(self):
        if self.kind not in ("success", "timeout", "failure", "invalid"):
            raise ValueError("Unsupported mock event")


class MockProvider:
    name = "mock"

    def __init__(self, events: tuple[MockEvent, ...] | list[MockEvent]):
        self._events = tuple(events)
        if any(type(event) is not MockEvent for event in self._events):
            raise TypeError("events must contain MockEvent objects")
        self._requests: list[ModelRequest] = []
        self._lock = Lock()

    @property
    def requests(self) -> tuple[ModelRequest, ...]:
        return tuple(self._requests)

    def generate(self, request: ModelRequest) -> ModelResult:
        with self._lock:
            index = len(self._requests)
            self._requests.append(request)
            if index >= len(self._events):
                raise ProviderFailure("Mock script exhausted")
            event = self._events[index]
        if event.kind == "timeout":
            raise TimeoutError(event.text)
        if event.kind == "failure":
            raise ProviderFailure(event.text)
        if event.kind == "invalid":
            return {"unexpected": event.text}  # type: ignore[return-value]
        return ModelResult(request.provider, request.model, event.text, event.usage)
