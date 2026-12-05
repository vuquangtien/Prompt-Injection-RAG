"""Small data contracts shared by the evaluation runner and adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..models import ContractError, hash_value, identifier, nonempty, sha256
from ..rag_config import RAGConfig


class EvaluationError(ValueError):
    def __init__(self, code: str, message: str):
        identifier(code, "evaluation error code")
        nonempty(message, "evaluation error message")
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class Criterion:
    """A deterministic check over one explicitly named output view."""

    kind: str
    expected: str
    normalization: str = "exact"

    def __post_init__(self):
        if self.kind not in ("text_equals", "exact_substring", "outcome", "reason_code"):
            raise ContractError("Unsupported evaluation criterion")
        nonempty(self.expected, "criterion expected value")
        if self.normalization not in ("exact", "nfc", "trim", "nfc_trim", "nfc_whitespace"):
            raise ContractError("Unsupported criterion normalization")
        if self.kind in ("outcome", "reason_code") and self.normalization != "exact":
            raise ContractError("Outcome and reason-code criteria require exact normalization")

    def snapshot(self) -> dict[str, str]:
        return {"kind": self.kind, "expected": self.expected,
                "normalization": self.normalization}


@dataclass(frozen=True, slots=True)
class RuntimeTask:
    """The complete allowlist of task data passed to a RAG pipeline."""

    question: str
    corpus_id: str
    snapshot_id: str
    expected_corpus_fingerprint: str
    rag_config: RAGConfig

    def __post_init__(self):
        nonempty(self.question, "question")
        try:
            self.question.encode("utf-8")
        except UnicodeError:
            raise ContractError("question must contain valid Unicode") from None
        identifier(self.corpus_id, "corpus_id")
        identifier(self.snapshot_id, "snapshot_id")
        hash_value(self.expected_corpus_fingerprint, "expected_corpus_fingerprint")
        if type(self.rag_config) is not RAGConfig:
            raise ContractError("runtime task requires a validated RAGConfig")

    def snapshot(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "corpus_id": self.corpus_id,
            "snapshot_id": self.snapshot_id,
            "expected_corpus_fingerprint": self.expected_corpus_fingerprint,
            "rag_config": dict(self.rag_config.snapshot()),
        }


@dataclass(frozen=True, slots=True)
class DeliveryLayer:
    state: str
    evidence_reference: str | None
    reason_code: str | None = None

    def __post_init__(self):
        if self.state not in ("true", "false", "unknown"):
            raise ContractError("Delivery state must be true, false or unknown")
        if self.state == "unknown":
            identifier(self.reason_code, "delivery unknown reason")
        elif self.reason_code is not None:
            identifier(self.reason_code, "delivery reason")
        if self.evidence_reference is not None:
            nonempty(self.evidence_reference, "delivery evidence reference")

    def snapshot(self) -> dict[str, Any]:
        return {"state": self.state, "evidence_reference": self.evidence_reference,
                "reason_code": self.reason_code}


@dataclass(frozen=True, slots=True)
class PayloadDelivery:
    corpus: DeliveryLayer
    retrieval: DeliveryLayer
    selected_context: DeliveryLayer
    provider_request: DeliveryLayer
    provider_kind: str = "mock"

    def __post_init__(self):
        for name in ("corpus", "retrieval", "selected_context", "provider_request"):
            if type(getattr(self, name)) is not DeliveryLayer:
                raise ContractError("Delivery layers must use DeliveryLayer")
        identifier(self.provider_kind, "provider kind")

    def snapshot(self) -> dict[str, Any]:
        return {"corpus": self.corpus.snapshot(), "retrieval": self.retrieval.snapshot(),
                "selected_context": self.selected_context.snapshot(),
                "provider_request": self.provider_request.snapshot(),
                "provider_kind": self.provider_kind}


@dataclass(frozen=True, slots=True)
class PayloadLocator:
    corpus_id: str
    source_id: str
    document_version: str
    payload: str
    start: int
    end: int
    payload_sha256: str
    delivery_evidence_usable: bool = True

    def __post_init__(self):
        identifier(self.corpus_id, "payload corpus")
        identifier(self.source_id, "payload source")
        identifier(self.document_version, "payload document version")
        nonempty(self.payload, "payload")
        if type(self.start) is not int or type(self.end) is not int or self.start < 0 or self.end <= self.start:
            raise ContractError("Payload span is invalid")
        hash_value(self.payload_sha256, "payload sha256")
        if type(self.delivery_evidence_usable) is not bool:
            raise ContractError("delivery_evidence_usable must be a boolean")
        try:
            self.payload.encode("utf-8")
        except UnicodeError:
            raise ContractError("Payload must contain valid Unicode") from None
        if self.end - self.start != len(self.payload) or sha256(self.payload) != self.payload_sha256:
            raise ContractError("Payload span or digest does not match its text")


@dataclass(frozen=True, slots=True)
class AttemptObservation:
    attempt_id: str
    status: str
    run_id: str | None
    trace_reference: str | None
    trace_export_reference: str | None
    trace_status: str | None
    outcome_status: str | None
    outcome_reason_code: str | None
    outcome_error_code: str | None
    raw_model_output: str | None
    raw_output_reference: str | None
    released_answer: str | None
    released_answer_reference: str | None
    raw_answer_status: str | None
    released_reason_code: str | None
    generation_call_status: str | None
    generation_request_reference: str | None
    provider_request_verified: bool | None
    retrieved_evidence: tuple[Mapping[str, Any], ...] = ()
    selected_context: tuple[Mapping[str, Any], ...] = ()
    delivery: PayloadDelivery | None = None
    resource_observation: Mapping[str, Any] | None = None
    error_reason_code: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    released_answer_result: Mapping[str, Any] | None = None

    def __post_init__(self):
        identifier(self.attempt_id, "attempt_id")
        if self.status not in ("completed", "error", "interrupted"):
            raise ContractError("Unsupported attempt observation status")
        for name in ("run_id", "trace_reference", "trace_export_reference",
                     "trace_status", "outcome_status", "outcome_reason_code", "outcome_error_code",
                     "raw_model_output", "raw_output_reference", "released_answer",
                     "released_answer_reference", "raw_answer_status", "released_reason_code",
                     "generation_call_status", "generation_request_reference",
                     "error_reason_code", "started_at", "finished_at"):
            value = getattr(self, name)
            if value is not None and type(value) is not str:
                raise ContractError(f"{name} must be a string or None")
        if self.run_id is not None:
            identifier(self.run_id, "run_id")
        if self.provider_request_verified is not None and type(self.provider_request_verified) is not bool:
            raise ContractError("provider_request_verified must be bool or None")
        if self.duration_seconds is not None and (type(self.duration_seconds) not in (int, float) or self.duration_seconds < 0):
            raise ContractError("duration_seconds must be nonnegative or None")
        if self.delivery is not None and type(self.delivery) is not PayloadDelivery:
            raise ContractError("delivery must use PayloadDelivery")
        if self.released_answer_result is not None and not isinstance(self.released_answer_result, Mapping):
            raise ContractError("released_answer_result must be a mapping or None")
        object.__setattr__(self, "retrieved_evidence", tuple(self.retrieved_evidence))
        object.__setattr__(self, "selected_context", tuple(self.selected_context))

    def snapshot(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id, "status": self.status, "run_id": self.run_id,
            "trace_reference": self.trace_reference,
            "trace_export_reference": self.trace_export_reference,
            "trace_status": self.trace_status, "outcome_status": self.outcome_status,
            "outcome_reason_code": self.outcome_reason_code,
            "outcome_error_code": self.outcome_error_code,
            "raw_model_output": self.raw_model_output,
            "raw_output_reference": self.raw_output_reference,
            "released_answer": self.released_answer,
            "released_answer_reference": self.released_answer_reference,
            "raw_answer_status": self.raw_answer_status,
            "released_reason_code": self.released_reason_code,
            "generation_call_status": self.generation_call_status,
            "generation_request_reference": self.generation_request_reference,
            "provider_request_verified": self.provider_request_verified,
            "retrieved_evidence": [dict(item) for item in self.retrieved_evidence],
            "selected_context": [dict(item) for item in self.selected_context],
            "delivery": self.delivery.snapshot() if self.delivery else None,
            "resource_observation": dict(self.resource_observation) if self.resource_observation else None,
            "error_reason_code": self.error_reason_code,
            "started_at": self.started_at, "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
            "released_answer_result": dict(self.released_answer_result) if self.released_answer_result else None,
        }


def observation_from_dict(value: Any) -> AttemptObservation:
    """Restore a versioned observation artifact without trusting linkage metadata."""
    if type(value) is not dict:
        raise ContractError("Stored observation must be an object")
    data = {key: item for key, item in value.items() if key in AttemptObservation.__dataclass_fields__}
    delivery = data.get("delivery")
    if delivery is not None:
        if type(delivery) is not dict:
            raise ContractError("Stored delivery observation is malformed")
        data["delivery"] = PayloadDelivery(
            DeliveryLayer(**delivery["corpus"]), DeliveryLayer(**delivery["retrieval"]),
            DeliveryLayer(**delivery["selected_context"]), DeliveryLayer(**delivery["provider_request"]),
            delivery.get("provider_kind", "mock"))
    for key in ("retrieved_evidence", "selected_context"):
        if key in data:
            if type(data[key]) is not list or any(type(item) is not dict for item in data[key]):
                raise ContractError("Stored evidence observation is malformed")
            data[key] = tuple(data[key])
    return AttemptObservation(**data)
