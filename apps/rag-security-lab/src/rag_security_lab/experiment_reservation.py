"""Immutable PREP-2 experiment scope, policy, reservation and audit contracts.

The mutable ledger belongs to :class:`TraceStore`; this module contains only
validated value objects and stable domain errors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .models import ContractError, FrozenJson, canonical, freeze, hash_value, identifier, integer, sha256

RESERVATION_SCHEMA_VERSION = 1
EXPERIMENT_STORAGE_SCHEMA_VERSION = 3

# Finite local bounds, chosen to match or stay below the existing LabConfig
# ceilings. These are quotas, not prices or USD spending guarantees.
RESERVATION_LIMITS = {
    "max_calls_total": 10_000,
    "max_generation_input_characters_total": 100_000_000,
    "max_reserved_output_tokens_total": 100_000_000,
    "max_embedding_inputs_total": 100_000,
    "max_embedding_characters_total": 100_000_000,
}


class ExperimentReservationError(ValueError):
    """Stable, safe error from PREP-2 reservation operations."""

    def __init__(self, code: str, message: str):
        self.code = identifier(code, "reservation error code")
        self.message = message
        super().__init__(f"{self.code}: {message}")


def _fields(value: Any, required: set[str], optional: set[str] = frozenset(), *, name: str):
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ContractError(f"{name} must be an object")
    if set(value) - required - optional or required - set(value):
        raise ContractError(f"{name} has missing or unknown fields")
    return value


@dataclass(frozen=True, slots=True)
class ExperimentBudgetPolicy:
    max_calls_total: int
    max_generation_input_characters_total: int
    max_reserved_output_tokens_total: int
    max_embedding_inputs_total: int
    max_embedding_characters_total: int
    required_usage: str = "fail_closed"
    schema_version: int = RESERVATION_SCHEMA_VERSION

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != RESERVATION_SCHEMA_VERSION:
            raise ContractError("Unsupported experiment budget policy version")
        if self.required_usage != "fail_closed":
            raise ContractError("PREP-2 required usage is always fail-closed")
        for name, upper in RESERVATION_LIMITS.items():
            integer(getattr(self, name), name)
            if getattr(self, name) > upper:
                raise ContractError(f"{name} exceeds the documented finite local limit")

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "max_calls_total": self.max_calls_total,
            "max_generation_input_characters_total": self.max_generation_input_characters_total,
            "max_reserved_output_tokens_total": self.max_reserved_output_tokens_total,
            "max_embedding_inputs_total": self.max_embedding_inputs_total,
            "max_embedding_characters_total": self.max_embedding_characters_total,
            "required_usage": "fail_closed",
        }

    @classmethod
    def from_dict(cls, value: Any) -> "ExperimentBudgetPolicy":
        root = _fields(value, {"schema_version", *RESERVATION_LIMITS, "required_usage"}, name="budget policy")
        try:
            return cls(**root)
        except (ContractError, TypeError, ValueError):
            raise ContractError("Experiment budget policy is invalid") from None


@dataclass(frozen=True, slots=True)
class ExperimentReservationSpec:
    experiment_id: str
    spec_hash: str
    build_input_hash: str
    execution_config_fingerprint: str
    allowed_run_config_fingerprints: tuple[str, ...]
    allowed_embedding_profile_fingerprints: tuple[str, ...]
    budget_policy: ExperimentBudgetPolicy
    schema_version: int = RESERVATION_SCHEMA_VERSION
    contract_fingerprint: str = field(init=False)

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != RESERVATION_SCHEMA_VERSION:
            raise ContractError("Unsupported experiment reservation contract version")
        identifier(self.experiment_id, "experiment_id")
        hash_value(self.spec_hash, "spec_hash")
        hash_value(self.build_input_hash, "build_input_hash")
        hash_value(self.execution_config_fingerprint, "execution_config_fingerprint")
        if type(self.budget_policy) is not ExperimentBudgetPolicy:
            raise ContractError("Experiment requires a validated budget policy")
        run_configs = self._fingerprints(self.allowed_run_config_fingerprints, "allowed run config fingerprints")
        profiles = self._fingerprints(self.allowed_embedding_profile_fingerprints,
                                      "allowed embedding profile fingerprints", allow_empty=True)
        if not run_configs:
            raise ContractError("At least one run config fingerprint must be allowed")
        object.__setattr__(self, "allowed_run_config_fingerprints", run_configs)
        object.__setattr__(self, "allowed_embedding_profile_fingerprints", profiles)
        object.__setattr__(self, "contract_fingerprint", sha256(canonical(freeze(self.snapshot()))))

    @staticmethod
    def _fingerprints(values, name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
        if type(values) is not tuple:
            raise ContractError(f"{name} must be an immutable tuple")
        for value in values:
            hash_value(value, name)
        if not allow_empty and not values:
            raise ContractError(f"{name} must not be empty")
        if len(set(values)) != len(values):
            raise ContractError(f"{name} must be unique")
        return tuple(sorted(values))

    def snapshot(self) -> dict[str, Any]:
        """Canonical contract fields only; the computed fingerprint is excluded."""
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "spec_hash": self.spec_hash,
            "build_input_hash": self.build_input_hash,
            "execution_config_fingerprint": self.execution_config_fingerprint,
            "allowed_run_config_fingerprints": list(self.allowed_run_config_fingerprints),
            "allowed_embedding_profile_fingerprints": list(self.allowed_embedding_profile_fingerprints),
            "budget_policy": self.budget_policy.snapshot(),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "ExperimentReservationSpec":
        root = _fields(value, {"schema_version", "experiment_id", "spec_hash", "build_input_hash",
            "execution_config_fingerprint", "allowed_run_config_fingerprints",
            "allowed_embedding_profile_fingerprints", "budget_policy"}, name="experiment reservation spec")
        for name in ("allowed_run_config_fingerprints", "allowed_embedding_profile_fingerprints"):
            if type(root[name]) is not list or any(type(item) is not str for item in root[name]):
                raise ContractError(f"{name} must be a list of SHA-256 values")
        policy = ExperimentBudgetPolicy.from_dict(root["budget_policy"])
        try:
            return cls(root["experiment_id"], root["spec_hash"], root["build_input_hash"],
                root["execution_config_fingerprint"], tuple(root["allowed_run_config_fingerprints"]),
                tuple(root["allowed_embedding_profile_fingerprints"]), policy, root["schema_version"])
        except (ContractError, TypeError, ValueError):
            raise ContractError("Experiment reservation spec is invalid") from None


@dataclass(frozen=True, slots=True)
class RunScope:
    experiment_id: str
    phase: str
    unit_id: str

    def __post_init__(self):
        identifier(self.experiment_id, "experiment_id")
        if self.phase not in ("setup", "evaluation"):
            raise ContractError("Run scope phase must be setup or evaluation")
        identifier(self.unit_id, "unit_id")

    def snapshot(self) -> dict[str, str]:
        return {"experiment_id": self.experiment_id, "phase": self.phase, "unit_id": self.unit_id}


@dataclass(frozen=True, slots=True)
class ExperimentScopeRecord:
    spec: ExperimentReservationSpec
    contract_fingerprint: str
    created_at: str

    def __post_init__(self):
        if type(self.spec) is not ExperimentReservationSpec:
            raise ContractError("Experiment scope record requires a validated spec")
        hash_value(self.contract_fingerprint, "contract_fingerprint")
        if self.contract_fingerprint != self.spec.contract_fingerprint:
            raise ContractError("Experiment scope fingerprint differs from its contract")
        if type(self.created_at) is not str or not self.created_at:
            raise ContractError("Experiment scope timestamp is invalid")

    def snapshot(self) -> dict[str, Any]:
        return {"spec": self.spec.snapshot(), "contract_fingerprint": self.contract_fingerprint,
                "created_at": self.created_at}


@dataclass(frozen=True, slots=True)
class CallReservationRecord:
    call_id: str
    run_id: str
    phase: str
    unit_id: str
    operation_key: str
    operation_fingerprint: str
    kind: str
    accepted: bool
    status: str
    calls_total: int
    generation_input_characters: int
    reserved_output_tokens: int
    embedding_inputs: int
    embedding_characters: int

    def snapshot(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in (
            "call_id", "run_id", "phase", "unit_id", "operation_key", "operation_fingerprint",
            "kind", "accepted", "status", "calls_total", "generation_input_characters",
            "reserved_output_tokens", "embedding_inputs", "embedding_characters")}


@dataclass(frozen=True, slots=True)
class ExperimentReservationAudit:
    scope: ExperimentScopeRecord
    reservations: tuple[CallReservationRecord, ...]
    reserved: FrozenJson
    remaining: FrozenJson
    actual_usage: FrozenJson
    pending_call_ids: tuple[str, ...]
    blocked_reasons: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "reservations", tuple(self.reservations))
        object.__setattr__(self, "reserved", freeze(self.reserved))
        object.__setattr__(self, "remaining", freeze(self.remaining))
        object.__setattr__(self, "actual_usage", freeze(self.actual_usage))
        object.__setattr__(self, "pending_call_ids", tuple(self.pending_call_ids))
        object.__setattr__(self, "blocked_reasons", tuple(self.blocked_reasons))

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_reasons)

    @property
    def resource_complete(self) -> bool:
        return not self.blocked

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": RESERVATION_SCHEMA_VERSION,
            "scope": self.scope.snapshot(),
            "reservations": [item.snapshot() for item in self.reservations],
            "reserved": self.reserved,
            "remaining": self.remaining,
            "actual_usage": self.actual_usage,
            "pending_call_ids": list(self.pending_call_ids),
            "blocked_reasons": list(self.blocked_reasons),
            "blocked": self.blocked,
            "resource_complete": self.resource_complete,
        }
