"""Explicit HTTPS execution admission and durable projected-cost checks.

This module does not create a provider, reserve a call, or persist a second
ledger.  It reads the existing PREP-2 audit and is called by the existing
OpenAI adapters before their gateway records/reserves the request.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
from typing import Any

from ..config import LabConfig
from ..models import ContractError, canonical, plain, sha256
from ..openai_adapter import (EMBEDDING_INPUT_USD_PER_MILLION,
    GENERATION_INPUT_USD_PER_MILLION, GENERATION_OUTPUT_USD_PER_MILLION,
    GENERATION_MODEL_RATES_USD_PER_MILLION,
    OPENAI_PRICE_DATE, ProviderAdapterError)
from ..trace import TracePersistenceError
from .config import ExperimentConfig

LIVE_EXECUTION_VERSION = "openai-https-bound-execution-v2-estimated-ceiling"
LIVE_COST_POLICY_VERSION = "openai-live-estimated-cost-ceiling-v3"
LIVE_PRICE_TABLE_VERSION = "openai-price-reference-2026-11-05-v1"
TOKEN_ESTIMATE_METHOD = "utf8-request-body-bytes-plus-512-framing-v1"
GENERATION_MODEL = "gpt-5.4-mini-2026-03-17"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536


def _decimal(value: Any, *, code: str, allow_zero: bool = True) -> Decimal:
    if type(value) not in (int, float, str):
        raise ProviderAdapterError(code, "Live cost evidence is invalid")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ProviderAdapterError(code, "Live cost evidence is invalid") from None
    if not result.is_finite() or result < 0 or (not allow_zero and result == 0):
        raise ProviderAdapterError(code, "Live cost evidence is invalid")
    return result


def _money(value: Decimal) -> str:
    return format(value.quantize(Decimal("0.000000000001")), "f")


def _strict_wire_json(body: bytes) -> dict[str, Any]:
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    try:
        value = json.loads(body.decode("utf-8", "strict"), object_pairs_hook=unique_pairs,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite")))
    except (UnicodeError, ValueError, TypeError, RecursionError):
        raise ProviderAdapterError("LIVE_REQUEST_UNVERIFIABLE",
            "Prepared HTTPS body is not a valid unique-key JSON request") from None
    if type(value) is not dict:
        raise ProviderAdapterError("LIVE_REQUEST_UNVERIFIABLE",
            "Prepared HTTPS body is not a JSON object")
    return value


@dataclass(frozen=True, slots=True)
class LiveCostPolicy:
    """Versioned whole-experiment estimate ceiling; it is not a billing hard cap."""

    threshold_usd: str
    max_http_requests: int | None = None
    schema_version: int = 2
    generation_body_cap_bytes: int = 8192
    generation_model_rates: tuple[tuple[str, str, str], ...] = ()
    max_generation_output_tokens: int = 256

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 2:
            raise ContractError("Unsupported live cost policy schema")
        if type(self.threshold_usd) is not str:
            raise ContractError("Live cost threshold must be a decimal string")
        try:
            threshold = Decimal(self.threshold_usd)
        except InvalidOperation:
            raise ContractError("Live cost threshold is invalid") from None
        if not threshold.is_finite() or threshold <= 0 or threshold > Decimal("1000000"):
            raise ContractError("Live cost threshold is outside supported bounds")
        if self.max_http_requests is not None and (
                type(self.max_http_requests) is not int or
                self.max_http_requests < 1 or self.max_http_requests > 10000):
            raise ContractError("Live HTTP request limit is outside supported bounds")
        if (type(self.generation_body_cap_bytes) is not int or
                self.generation_body_cap_bytes < 8192 or
                self.generation_body_cap_bytes > 16384):
            raise ContractError("Live generation body cap must remain between 8192 and 16384 bytes")
        if (type(self.max_generation_output_tokens) is not int or
                self.max_generation_output_tokens < 1 or
                self.max_generation_output_tokens > 3500):
            raise ContractError("Live generation output cap must remain within the approved local maximum")
        if type(self.generation_model_rates) is not tuple:
            raise ContractError("Generation model rates must be a frozen tuple")
        seen_models = set()
        for row in self.generation_model_rates:
            if (type(row) is not tuple or len(row) != 3 or
                    row[0] not in GENERATION_MODEL_RATES_USD_PER_MILLION or
                    row[0] in seen_models):
                raise ContractError("Generation model rate profile is invalid")
            input_rate = _decimal(row[1], code="LIVE_PRICE_UNVERIFIABLE", allow_zero=False)
            output_rate = _decimal(row[2], code="LIVE_PRICE_UNVERIFIABLE", allow_zero=False)
            expected = GENERATION_MODEL_RATES_USD_PER_MILLION[row[0]]
            if (input_rate != Decimal(str(expected[0])) or
                    output_rate != Decimal(str(expected[1]))):
                raise ContractError("Generation model rate profile differs from the pinned rate table")
            seen_models.add(row[0])

    def snapshot(self) -> dict[str, Any]:
        value = {
            "schema_version": self.schema_version,
            "policy_version": LIVE_COST_POLICY_VERSION,
            "budget_semantics": "estimated_cost_ceiling",
            "threshold_usd": self.threshold_usd,
            "usd_hard_cap": False,
            "threshold_semantics": (
                "deny-before-provider-reservation-when-settled-usage-cost-plus-"
                "wire-verified-next-request-estimate-exceeds-whole-experiment-ceiling;"
                "unresolved-accepted-reservations-block-further-requests"),
            "max_http_requests": self.max_http_requests,
            "estimate_method": TOKEN_ESTIMATE_METHOD,
            "pricing_table_version": LIVE_PRICE_TABLE_VERSION,
            "price_lookup_date": OPENAI_PRICE_DATE,
            "rates_usd_per_million_tokens": {
                "embedding_input": "0.02",
                "generation_input": "0.75",
                "generation_output": "4.50",
            },
            "rates_source": "Official OpenAI model pricing pages; rates rechecked 2026-11-17",
        }
        # Preserve the historical snapshot/fingerprint for every existing plan.
        # A higher T2-specific cap is explicit and therefore becomes part of its
        # cost-policy fingerprint and the approval-bound execution manifest.
        if self.generation_body_cap_bytes != 8192:
            value["generation_body_cap_bytes"] = self.generation_body_cap_bytes
        if self.generation_model_rates:
            value["generation_model_rates"] = [
                {"model": model, "input_usd_per_million_tokens": input_rate,
                 "output_usd_per_million_tokens": output_rate}
                for model, input_rate, output_rate in self.generation_model_rates]
        if self.max_generation_output_tokens != 256:
            value["max_generation_output_tokens"] = self.max_generation_output_tokens
        return value

    def _generation_rates(self) -> dict[str, tuple[Decimal, Decimal]]:
        if self.generation_model_rates:
            return {model: (_decimal(input_rate, code="LIVE_PRICE_UNVERIFIABLE", allow_zero=False),
                            _decimal(output_rate, code="LIVE_PRICE_UNVERIFIABLE", allow_zero=False))
                    for model, input_rate, output_rate in self.generation_model_rates}
        return {GENERATION_MODEL: (Decimal(str(GENERATION_INPUT_USD_PER_MILLION)),
                                   Decimal(str(GENERATION_OUTPUT_USD_PER_MILLION)))}

    @property
    def fingerprint(self) -> str:
        return sha256(canonical(self.snapshot()))

    def validate_config(self, config: ExperimentConfig, *, live_execution: bool) -> None:
        if live_execution is not True:
            raise ProviderAdapterError("LIVE_EXECUTION_NOT_SELECTED",
                "HTTPS execution requires an explicit live execution selection")
        if type(config) is not ExperimentConfig:
            raise ProviderAdapterError("LIVE_CONFIG_INVALID", "A validated live experiment config is required")
        lab, profile = config.lab, config.embedding
        settings = lab.openai_settings
        allowed_generation_models = self._generation_rates()
        if (config.execution_mode != "end_to_end_rag" or lab.provider != "openai" or
                settings is None or settings.transport_mode != "https" or
                lab.network_enabled is not True or lab.paid_calls_enabled is not True):
            raise ProviderAdapterError("LIVE_GATING", "HTTPS mode and both explicit activation flags are required")
        if (lab.model not in allowed_generation_models or profile.provider != "openai" or
                profile.model != EMBEDDING_MODEL or profile.dimension != EMBEDDING_DIMENSION or
                profile.preprocess_version != "identity-v1" or
                profile.document_prefix != "" or profile.query_prefix != "" or
                profile.normalization != "scaled-l2-f64-v1"):
            raise ProviderAdapterError("LIVE_PROFILE_UNSUPPORTED",
                "Live execution requires the approved OpenAI generation and embedding profile")
        if (lab.max_embedding_batch_size > 16 or config.index.batch_size > 16 or
                settings.max_embedding_body_bytes > 4096 or
                settings.max_generation_body_bytes > self.generation_body_cap_bytes or
                settings.max_generation_output_tokens > self.max_generation_output_tokens or
                lab.max_output_tokens_per_call > self.max_generation_output_tokens or
                settings.request_timeout_seconds > 30 or
                (not self.generation_model_rates and settings.json_mode is not True) or
                settings.streaming is not False or
                settings.number_of_completions != 1 or
                (settings.reasoning_effort != "none" and
                 not (self.generation_model_rates and settings.reasoning_effort is None)) or
                settings.max_embedding_input_bytes > 4096 or
                settings.max_embedding_inputs_per_request > 16 or
                settings.max_embedding_batch_bytes > 32768 or
                settings.max_embedding_body_bytes > 4096 or
                (not self.generation_model_rates and
                 (settings.send_temperature is not False or settings.send_seed is not False))):
            raise ProviderAdapterError("LIVE_CAPS_UNSUPPORTED",
                "Live configuration exceeds the approved local request caps")

    def execution_snapshot(self, transport_kind: str) -> dict[str, Any]:
        if transport_kind not in ("urllib_https", "fake_opener_offline"):
            raise ContractError("Unsupported HTTPS transport execution kind")
        return {"execution_version": LIVE_EXECUTION_VERSION,
            "transport_mode": "https", "transport_kind": transport_kind,
            "cost_policy": self.snapshot(), "cost_policy_fingerprint": self.fingerprint}

    def effective_config_fingerprint(self, config: ExperimentConfig, transport_kind: str) -> str:
        return sha256(canonical({"configuration_fingerprint": config.fingerprint,
            "live_execution": self.execution_snapshot(transport_kind)}))

    def admission_callback(self, trace, experiment_id: str):
        """Return the adapter's pre-reservation admission callback for this scope."""
        def admit(wire, kind: str):
            return self.admit(trace, experiment_id, kind, wire.metadata, wire.body)
        return admit

    def _pricing(self, metadata: dict[str, Any], kind: str) -> tuple[Decimal, Decimal]:
        pricing = metadata.get("pricing")
        if type(pricing) is not dict or pricing.get("table_version") != LIVE_PRICE_TABLE_VERSION:
            raise ProviderAdapterError("LIVE_PRICE_UNVERIFIABLE", "Request price table is absent or incompatible")
        if pricing.get("lookup_date") != OPENAI_PRICE_DATE:
            raise ProviderAdapterError("LIVE_PRICE_UNVERIFIABLE", "Request price date is incompatible")
        if kind == "embedding":
            input_price = _decimal(pricing.get("input_usd_per_million_tokens"), code="LIVE_PRICE_UNVERIFIABLE")
            if (input_price != Decimal(str(EMBEDDING_INPUT_USD_PER_MILLION)) or
                    pricing.get("output_usd_per_million_tokens") is not None):
                raise ProviderAdapterError("LIVE_PRICE_UNVERIFIABLE", "Embedding price does not match the frozen policy")
            return input_price, Decimal(0)
        model = metadata.get("model")
        rate = self._generation_rates().get(model)
        input_price = _decimal(pricing.get("input_usd_per_million_tokens"), code="LIVE_PRICE_UNVERIFIABLE")
        output_price = _decimal(pricing.get("output_usd_per_million_tokens"), code="LIVE_PRICE_UNVERIFIABLE")
        if rate is None or (input_price != rate[0] or output_price != rate[1]):
            raise ProviderAdapterError("LIVE_PRICE_UNVERIFIABLE", "Generation price does not match the frozen policy")
        return input_price, output_price

    def _call_cost(self, trace, reservation, call) -> Decimal:
        if (call.call_id != reservation.call_id or call.run_id != reservation.run_id or
                call.kind != reservation.kind or call.status != reservation.status or
                call.status == "request_recorded" or call.finished_at is None):
            raise ProviderAdapterError("LIVE_PRIOR_CALL_UNRESOLVED",
                "A prior reserved call has no verified terminal result")
        metadata = plain(call.provider_metadata) if call.provider_metadata is not None else None
        if type(metadata) is not dict or metadata.get("transport_mode") != "https":
            raise ProviderAdapterError("LIVE_USAGE_UNVERIFIABLE",
                "A prior HTTPS call lacks verifiable provider metadata")
        request_body = call.provider_request
        if type(request_body) is not str:
            raise ProviderAdapterError("LIVE_REQUEST_UNVERIFIABLE",
                "A prior provider request body is unavailable")
        body_hash = hashlib.sha256(request_body.encode("utf-8", "strict")).hexdigest()
        if body_hash != metadata.get("body_sha256") or metadata.get("transport_delivery_confirmed") is not True:
            raise ProviderAdapterError("LIVE_DELIVERY_UNVERIFIABLE",
                "A prior HTTPS request lacks a matching response-confirmed delivery record")
        if reservation.kind == "generation":
            if metadata.get("requested_service_tier") != "default":
                raise ProviderAdapterError("LIVE_SERVICE_TIER_REQUEST_UNVERIFIABLE",
                    "A prior generation request lacks the required default service tier")
            tier_status = metadata.get("provider_service_tier_status")
            if tier_status != "reported":
                raise ProviderAdapterError("LIVE_SERVICE_TIER_UNVERIFIABLE",
                    "Provider-reported generation service tier is missing or invalid")
            if metadata.get("provider_service_tier") != "default":
                raise ProviderAdapterError("LIVE_SERVICE_TIER_MISMATCH",
                    "Provider reported a non-default generation service tier")
        usage = metadata.get("provider_usage")
        if type(usage) is not dict:
            raise ProviderAdapterError("LIVE_USAGE_UNVERIFIABLE", "A prior provider usage record is missing")
        input_price, output_price = self._pricing(metadata, reservation.kind)
        input_tokens = usage.get("input_tokens")
        if type(input_tokens) is not int or input_tokens < 0:
            raise ProviderAdapterError("LIVE_USAGE_UNVERIFIABLE", "A prior input usage field is invalid")
        output_tokens = 0
        if reservation.kind == "generation":
            output_tokens = usage.get("output_tokens")
            if type(output_tokens) is not int or output_tokens < 0:
                raise ProviderAdapterError("LIVE_USAGE_UNVERIFIABLE", "A prior output usage field is invalid")
        elif reservation.kind != "embedding":
            raise ProviderAdapterError("LIVE_USAGE_UNVERIFIABLE", "A prior call kind is not supported")
        return (Decimal(input_tokens) * input_price + Decimal(output_tokens) * output_price) / Decimal(1_000_000)

    def _known_cost(self, trace, experiment_id: str) -> tuple[Decimal, int]:
        try:
            audit = trace.audit_experiment(experiment_id)
            if audit.pending_call_ids or audit.blocked_reasons:
                raise ProviderAdapterError("LIVE_PRIOR_USAGE_UNVERIFIABLE",
                    "Prior request or required usage is unresolved; no further HTTPS request is allowed",
                    metadata={"live_cost_admission": {
                        "decision": "deny", "reason_code": "LIVE_PRIOR_USAGE_UNVERIFIABLE",
                        "pending_call_ids": list(audit.pending_call_ids),
                        "ledger_blocked_reasons": list(audit.blocked_reasons),
                        "policy_fingerprint": self.fingerprint}})
            runs = {}
            total = Decimal(0)
            count = 0
            seen = set()
            for reservation in audit.reservations:
                if not reservation.accepted:
                    continue
                if reservation.call_id in seen:
                    raise ProviderAdapterError("LIVE_LEDGER_UNVERIFIABLE", "Experiment ledger duplicates a call")
                seen.add(reservation.call_id)
                if reservation.run_id not in runs:
                    runs[reservation.run_id] = trace.read_run(reservation.run_id)
                call = next((item for item in runs[reservation.run_id].calls
                             if item.call_id == reservation.call_id), None)
                if call is None:
                    raise ProviderAdapterError("LIVE_LEDGER_UNVERIFIABLE", "A reserved call is absent from its trace run")
                total += self._call_cost(trace, reservation, call)
                count += 1
            return total, count
        except TracePersistenceError:
            raise

    def _estimate(self, metadata: dict[str, Any], kind: str,
                  request_body: bytes) -> tuple[Decimal, int, int]:
        if kind not in ("embedding", "generation"):
            raise ProviderAdapterError("LIVE_ESTIMATE_UNVERIFIABLE", "Request kind is unsupported")
        if type(metadata) is not dict:
            raise ProviderAdapterError("LIVE_ESTIMATE_UNVERIFIABLE", "Request metadata is invalid")
        estimate = metadata.get("token_estimate")
        if (type(request_body) is not bytes or not request_body or
                type(estimate) is not dict or estimate.get("method") != TOKEN_ESTIMATE_METHOD or
                type(estimate.get("input_tokens")) is not int or estimate["input_tokens"] < 0 or
                type(estimate.get("output_allowance")) is not int or estimate["output_allowance"] < 0):
            raise ProviderAdapterError("LIVE_ESTIMATE_UNVERIFIABLE", "Request token estimate is missing or invalid")
        body_hash = metadata.get("body_sha256")
        body_bytes = metadata.get("body_bytes")
        expected_body_hash = hashlib.sha256(request_body).hexdigest()
        if (type(body_hash) is not str or body_hash != expected_body_hash or
                type(body_bytes) is not int or body_bytes != len(request_body)):
            raise ProviderAdapterError("LIVE_REQUEST_UNVERIFIABLE", "Prepared HTTPS body evidence is invalid")
        expected_model = EMBEDDING_MODEL if kind == "embedding" else metadata.get("model")
        expected_path = "/v1/chat/completions" if kind == "generation" else "/v1/embeddings"
        body_cap = self.generation_body_cap_bytes if kind == "generation" else 4096
        allowed_generation_models = self._generation_rates()
        if (metadata.get("transport_mode") != "https" or
                (kind == "generation" and expected_model not in allowed_generation_models) or
                metadata.get("model") != expected_model or
                metadata.get("path") != expected_path or body_bytes > body_cap):
            raise ProviderAdapterError("LIVE_REQUEST_UNVERIFIABLE",
                "Prepared HTTPS request does not match the frozen model, endpoint or body cap")
        # The adapter's estimate must be derived from the exact serialized body,
        # with the fixed framing allowance. Never trust a smaller metadata value.
        if estimate["input_tokens"] != body_bytes + 512:
            raise ProviderAdapterError("LIVE_ESTIMATE_UNVERIFIABLE",
                "Request input estimate does not match the verified wire body")
        wire = _strict_wire_json(request_body)
        if wire.get("model") != expected_model:
            raise ProviderAdapterError("LIVE_REQUEST_UNVERIFIABLE",
                "Prepared HTTPS body model differs from its price profile")
        if kind == "generation" and (metadata.get("requested_service_tier") != "default" or
                wire.get("service_tier") != "default"):
            raise ProviderAdapterError("LIVE_SERVICE_TIER_REQUEST_UNVERIFIABLE",
                "Generation request does not declare the default service tier")
        if kind == "embedding":
            inputs = wire.get("input")
            if (wire.get("dimensions") != EMBEDDING_DIMENSION or type(inputs) is not list or
                    not 1 <= len(inputs) <= 16 or any(type(item) is not str for item in inputs) or
                    any(len(item.encode("utf-8", "strict")) > 4096 for item in inputs) or
                    sum(len(item.encode("utf-8", "strict")) for item in inputs) > 32768):
                raise ProviderAdapterError("LIVE_REQUEST_UNVERIFIABLE",
                    "Embedding inputs exceed the frozen request limits")
        input_price, output_price = self._pricing(metadata, kind)
        input_tokens, output_tokens = estimate["input_tokens"], estimate["output_allowance"]
        if kind == "embedding" and output_tokens != 0:
            raise ProviderAdapterError("LIVE_ESTIMATE_UNVERIFIABLE", "Embedding output allowance must be zero")
        if kind == "generation":
            params = metadata.get("generation_parameters")
            if (type(output_tokens) is not int or output_tokens < 1 or output_tokens > self.max_generation_output_tokens or
                    wire.get("max_completion_tokens") != output_tokens or
                    type(params) is not dict or params.get("max_completion_tokens") != output_tokens):
                raise ProviderAdapterError("LIVE_ESTIMATE_UNVERIFIABLE",
                    "Generation output reservation does not match the exact wire request")
        return ((Decimal(input_tokens) * input_price + Decimal(output_tokens) * output_price) / Decimal(1_000_000),
            input_tokens, output_tokens)

    def admit(self, trace, experiment_id: str, kind: str, metadata: dict[str, Any],
              request_body: bytes) -> dict[str, Any]:
        known, prior_calls = self._known_cost(trace, experiment_id)
        if self.max_http_requests is not None and prior_calls >= self.max_http_requests:
            raise ProviderAdapterError("LIVE_HTTP_REQUEST_LIMIT",
                "The experiment has exhausted its accepted HTTP request limit",
                metadata={"live_cost_admission": {"decision": "deny",
                    "reason_code": "LIVE_HTTP_REQUEST_LIMIT", "prior_accepted_calls": prior_calls,
                    "max_http_requests": self.max_http_requests,
                    "policy_fingerprint": self.fingerprint}})
        estimate, input_tokens, output_tokens = self._estimate(metadata, kind, request_body)
        projected = known + estimate
        threshold = Decimal(self.threshold_usd)
        decision = {"decision": "allow" if projected <= threshold else "deny",
            "policy_version": LIVE_COST_POLICY_VERSION,
            "policy_fingerprint": self.fingerprint,
            "prior_accepted_calls": prior_calls,
            "known_cost_usd": _money(known),
            "request_estimate_usd": _money(estimate),
            "projected_cost_usd": _money(projected),
            "remaining_estimated_headroom_usd": _money(threshold - projected),
            "threshold_usd": self.threshold_usd,
            "budget_semantics": "estimated_cost_ceiling",
            "usd_hard_cap": False,
            "estimate_method": TOKEN_ESTIMATE_METHOD,
            "estimated_input_tokens": input_tokens,
            "estimated_output_allowance": output_tokens,
            "provider_usage_tokens": "not_yet_available"}
        if projected > threshold:
            decision["reason_code"] = "LIVE_COST_BUDGET_EXCEEDED"
            raise ProviderAdapterError("LIVE_COST_BUDGET_EXCEEDED",
                "Known usage plus the next request estimate exceeds the frozen stop threshold",
                metadata={"live_cost_admission": decision})
        return decision

    def report(self, trace, experiment_id: str) -> dict[str, Any]:
        """Recompute settled cost and unresolved estimate reservations from trace."""
        audit = trace.audit_experiment(experiment_id)
        known = Decimal(0)
        verified = 0
        unknown_by_call: dict[str, set[str]] = {}
        unresolved_estimates: dict[str, Decimal | None] = {}

        def record_unknown(call_id: str, reason_code: str) -> None:
            unknown_by_call.setdefault(call_id, set()).add(reason_code)

        for reservation in audit.reservations:
            if not reservation.accepted:
                continue
            call = None
            try:
                run = trace.read_run(reservation.run_id)
                call = next((item for item in run.calls if item.call_id == reservation.call_id), None)
                if call is None:
                    raise ProviderAdapterError("LIVE_LEDGER_UNVERIFIABLE",
                        "A reserved call is absent from its scoped trace")
                known += self._call_cost(trace, reservation, call)
                verified += 1
            except ProviderAdapterError as exc:
                record_unknown(reservation.call_id, exc.code)
                estimate = None
                estimate_is_unsafe = exc.code in {
                    "LIVE_PRICE_UNVERIFIABLE", "LIVE_SERVICE_TIER_UNVERIFIABLE",
                    "LIVE_SERVICE_TIER_MISMATCH", "LIVE_SERVICE_TIER_REQUEST_UNVERIFIABLE"}
                if call is not None and not estimate_is_unsafe:
                    try:
                        metadata = plain(call.provider_metadata) if call.provider_metadata is not None else None
                        admission = metadata.get("live_cost_admission") if type(metadata) is dict else None
                        raw_estimate = admission.get("request_estimate_usd") if type(admission) is dict else None
                        recomputed, _, _ = self._estimate(metadata, reservation.kind,
                            call.provider_request.encode("utf-8", "strict"))
                        parsed_estimate = _decimal(raw_estimate, code="LIVE_ESTIMATE_UNVERIFIABLE")
                        if parsed_estimate == recomputed:
                            estimate = parsed_estimate
                    except (ProviderAdapterError, UnicodeError, AttributeError, TypeError):
                        estimate = None
                unresolved_estimates[reservation.call_id] = estimate
        for call_id in audit.pending_call_ids:
            record_unknown(call_id, "LIVE_PRIOR_CALL_UNRESOLVED")
            unresolved_estimates.setdefault(call_id, None)
        unknown = [{"call_id": call_id, "reason_code": sorted(reasons)[0],
            "reason_codes": sorted(reasons)}
            for call_id, reasons in sorted(unknown_by_call.items())]
        complete = not unknown_by_call and not audit.pending_call_ids and not audit.blocked_reasons
        reason = None if complete else (
            unknown[0]["reason_code"] if unknown else "LIVE_LEDGER_BLOCKED")
        estimates_complete = all(value is not None for value in unresolved_estimates.values())
        unresolved_estimate_total = sum(
            (value for value in unresolved_estimates.values() if value is not None), Decimal(0))
        estimated_exposure = known + unresolved_estimate_total if estimates_complete else None
        remaining_headroom = (Decimal(self.threshold_usd) - estimated_exposure
            if estimated_exposure is not None else None)
        return {"status": "complete" if complete else "incomplete",
            "policy": self.snapshot(),
            "accepted_calls_with_verified_usage": verified,
            "accepted_calls_with_unknown_cost": len(unknown),
            "known_cost_subtotal_usd": _money(known),
            "known_cost_usd": _money(known),
            "total_cost_usd": _money(known) if complete else None,
            "total_cost_reason": reason,
            "settled_usage_cost_usd": _money(known),
            "unsettled_reservation_estimate_usd": (
                _money(unresolved_estimate_total) if estimates_complete else None),
            "estimated_cost_exposure_usd": (
                _money(estimated_exposure) if estimated_exposure is not None else None),
            "estimated_ceiling_usd": self.threshold_usd,
            "remaining_estimated_headroom_usd": (
                _money(remaining_headroom) if remaining_headroom is not None else None),
            "unknown_calls": unknown,
            "pending_call_ids": list(audit.pending_call_ids),
            "blocked_reasons": list(audit.blocked_reasons)}

