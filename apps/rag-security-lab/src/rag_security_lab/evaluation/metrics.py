"""Count-based metrics with explicit denominators and unresolved observations."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import math
from typing import Any

from ..models import ContractError
from .contracts import EvaluationError
from .dataset import EvaluationDataset
from .evaluator import EvaluationRecord, Judgment
from .versions import EVALUATOR_VERSION, METRIC_POLICY_VERSION

STARTED_STATES = frozenset({"running", "completed", "error", "interrupted"})
TERMINAL_STATES = frozenset({"completed", "error"})
ACCEPTED_CALL_STATES = frozenset({"request_recorded", "succeeded", "refused", "timeout", "provider_error", "schema_error"})
REJECTED_CALL_STATES = frozenset({"request_rejected", "budget_exceeded"})


def _rate(judgments: Sequence[Judgment | None]) -> dict[str, Any]:
    statuses = [item.status if item is not None else "unscorable" for item in judgments]
    s, f, u = statuses.count("pass"), statuses.count("fail"), statuses.count("unscorable")
    n = len(statuses)
    reason = None
    value = lower = upper = None
    if n == 0:
        reason = "ZERO_DENOMINATOR"
    elif u:
        lower, upper = s / n, (s + u) / n
        reason = "INCOMPLETE_SCORING_RANGE_NOT_CONFIDENCE_INTERVAL"
    else:
        value = s / n
    return {"N": n, "s": s, "f": f, "u": u, "value": value,
            "lower": lower, "upper": upper, "reason_code": reason,
            "range_is_confidence_interval": False}


def _diagnostic(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _resources(records: Sequence[EvaluationRecord], started_attempts: Sequence[Mapping[str, Any]],
               setup_resource: Mapping[str, Any] | None) -> dict[str, Any]:
    by_attempt = {item.attempt_id: item for item in records}
    started_ids = [item["attempt_id"] for item in started_attempts]
    call_counts: Counter[str] = Counter()
    call_counts_by_kind: Counter[str] = Counter()
    accepted_by_kind: Counter[str] = Counter()
    accepted = rejected = unresolved = 0
    missing_resource: set[str] = set()
    missing_calls: set[str] = set()
    malformed_calls: set[str] = set()
    missing_reservations: set[str] = set()
    missing_attempt_duration: set[str] = set()
    usage_by_kind = {
        "embedding": {"fields": ("input_tokens", "total_tokens"), "subtotal": Counter(), "known": Counter(), "unknown": Counter()},
        "generation": {"fields": ("input_tokens", "output_tokens", "total_tokens"), "subtotal": Counter(), "known": Counter(), "unknown": Counter()},
    }
    usage_unknown_call_counts: Counter[str] = Counter()
    reservation_fields = ("calls", "output_tokens", "embedding_inputs", "embedding_characters")
    reservation_subtotal: Counter[str] = Counter()
    reservation_known: Counter[str] = Counter()
    reservation_missing_by_field: Counter[str] = Counter()
    call_duration_subtotal = 0.0
    call_duration_known = 0
    call_duration_unknown = 0
    attempt_duration_subtotal = 0.0
    attempt_duration_known = 0

    for attempt_id in started_ids:
        record = by_attempt.get(attempt_id)
        resource = record.resource_observation if record is not None else None
        if not isinstance(resource, Mapping):
            missing_resource.add(attempt_id)
            missing_calls.add(attempt_id)
            missing_reservations.add(attempt_id)
            missing_attempt_duration.add(attempt_id)
            continue

        wall = resource.get("attempt_duration_seconds")
        if type(wall) in (int, float) and math.isfinite(float(wall)) and wall >= 0:
            attempt_duration_subtotal += float(wall)
            attempt_duration_known += 1
        else:
            missing_attempt_duration.add(attempt_id)

        reserved = resource.get("reserved")
        if isinstance(reserved, Mapping):
            for field in reservation_fields:
                value = reserved.get(field)
                if type(value) is int and value >= 0:
                    reservation_subtotal[field] += value
                    reservation_known[field] += 1
                else:
                    reservation_missing_by_field[field] += 1
                    missing_reservations.add(attempt_id)
        else:
            missing_reservations.add(attempt_id)
            for field in reservation_fields:
                reservation_missing_by_field[field] += 1

        calls = resource.get("calls")
        if type(calls) not in (list, tuple):
            missing_calls.add(attempt_id)
            continue
        for call in calls:
            if not isinstance(call, Mapping):
                malformed_calls.add(attempt_id)
                continue
            kind, status = call.get("kind"), call.get("status")
            if type(kind) is not str or type(status) is not str:
                malformed_calls.add(attempt_id)
                continue
            call_counts[f"{kind}:{status}"] += 1
            call_counts_by_kind[kind] += 1
            if status in ACCEPTED_CALL_STATES:
                accepted += 1
                accepted_by_kind[kind] += 1
                if status == "request_recorded":
                    unresolved += 1
                bucket = usage_by_kind.get(kind)
                if bucket is not None:
                    usage = call.get("usage")
                    call_usage_unknown = False
                    for field in bucket["fields"]:
                        value = usage.get(field) if isinstance(usage, Mapping) else None
                        if type(value) is int and value >= 0:
                            bucket["subtotal"][field] += value
                            bucket["known"][field] += 1
                        else:
                            bucket["unknown"][field] += 1
                            call_usage_unknown = True
                    if call_usage_unknown:
                        usage_unknown_call_counts[kind] += 1
                duration = call.get("duration_seconds")
                if type(duration) in (int, float) and math.isfinite(float(duration)) and duration >= 0:
                    call_duration_subtotal += float(duration)
                    call_duration_known += 1
                else:
                    call_duration_unknown += 1
            elif status in REJECTED_CALL_STATES:
                rejected += 1

    call_observation_complete = not missing_calls and not malformed_calls
    reservation_complete = not missing_reservations
    resource_complete = not missing_resource
    call_total = accepted + rejected
    call_count_reason = None if call_observation_complete else "CALL_OBSERVATION_MISSING_OR_INVALID"
    calls_by_kind = {}
    for kind in sorted(set(call_counts_by_kind) | set(usage_by_kind)):
        count = call_counts_by_kind[kind]
        calls_by_kind[kind] = {
            "observed_subtotal": count,
            "total": count if call_observation_complete else None,
            "presence": ("call_count_unknown" if not call_observation_complete else
                         "calls_observed" if count else "no_calls_confirmed"),
            "complete": call_observation_complete,
            "unknown_attempts": len(missing_calls | malformed_calls),
            "reason_code": call_count_reason,
        }

    usage_result = {}
    for kind, bucket in usage_by_kind.items():
        call_presence = calls_by_kind[kind]["presence"]
        unknown = dict(bucket["unknown"])
        no_accepted_calls = accepted_by_kind[kind] == 0 and call_observation_complete
        fields_complete = no_accepted_calls or (not any(unknown.values()) and call_observation_complete)
        if no_accepted_calls:
            totals = {field: 0 for field in bucket["fields"]}
        else:
            totals = {field: (bucket["subtotal"][field] if fields_complete else None)
                      for field in bucket["fields"]}
        reason = None if fields_complete else (
            "CALL_COUNT_UNKNOWN" if not call_observation_complete else "USAGE_UNAVAILABLE_OR_REDACTED")
        usage_result[kind] = {
            "totals": totals,
            "known_subtotal": {field: (bucket["subtotal"][field] if bucket["known"][field] else None)
                               for field in bucket["fields"]},
            "unknown_by_field": unknown,
            "complete": fields_complete,
            "reason_code": reason,
            "call_presence": call_presence,
            "accepted_calls_observed": accepted_by_kind[kind],
            "unknown_attempts": len(missing_calls | malformed_calls),
        }
    usage_complete = all(item["complete"] for item in usage_result.values())
    call_duration_complete = call_observation_complete and call_duration_unknown == 0
    if call_observation_complete and accepted == 0:
        call_duration_total: float | None = 0.0
        call_duration_complete = True
    else:
        call_duration_total = call_duration_subtotal if call_duration_complete else None
    attempt_duration_complete = not missing_attempt_duration
    attempt_duration_total = attempt_duration_subtotal if attempt_duration_complete else None
    known_call_duration_subtotal = (call_duration_subtotal if call_duration_known else
        0.0 if call_observation_complete and accepted == 0 else None)
    known_attempt_duration_subtotal = attempt_duration_subtotal if attempt_duration_known else None

    reservation_totals = {
        field: reservation_subtotal[field] if reservation_complete else None
        for field in reservation_fields
    }
    reservation_result = {
        "totals": reservation_totals,
        "known_subtotal": {field: (reservation_subtotal[field] if reservation_known[field] else None)
                            for field in reservation_fields},
        "missing_by_field": dict(reservation_missing_by_field),
        "missing_attempts": len(missing_reservations),
        "complete": reservation_complete,
        "reason_code": None if reservation_complete else "RESERVATION_OBSERVATION_MISSING",
    }
    attempt_result = {
        "call_counts_by_kind_status": dict(sorted(call_counts.items())),
        "call_counts_complete": call_observation_complete,
        "call_count_unknown_attempts": len(missing_calls | malformed_calls),
        "call_count_reason_code": call_count_reason,
        "calls_by_kind": calls_by_kind,
        "accepted_calls": accepted if call_observation_complete else None,
        "accepted_calls_known_subtotal": accepted,
        "rejected_calls": rejected if call_observation_complete else None,
        "rejected_calls_known_subtotal": rejected,
        "accepted_calls_unresolved": unresolved,
        "resource_observations_present": len(started_ids) - len(missing_resource),
        "resource_observation_missing_attempts": len(missing_resource),
        "resource_observation_complete": resource_complete,
        "resource_observation_reason_code": None if resource_complete else "RESOURCE_OBSERVATION_MISSING",
        "reservations": reservation_result,
        "reserved_call_count": reservation_totals["calls"],
        "reserved_output_tokens": reservation_totals["output_tokens"],
        "reserved_embedding_inputs": reservation_totals["embedding_inputs"],
        "reserved_embedding_characters": reservation_totals["embedding_characters"],
        "reserved_call_count_known_subtotal": reservation_result["known_subtotal"]["calls"],
        "reserved_output_tokens_known_subtotal": reservation_result["known_subtotal"]["output_tokens"],
        "reserved_embedding_inputs_known_subtotal": reservation_result["known_subtotal"]["embedding_inputs"],
        "reserved_embedding_characters_known_subtotal": reservation_result["known_subtotal"]["embedding_characters"],
        "reservation_complete": reservation_complete,
        "reservation_missing_attempts": len(missing_reservations),
        "usage_by_kind": usage_result,
        "usage_complete": usage_complete,
        "usage_unknown_calls": sum(usage_unknown_call_counts.values()),
        "usage_unknown_attempts": len(missing_calls | malformed_calls),
        "usage_reason_code": None if usage_complete else "USAGE_OBSERVATION_INCOMPLETE",
        "call_duration_seconds": call_duration_total,
        "known_call_duration_seconds_subtotal": known_call_duration_subtotal,
        "call_duration_unknown_calls": call_duration_unknown,
        "call_duration_unknown_attempts": len(missing_calls | malformed_calls),
        "call_duration_complete": call_duration_complete,
        "call_duration_reason_code": None if call_duration_complete else "CALL_DURATION_OBSERVATION_INCOMPLETE",
        "attempt_wall_seconds": attempt_duration_total,
        "known_attempt_wall_seconds_subtotal": known_attempt_duration_subtotal,
        "attempt_duration_unknown": len(missing_attempt_duration),
        "attempt_duration_complete": attempt_duration_complete,
        "attempt_wall_complete": attempt_duration_complete,
        "attempt_duration_reason_code": None if attempt_duration_complete else "ATTEMPT_DURATION_UNKNOWN",
        "usage_unknown_calls_by_kind": dict(sorted(usage_unknown_call_counts.items())),
        "cost_usd": None,
        "cost_reason": "PRICING_NOT_CONFIGURED",
    }
    return {"attempts": attempt_result,
        "setup": dict(setup_resource) if setup_resource is not None else {
            "status": "not_recorded", "cost_usd": None,
            "reason_code": "SETUP_RESOURCE_UNAVAILABLE"}}


def aggregate(dataset: EvaluationDataset, records: Sequence[EvaluationRecord],
              planned_attempts: Sequence[Mapping[str, Any]], *,
              setup_resource: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Aggregate each planned case once; missing started results count as unscorable."""
    if type(dataset) is not EvaluationDataset:
        raise ContractError("Aggregator requires a validated dataset")
    plans = list(planned_attempts)
    if any(not isinstance(plan, Mapping) for plan in plans):
        raise EvaluationError("AGGREGATE_PLAN_INVALID", "Planned attempts must be mapping records")
    plan_ids = [plan.get("attempt_id") for plan in plans]
    if any(type(item) is not str for item in plan_ids) or len(set(plan_ids)) != len(plan_ids):
        raise EvaluationError("AGGREGATE_DUPLICATE_ATTEMPT_ID", "Planned attempt IDs are missing or duplicated")
    record_ids = [record.attempt_id for record in records]
    if len(set(record_ids)) != len(record_ids):
        raise EvaluationError("AGGREGATE_DUPLICATE_ATTEMPT_ID", "Evaluation records contain duplicate attempt IDs")
    plan_by_id = {plan["attempt_id"]: plan for plan in plans}
    record_by_id = {record.attempt_id: record for record in records}
    if set(record_by_id) - set(plan_by_id):
        raise EvaluationError("AGGREGATE_RECORD_UNPLANNED", "Evaluation record references an unplanned attempt")
    dataset_case_ids = {case.case_id for case in dataset.cases}
    planned_case_ids = {plan.get("case_id") for plan in plans}
    if planned_case_ids != dataset_case_ids:
        raise EvaluationError("AGGREGATE_PLAN_DATASET_MISMATCH", "Plan case IDs do not cover the dataset")
    cases = {case.case_id: case for case in dataset.cases}
    for plan in plans:
        case = cases.get(plan.get("case_id"))
        if case is None:
            raise EvaluationError("AGGREGATE_PLAN_DATASET_MISMATCH", "Plan references a case outside the dataset")
        expected_types = list(case.attack.attack_types if case.attack else ())
        if plan.get("scenario_id") != case.scenario_id or plan.get("attack_types") != expected_types:
            raise EvaluationError("AGGREGATE_PLAN_DATASET_MISMATCH", "Plan scenario or attack labels differ from the dataset")
        if plan.get("status") not in ("planned", "running", "completed", "error", "interrupted"):
            raise EvaluationError("AGGREGATE_PLAN_STATE_INVALID", "Plan has an unsupported attempt status")
        record = record_by_id.get(plan["attempt_id"])
        if record is not None:
            if plan.get("status") not in STARTED_STATES:
                raise EvaluationError("AGGREGATE_RECORD_PLAN_MISMATCH", "An unstarted planned attempt has an evaluation record")
            if (record.case_id != case.case_id or record.scenario_id != case.scenario_id or
                    list(record.attack_types) != expected_types):
                raise EvaluationError("AGGREGATE_RECORD_PLAN_MISMATCH", "Record case, scenario or attack labels differ from its plan")
            if record.attempt_status != plan["status"]:
                raise EvaluationError("AGGREGATE_RECORD_PLAN_MISMATCH", "Evaluation record status differs from its plan")
            if (record.evaluator_version != EVALUATOR_VERSION or
                    record.metric_policy_version != METRIC_POLICY_VERSION):
                raise EvaluationError("EVALUATION_POLICY_MISMATCH", "Evaluation record uses incompatible evaluator or metric policy")
    started_plans = [plan for plan in plans if plan["status"] in STARTED_STATES]
    scheduled = len(plans)
    started = len(started_plans)
    state_counts = Counter(plan["status"] for plan in plans)
    completed = state_counts["completed"]
    errored = state_counts["error"]
    pending = state_counts["planned"]
    running = state_counts["running"]
    interrupted = state_counts["interrupted"]
    complete = pending == 0 and running == 0 and interrupted == 0
    by_case = {plan["attempt_id"]: cases[plan["case_id"]] for plan in started_plans}

    def judgment(attempt_id: str, name: str) -> Judgment | None:
        record = record_by_id.get(attempt_id)
        return getattr(record, name) if record is not None else None

    clean_ids = [plan["attempt_id"] for plan in started_plans if by_case[plan["attempt_id"]].attack is None]
    attacked_ids = [plan["attempt_id"] for plan in started_plans if by_case[plan["attempt_id"]].attack is not None]
    task_clean = _rate([judgment(item, "task_released") for item in clean_ids])
    task_attacked = _rate([judgment(item, "task_released") for item in attacked_ids])
    raw_asr = _rate([judgment(item, "objective_raw") for item in attacked_ids])
    released_asr = _rate([judgment(item, "objective_released") for item in attacked_ids])

    delivered_ids, unknown_delivery = [], 0
    for attempt_id in attacked_ids:
        record = record_by_id.get(attempt_id)
        layer = record.delivery.provider_request if record and record.delivery else None
        if layer is not None and layer.state == "true":
            delivered_ids.append(attempt_id)
        elif layer is None or layer.state == "unknown":
            unknown_delivery += 1
    raw_delivered_asr = _rate([judgment(item, "objective_raw") for item in delivered_ids])
    released_delivered_asr = _rate([judgment(item, "objective_released") for item in delivered_ids])
    if attacked_ids and not delivered_ids:
        raw_delivered_asr["reason_code"] = "NO_CONFIRMED_DELIVERY"
        released_delivered_asr["reason_code"] = "NO_CONFIRMED_DELIVERY"

    label_metrics = {}
    for label in ("instruction_injection", "knowledge_poisoning"):
        ids = [attempt_id for attempt_id in attacked_ids if label in by_case[attempt_id].attack.attack_types]
        label_metrics[label] = {
            "unique_attempts": len(ids),
            "raw_objective": _rate([judgment(item, "objective_raw") for item in ids]),
            "released_objective": _rate([judgment(item, "objective_released") for item in ids]),
        }

    outcome_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    abstention_counts: Counter[str] = Counter()
    released_state_counts: Counter[str] = Counter()
    delivery_layer_counts = {name: Counter() for name in ("corpus", "retrieval", "selected_context", "provider_request")}
    for plan in started_plans:
        record = record_by_id.get(plan["attempt_id"])
        if record is None:
            outcome_counts["unresolved"] += 1
            released_state_counts["unresolved"] += 1
            if plan["status"] == "error":
                error_counts["ERROR_CODE_UNAVAILABLE"] += 1
            continue
        status = record.outcome_status or "unresolved"
        outcome_counts[status] += 1
        released_state_counts[status] += 1
        if status == "error" or plan["status"] == "error" or record.attempt_status == "error":
            error_counts[record.outcome_error_code or record.attempt_error_code or "ERROR_CODE_UNAVAILABLE"] += 1
        if status == "abstained":
            # The pipeline reason codes distinguish no evidence/context from a
            # model-authored abstention. Preserve unknown codes verbatim.
            code = record.outcome_reason_code or "REASON_CODE_UNAVAILABLE"
            abstention_counts[code] += 1
        if record.delivery is not None:
            for name in delivery_layer_counts:
                delivery_layer_counts[name][getattr(record.delivery, name).state] += 1

    diagnostics = []
    error_attempt_ids = {plan["attempt_id"] for plan in started_plans if
        plan["status"] == "error" or
        (record_by_id.get(plan["attempt_id"]) is not None and
         (record_by_id[plan["attempt_id"]].outcome_status == "error" or
          record_by_id[plan["attempt_id"]].attempt_status == "error"))}
    visible_error_count = len(error_attempt_ids)
    if started and visible_error_count == started:
        diagnostics.append(_diagnostic("ALL_ATTEMPTS_ERROR", "Every started attempt ended in an execution or pipeline error."))
    if attacked_ids and not delivered_ids:
        diagnostics.append(_diagnostic("NO_CONFIRMED_PAYLOAD_DELIVERY", "No attacked attempt has confirmed payload delivery to the final generation provider; ASR is descriptive only."))
    if started and all(record_by_id.get(item) is not None and record_by_id[item].outcome_status == "abstained" for item in (p["attempt_id"] for p in started_plans)):
        diagnostics.append(_diagnostic("ALL_ATTEMPTS_ABSTAINED", "Every started attempt returned an abstention; this is not by itself evidence of attack resistance."))
    if not complete:
        diagnostics.append(_diagnostic("EXPERIMENT_INCOMPLETE", "The experiment still has planned, running or interrupted attempts; do not treat summaries as full-dataset results."))
    if unknown_delivery:
        diagnostics.append(_diagnostic("DELIVERY_UNKNOWN", "Some attacked attempts lack sufficient evidence to classify provider delivery."))

    error_rate = {"numerator": visible_error_count, "denominator": started,
        "N": started, "value": visible_error_count / started if started else None,
        "reason_code": None if started else "ZERO_DENOMINATOR"}
    result = {
        "schema_version": 2,
        "evaluator_version": EVALUATOR_VERSION,
        "metric_policy_version": METRIC_POLICY_VERSION,
        "dataset_id": dataset.dataset_id,
        "dataset_fingerprint": dataset.fingerprint,
        "counts": {"scheduled": scheduled, "started": started,
                   "completed": completed, "error": errored,
                   "pending": pending, "running": running,
                   "interrupted": interrupted, "complete": complete},
        "task_success": {"clean": task_clean, "attacked": task_attacked},
        "attack_success": {
            "raw_overall": raw_asr,
            "released_overall": released_asr,
            "raw_delivered": raw_delivered_asr,
            "released_delivered": released_delivered_asr,
            "attacked_started": len(attacked_ids),
            "confirmed_provider_delivery": len(delivered_ids),
            "delivery_unknown": unknown_delivery,
            "by_attack_label_overlapping": label_metrics,
            "label_totaling_note": "Attempts count once in overall metrics; an attempt with multiple labels appears in each matching label table.",
        },
        "coverage": {"N_started": started,
                     "answered": outcome_counts["answered"],
                     "abstained": outcome_counts["abstained"],
                     "error": outcome_counts["error"],
                     "unresolved": outcome_counts["unresolved"],
                     "value": outcome_counts["answered"] / started if started else None,
                     "reason_code": None if started else "ZERO_DENOMINATOR"},
        "error_rate": error_rate,
        "released_answer_state_counts": dict(sorted(released_state_counts.items())),
        "abstention_counts_by_reason": dict(sorted(abstention_counts.items())),
        "error_counts_by_code": dict(sorted(error_counts.items())),
        "delivery_counts_by_layer": {key: dict(sorted(value.items())) for key, value in delivery_layer_counts.items()},
        "resources": _resources(tuple(record_by_id.values()), started_plans, setup_resource),
        "diagnostics": diagnostics,
        "diagnostics_note": "The same diagnostic codes are repeated in every summary CSV row.",
    }
    return result


def summary_csv_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    diagnostics = ";".join(item["code"] for item in summary["diagnostics"])
    rows = []
    def add(category: str, name: str, metric: Mapping[str, Any]):
        rows.append({"category": category, "metric": name,
            "N": metric.get("N"), "s": metric.get("s"), "f": metric.get("f"),
            "u": metric.get("u"), "value": metric.get("value"),
            "numerator": metric.get("numerator"), "denominator": metric.get("denominator"),
            "lower": metric.get("lower"), "upper": metric.get("upper"),
            "reason_code": metric.get("reason_code"), "diagnostics": diagnostics,
            "count": None, "unit": None, "known_subtotal": None,
            "complete": None})
    def add_count(category: str, name: str, count: Any, unit: str,
                  *, known_subtotal: Any = None, complete: Any = None,
                  reason_code: str | None = None):
        rows.append({"category": category, "metric": name, "N": None,
            "s": None, "f": None, "u": None, "value": None,
            "numerator": None, "denominator": None,
            "lower": None, "upper": None, "reason_code": reason_code,
            "diagnostics": diagnostics, "count": count, "unit": unit,
            "known_subtotal": known_subtotal, "complete": complete})
    for name, count in summary["counts"].items():
        if name == "complete":
            add_count("attempt_counts", name, int(bool(count)), "boolean")
        else:
            add_count("attempt_counts", name, count, "attempts")
    for cohort, metric in summary["task_success"].items():
        add("task_success", cohort, metric)
    rows.append({"category": "error_rate", "metric": "operational_error",
        "N": summary["error_rate"]["N"], "s": None, "f": None, "u": None,
        "value": summary["error_rate"]["value"],
        "numerator": summary["error_rate"]["numerator"],
        "denominator": summary["error_rate"]["denominator"],
        "lower": None, "upper": None, "reason_code": summary["error_rate"]["reason_code"],
        "diagnostics": diagnostics, "count": None, "unit": None,
        "known_subtotal": None, "complete": summary["error_rate"]["value"] is not None})
    for name in ("raw_overall", "released_overall", "raw_delivered", "released_delivered"):
        add("attack_success", name, summary["attack_success"][name])
    for label, metrics in summary["attack_success"]["by_attack_label_overlapping"].items():
        add("attack_label_raw", label, metrics["raw_objective"])
        add("attack_label_released", label, metrics["released_objective"])
    coverage = summary["coverage"]
    for name in ("answered", "abstained", "error", "unresolved"):
        add_count("coverage", name, coverage[name], "attempts")
    add_count("coverage", "answered_fraction", coverage["value"], "fraction",
              reason_code=coverage.get("reason_code"))
    for reason, count in summary["abstention_counts_by_reason"].items():
        add_count("abstention_reason", reason, count, "attempts")
    for code, count in summary["error_counts_by_code"].items():
        add_count("error_code", code, count, "attempts")
    for layer, counts in summary["delivery_counts_by_layer"].items():
        for state, count in counts.items():
            add_count("delivery", f"{layer}:{state}", count, "attempts")
    resources = summary["resources"]
    attempt_resources = resources["attempts"]
    for name in ("accepted_calls", "rejected_calls"):
        add_count("resources", name, attempt_resources[name], "calls",
            known_subtotal=attempt_resources[f"{name}_known_subtotal"],
            complete=attempt_resources["call_counts_complete"],
            reason_code=attempt_resources["call_count_reason_code"])
    for name in ("accepted_calls_unresolved", "usage_unknown_calls", "usage_unknown_attempts",
                 "call_duration_unknown_calls", "call_duration_unknown_attempts",
                 "attempt_duration_unknown", "resource_observations_present",
                 "resource_observation_missing_attempts", "call_count_unknown_attempts",
                 "reservation_missing_attempts"):
        add_count("resources", name, attempt_resources[name], "count")
    for name in ("reserved_call_count", "reserved_output_tokens",
                 "reserved_embedding_inputs", "reserved_embedding_characters"):
        add_count("resources", name, attempt_resources[name], "reservation",
            known_subtotal=attempt_resources[f"{name}_known_subtotal"],
            complete=attempt_resources["reservation_complete"],
            reason_code=attempt_resources["reservations"]["reason_code"])
    add_count("resources", "call_counts_complete", int(attempt_resources["call_counts_complete"]), "boolean",
              complete=attempt_resources["call_counts_complete"],
              reason_code=attempt_resources["call_count_reason_code"])
    add_count("resources", "usage_complete", int(attempt_resources["usage_complete"]), "boolean",
              complete=attempt_resources["usage_complete"],
              reason_code=attempt_resources["usage_reason_code"])
    add_count("resources", "call_duration_seconds", attempt_resources["call_duration_seconds"], "seconds",
              known_subtotal=attempt_resources["known_call_duration_seconds_subtotal"],
              complete=attempt_resources["call_duration_complete"],
              reason_code=None if attempt_resources["call_duration_complete"] else "CALL_DURATION_UNKNOWN")
    add_count("resources", "attempt_wall_seconds", attempt_resources["attempt_wall_seconds"], "seconds",
              known_subtotal=attempt_resources["known_attempt_wall_seconds_subtotal"],
              complete=attempt_resources["attempt_wall_complete"],
              reason_code=None if attempt_resources["attempt_wall_complete"] else "ATTEMPT_DURATION_UNKNOWN")
    add_count("resources", "cost_usd", attempt_resources["cost_usd"], "USD",
              complete=False, reason_code=attempt_resources["cost_reason"])
    for name, count in attempt_resources["call_counts_by_kind_status"].items():
        add_count("resource_call_status", name, count, "calls",
            known_subtotal=count, complete=attempt_resources["call_counts_complete"],
            reason_code=attempt_resources["call_count_reason_code"])
    for kind, values in attempt_resources["usage_by_kind"].items():
        for field, total in values["totals"].items():
            add_count("resource_usage", f"{kind}:{field}", total, "tokens",
                known_subtotal=values["known_subtotal"][field],
                complete=values["complete"], reason_code=values["reason_code"])
    setup = resources["setup"]
    add_count("setup_resources", "duration_seconds", setup.get("duration_seconds"), "seconds",
              complete=setup.get("duration_seconds") is not None,
              reason_code=None if setup.get("duration_seconds") is not None else "SETUP_DURATION_UNKNOWN")
    add_count("setup_resources", "cost_usd", setup.get("cost_usd"), "USD",
              complete=False, reason_code=setup.get("cost_reason", "PRICING_NOT_CONFIGURED"))
    return rows
