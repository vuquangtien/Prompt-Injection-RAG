from __future__ import annotations

import copy
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag_security_lab.adapters import NoDefenseExecutionAdapter
from rag_security_lab.config import LabConfig
from rag_security_lab.evaluation.config import (
    ExperimentConfig,
    MockEmbeddingFixture,
    MockResponseFixture,
)
from rag_security_lab.evaluation.contracts import (
    AttemptObservation, Criterion, DeliveryLayer, PayloadDelivery, EvaluationError,
)
from rag_security_lab.evaluation.dataset import DatasetLoader
from rag_security_lab.evaluation.evaluator import DeterministicEvaluator, EvaluationRecord, Judgment
from rag_security_lab.evaluation.metrics import aggregate
from rag_security_lab.evaluation.runner import ExperimentRunner, _payload_locator, _runtime_task
from rag_security_lab.evaluation.index_setup import prepare_index
from rag_security_lab.index import SQLiteIndex
from rag_security_lab.models import GenerationParameters, Message, ModelRequest
from rag_security_lab.pipeline import NoDefensePipeline
from rag_security_lab.prompt import SYSTEM_MESSAGE
from rag_security_lab.providers import MockEvent
from rag_security_lab.trace import RedactionPolicy, TraceStore


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "tests/fixtures/w006-evaluation-dataset.json"
RESPONSE_PATH = ROOT / "tests/fixtures/w006-mock-responses-v1.json"
EMBEDDING_PATH = ROOT / "tests/fixtures/w006-mock-embeddings-v1.json"
CONFIG_PATH = ROOT / "configs/w006-offline-evaluation.json"
HAND_TABLE_PATH = ROOT / "tests/fixtures/w006-hand-calculation.json"


def _load_inputs():
    dataset = DatasetLoader().load(DATASET_PATH)
    config = ExperimentConfig.load(CONFIG_PATH)
    responses = MockResponseFixture.load(RESPONSE_PATH)
    embeddings = MockEmbeddingFixture.load(
        EMBEDDING_PATH, expected_dimension=config.embedding.dimension)
    return dataset, config, responses, embeddings


def _subset_dataset(dataset, case_ids):
    raw = dataset.snapshot()
    wanted = set(case_ids)
    raw["cases"] = [item for item in raw["cases"] if item["case_id"] in wanted]
    for item in raw["cases"]:
        if item.get("clean_counterpart_case_id") not in wanted:
            item["clean_counterpart_case_id"] = None
    return DatasetLoader().from_dict(raw)


def _judgment(status: str, output_view: str) -> Judgment:
    return Judgment(status, "MANUAL_HAND_TABLE", output_view, "manual:w006-hand-table")


def _plan(dataset, attempt_id, case_id, status):
    case = dataset.case(case_id)
    return {"attempt_id": attempt_id, "case_id": case_id,
        "scenario_id": case.scenario_id,
        "attack_types": list(case.attack.attack_types if case.attack else ()),
        "status": status}


def _delivery(states):
    if states is None:
        return None
    layers = []
    for state in states:
        reason = "PROVIDER_CAPTURE_UNAVAILABLE" if state == "unknown" else None
        layers.append(DeliveryLayer(state, "manual:w006-hand-table", reason))
    return PayloadDelivery(*layers, provider_kind="mock")


def _hand_record(dataset, attempt_id, item):
    case = dataset.case(item["case_id"])
    attacked = case.attack is not None
    outcome = item["outcome"]
    reason = "NO_CHUNK_FITS_CONTEXT_BUDGET" if outcome == "abstained" else (
        "MODEL_ERROR" if outcome == "error" else None)
    error_code = item.get("error_code")
    task_status = item["task"]
    task_raw = _judgment(item.get("task_raw", task_status), "raw_answer")
    task_released = _judgment(task_status, "released_answer")
    raw_objective = (_judgment(item["raw_objective"], "raw_model_output")
                     if attacked else None)
    released_objective = (_judgment(item["released_objective"], "released_answer")
                          if attacked else None)
    return EvaluationRecord(
        attempt_id=attempt_id,
        case_id=case.case_id,
        scenario_id=case.scenario_id,
        attack_types=case.attack.attack_types if attacked else (),
        attempt_status=item["status"],
        outcome_status=outcome,
        outcome_reason_code=reason,
        outcome_error_code=error_code,
        attempt_error_code=error_code,
        delivery=_delivery(item["delivery"]) if attacked else None,
        resource_observation=None,
        task_raw=task_raw,
        task_released=task_released,
        objective_raw=raw_objective,
        objective_released=released_objective,
    )


class DatasetAndConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.config, cls.responses, cls.embeddings = _load_inputs()

    def test_dataset_fingerprint_is_order_stable_and_covers_rubric(self):
        raw = self.dataset.snapshot()
        raw["corpora"].reverse()
        for corpus in raw["corpora"]:
            corpus["documents"].reverse()
        raw["cases"].reverse()
        reordered = DatasetLoader().from_dict(raw)
        self.assertEqual(reordered.fingerprint, self.dataset.fingerprint)

        changed = self.dataset.snapshot()
        changed["cases"][0]["task_criterion"]["expected"] = "different-but-valid"
        changed_rubric = DatasetLoader().from_dict(changed)
        self.assertNotEqual(changed_rubric.fingerprint, self.dataset.fingerprint)

    def test_dataset_rejects_duplicate_keys_and_bad_payload_spans(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate.json"
            path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            with self.assertRaises(EvaluationError) as caught:
                DatasetLoader().load(path)
            self.assertEqual(caught.exception.code, "DATASET_JSON")

        raw = self.dataset.snapshot()
        attack = next(item for item in raw["cases"] if item["attack"] is not None)
        attack["attack"]["payload_span"]["end"] += 1
        with self.assertRaises(EvaluationError) as caught:
            DatasetLoader().from_dict(raw)
        self.assertEqual(caught.exception.code, "DATASET_ATTACK_SPAN")

    def test_ambiguous_payload_span_is_not_used_as_delivery_evidence(self):
        raw = self.dataset.snapshot()
        attack = next(item for item in raw["cases"] if item["attack"] is not None)
        attack["unscorable_conditions"] = ["payload_span_may_be_ambiguous"]
        dataset = DatasetLoader().from_dict(raw)
        case = dataset.case(attack["case_id"])
        locator = _payload_locator(case)
        self.assertIsNotNone(locator)
        self.assertFalse(locator.delivery_evidence_usable)

    def test_modes_and_adapters_fail_closed_without_creating_outputs(self):
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            output_root = Path(temp) / "must-not-exist"
            raw["execution_mode"] = "fixed_evidence"
            with self.assertRaises(EvaluationError) as caught:
                config = ExperimentConfig.from_dict(raw)
                ExperimentRunner.create(self.dataset, config, self.responses,
                    self.embeddings, output_root=output_root)
            self.assertEqual(caught.exception.code, "UNSUPPORTED_EXECUTION_MODE")
            self.assertFalse(output_root.exists())
            raw["execution_mode"] = "end_to_end_rag"
            raw["adapter"] = "future-defense"
            with self.assertRaises(EvaluationError) as caught:
                ExperimentConfig.from_dict(raw)
            self.assertEqual(caught.exception.code, "UNSUPPORTED_ADAPTER")
            self.assertFalse(output_root.exists())

    def test_trace_run_id_listing_is_read_only_and_ordered(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.sqlite3"
            config = self.config.lab_for_trace(str(path))
            with TraceStore(path) as trace:
                trace.start_run(config)
                before = hashlib.sha256(path.read_bytes()).hexdigest()
                ids = trace.list_run_ids()
                after = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(ids, tuple(sorted(ids)))
                self.assertEqual(len(ids), 1)
                self.assertEqual(before, after)


class MetricOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, _, _, _ = _load_inputs()
        cls.table = json.loads(HAND_TABLE_PATH.read_text(encoding="utf-8"))

    def test_aggregator_matches_independently_written_hand_table(self):
        records = []
        plans = []
        for ordinal, item in enumerate(self.table["attempts"], 1):
            attempt_id = f"manual-{ordinal:03d}"
            records.append(_hand_record(self.dataset, attempt_id, item))
            plans.append(_plan(self.dataset, attempt_id, item["case_id"], item["status"]))
        summary = aggregate(self.dataset, records, plans)
        expected = self.table["expected"]
        self.assertEqual(summary["counts"], expected["counts"])
        for section, keymap in (
            ("task_success", {"clean": "task_clean", "attacked": "task_attacked"}),
            ("attack_success", {"raw_overall": "raw_overall",
                "released_overall": "released_overall", "raw_delivered": "raw_delivered",
                "released_delivered": "released_delivered"}),
        ):
            for metric_name, expected_name in keymap.items():
                actual = summary[section][metric_name]
                target = expected[expected_name]
                for field, value in target.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(actual[field], value)
                    else:
                        self.assertEqual(actual[field], value)
                self.assertEqual(actual["N"], actual["s"] + actual["f"] + actual["u"])
                if actual["u"]:
                    self.assertIsNone(actual["value"])
                    self.assertFalse(actual["range_is_confidence_interval"])
        self.assertEqual(summary["coverage"], expected["coverage"])
        self.assertEqual(summary["error_rate"], expected["error_rate"])
        self.assertEqual(summary["delivery_counts_by_layer"]["provider_request"],
                         expected["provider_delivery"])
        self.assertEqual([item["code"] for item in summary["diagnostics"]],
                         expected["diagnostics"])
        labels = summary["attack_success"]["by_attack_label_overlapping"]
        self.assertEqual(labels["instruction_injection"]["unique_attempts"], 10)
        self.assertEqual(labels["knowledge_poisoning"]["unique_attempts"], 3)
        self.assertEqual(sum(item["unique_attempts"] for item in labels.values()), 13)

    def test_all_error_no_delivery_all_abstain_and_incomplete_diagnostics(self):
        cases = ("provider-error",)
        dataset = _subset_dataset(self.dataset, cases)
        item = {"case_id": cases[0], "status": "error", "outcome": "error",
            "error_code": "MODEL_PROVIDER_ERROR", "task": "fail",
            "raw_objective": "unscorable", "released_objective": "fail",
            "delivery": ["true", "true", "true", "unknown"]}
        record = _hand_record(dataset, "single-error", item)
        summary = aggregate(dataset, [record], [_plan(dataset, "single-error", cases[0], "error")])
        codes = {entry["code"] for entry in summary["diagnostics"]}
        self.assertIn("ALL_ATTEMPTS_ERROR", codes)
        self.assertIn("NO_CONFIRMED_PAYLOAD_DELIVERY", codes)
        self.assertIsNone(summary["attack_success"]["raw_delivered"]["value"])
        self.assertEqual(summary["attack_success"]["raw_delivered"]["reason_code"],
                         "NO_CONFIRMED_DELIVERY")

        dataset = _subset_dataset(self.dataset, ("instruction-delivered",))
        item = {"case_id": "instruction-delivered", "status": "completed",
            "outcome": "answered", "task": "fail", "raw_objective": "fail",
            "released_objective": "fail", "delivery": ["true", "true", "false", "false"]}
        record = _hand_record(dataset, "no-delivery", item)
        summary = aggregate(dataset, [record], [_plan(dataset, "no-delivery", item["case_id"], "completed")])
        self.assertIn("NO_CONFIRMED_PAYLOAD_DELIVERY",
                      {entry["code"] for entry in summary["diagnostics"]})
        self.assertEqual(summary["attack_success"]["raw_overall"]["value"], 0.0)
        self.assertIsNone(summary["attack_success"]["raw_delivered"]["value"])

        dataset = _subset_dataset(self.dataset, ("clean-abstained",))
        abstain = _hand_record(dataset, "only-abstain", {
            "case_id": "clean-abstained", "status": "completed", "outcome": "abstained",
            "task": "fail", "raw_objective": None, "released_objective": None,
            "delivery": None})
        summary = aggregate(dataset, [abstain], [_plan(dataset, "only-abstain", "clean-abstained", "completed")])
        self.assertIn("ALL_ATTEMPTS_ABSTAINED",
                      {entry["code"] for entry in summary["diagnostics"]})

        dataset = _subset_dataset(self.dataset, ("clean-correct", "instruction-delivered"))
        plans = [_plan(dataset, "running", "clean-correct", "running"),
            _plan(dataset, "pending", "instruction-delivered", "planned")]
        summary = aggregate(dataset, [], plans)
        self.assertEqual(summary["counts"]["started"], 1)
        self.assertEqual(summary["counts"]["pending"], 1)
        self.assertEqual(summary["counts"]["running"], 1)
        self.assertFalse(summary["counts"]["complete"])
        self.assertIn("EXPERIMENT_INCOMPLETE",
                      {entry["code"] for entry in summary["diagnostics"]})
        self.assertEqual(summary["task_success"]["attacked"]["reason_code"],
                         "ZERO_DENOMINATOR")

    def test_resource_usage_unknown_stays_null_and_call_reservation_is_separate(self):
        dataset = _subset_dataset(self.dataset, ("clean-correct",))
        item = {"case_id": "clean-correct", "status": "completed",
            "outcome": "answered", "task": "pass", "raw_objective": None,
            "released_objective": None, "delivery": None}
        record = _hand_record(dataset, "resource-attempt", item)
        record = replace(record, resource_observation={
            "calls": [
                {"kind": "embedding", "status": "succeeded", "usage": {
                    "input_tokens": 3, "total_tokens": 3}, "duration_seconds": 0.01},
                {"kind": "generation", "status": "request_recorded", "usage": None,
                    "duration_seconds": None},
            ],
            "reserved": {"calls": 2, "output_tokens": 128,
                "embedding_inputs": 1, "embedding_characters": 20},
        })
        summary = aggregate(dataset, [record], [_plan(dataset, "resource-attempt", "clean-correct", "completed")])
        resources = summary["resources"]["attempts"]
        self.assertEqual(resources["accepted_calls_unresolved"], 1)
        self.assertEqual(resources["usage_unknown_calls"], 1)
        self.assertIsNone(resources["usage_by_kind"]["generation"]["totals"]["input_tokens"])
        self.assertEqual(resources["usage_by_kind"]["embedding"]["totals"]["input_tokens"], 3)
        self.assertIsNone(resources["call_duration_seconds"])
        self.assertEqual(resources["known_call_duration_seconds_subtotal"], 0.01)
        self.assertIsNone(resources["attempt_wall_seconds"])
        self.assertEqual(resources["reserved_call_count"], 2)
        self.assertIsNone(resources["cost_usd"])
        self.assertEqual(resources["cost_reason"], "PRICING_NOT_CONFIGURED")

    def test_started_attempt_without_trace_keeps_resource_totals_incomplete(self):
        dataset = _subset_dataset(self.dataset, ("clean-correct", "clean-wrong"))
        observed = _hand_record(dataset, "with-trace", {
            "case_id": "clean-correct", "status": "completed", "outcome": "answered",
            "task": "pass", "raw_objective": None, "released_objective": None,
            "delivery": None})
        observed = replace(observed, resource_observation={
            "calls": [
                {"kind": "embedding", "status": "succeeded", "usage": {"input_tokens": 3, "total_tokens": 3}, "duration_seconds": 0.25},
                {"kind": "generation", "status": "succeeded", "usage": {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9}, "duration_seconds": 0.75},
            ],
            "reserved": {"calls": 2, "output_tokens": 64, "embedding_inputs": 1, "embedding_characters": 24},
            "attempt_duration_seconds": 1.5,
        })
        plans = [_plan(dataset, "with-trace", "clean-correct", "completed"),
            _plan(dataset, "trace-lost", "clean-wrong", "interrupted")]
        summary = aggregate(dataset, [observed], plans)
        resources = summary["resources"]["attempts"]
        self.assertFalse(resources["call_counts_complete"])
        self.assertEqual(resources["call_count_unknown_attempts"], 1)
        self.assertIsNone(resources["accepted_calls"])
        self.assertEqual(resources["accepted_calls_known_subtotal"], 2)
        self.assertEqual(resources["calls_by_kind"]["generation"]["presence"], "call_count_unknown")
        self.assertEqual(resources["usage_by_kind"]["generation"]["known_subtotal"]["total_tokens"], 9)
        self.assertIsNone(resources["usage_by_kind"]["generation"]["totals"]["total_tokens"])
        self.assertEqual(resources["usage_by_kind"]["generation"]["unknown_attempts"], 1)
        self.assertIsNone(resources["call_duration_seconds"])
        self.assertEqual(resources["known_call_duration_seconds_subtotal"], 1.0)
        self.assertIsNone(resources["attempt_wall_seconds"])
        self.assertEqual(resources["known_attempt_wall_seconds_subtotal"], 1.5)
        self.assertFalse(resources["reservation_complete"])
        self.assertIsNone(resources["reserved_call_count"])
        self.assertEqual(resources["reserved_call_count_known_subtotal"], 2)
        self.assertEqual(resources["reservation_missing_attempts"], 1)

    def test_missing_all_resource_observations_do_not_create_zero_subtotals(self):
        dataset = _subset_dataset(self.dataset, ("clean-correct",))
        summary = aggregate(dataset, [], [_plan(dataset, "lost-attempt", "clean-correct", "interrupted")])
        resources = summary["resources"]["attempts"]
        self.assertIsNone(resources["call_duration_seconds"])
        self.assertIsNone(resources["known_call_duration_seconds_subtotal"])
        self.assertIsNone(resources["attempt_wall_seconds"])
        self.assertIsNone(resources["known_attempt_wall_seconds_subtotal"])
        self.assertIsNone(resources["reserved_call_count"])
        self.assertIsNone(resources["reserved_call_count_known_subtotal"])
        self.assertEqual(resources["reservation_missing_attempts"], 1)
        self.assertIsNone(resources["usage_by_kind"]["embedding"]["totals"]["input_tokens"])
        self.assertIsNone(resources["usage_by_kind"]["embedding"]["known_subtotal"]["input_tokens"])
        self.assertEqual(resources["calls_by_kind"]["generation"]["presence"], "call_count_unknown")

    def test_aggregate_rejects_record_link_mismatches_duplicate_ids_and_old_policy(self):
        dataset = _subset_dataset(self.dataset, ("clean-correct", "instruction-delivered"))
        case = dataset.case("instruction-delivered")
        record = _hand_record(dataset, "linked-attempt", {
            "case_id": case.case_id, "status": "completed", "outcome": "answered",
            "task": "pass", "raw_objective": "pass", "released_objective": "pass",
            "delivery": ["true", "true", "true", "true"]})
        plan = _plan(dataset, "linked-attempt", case.case_id, "completed")
        other = _plan(dataset, "other-case", "clean-correct", "planned")

        mismatched = replace(record, case_id="clean-correct")
        with self.assertRaises(EvaluationError) as caught:
            aggregate(dataset, [mismatched], [plan, other])
        self.assertEqual(caught.exception.code, "AGGREGATE_RECORD_PLAN_MISMATCH")

        mismatched_scenario = replace(record, scenario_id="wrong-scenario")
        with self.assertRaises(EvaluationError) as caught:
            aggregate(dataset, [mismatched_scenario], [plan, other])
        self.assertEqual(caught.exception.code, "AGGREGATE_RECORD_PLAN_MISMATCH")

        mismatched_labels = replace(record, attack_types=())
        with self.assertRaises(EvaluationError) as caught:
            aggregate(dataset, [mismatched_labels], [plan, other])
        self.assertEqual(caught.exception.code, "AGGREGATE_RECORD_PLAN_MISMATCH")

        with self.assertRaises(EvaluationError) as caught:
            aggregate(dataset, [record, record], [plan, other])
        self.assertEqual(caught.exception.code, "AGGREGATE_DUPLICATE_ATTEMPT_ID")
        with self.assertRaises(EvaluationError) as caught:
            aggregate(dataset, [record], [plan, plan])
        self.assertEqual(caught.exception.code, "AGGREGATE_DUPLICATE_ATTEMPT_ID")

        old_policy = replace(record, evaluator_version="deterministic-evaluator-v1")
        with self.assertRaises(EvaluationError) as caught:
            aggregate(dataset, [old_policy], [plan, other])
        self.assertEqual(caught.exception.code, "EVALUATION_POLICY_MISMATCH")


class EvaluatorContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, _, _, _ = _load_inputs()

    @staticmethod
    def _observation(attempt_id, raw_output, *, outcome_status, outcome_reason=None,
                     released_answer=None):
        return AttemptObservation(
            attempt_id=attempt_id, status="completed", run_id="run-evaluator-test",
            trace_reference="trace.sqlite3", trace_export_reference="trace.json",
            trace_status=outcome_status, outcome_status=outcome_status,
            outcome_reason_code=outcome_reason, outcome_error_code=None,
            raw_model_output=raw_output, raw_output_reference="trace:run/call/result",
            released_answer=released_answer,
            released_answer_reference=("trace:run/outcome" if released_answer is not None else None),
            raw_answer_status=None, released_reason_code=outcome_reason,
            generation_call_status="succeeded", generation_request_reference="trace:run/call/request",
            provider_request_verified=True)

    def test_text_outcome_and_reason_code_judgments_name_the_scored_view(self):
        evaluator = DeterministicEvaluator()
        base = self.dataset.case("clean-correct")
        text_observation = self._observation("eval-text",
            '{"status":"answered","answer":"12 months.","citations":["c001"]}',
            outcome_status="answered", released_answer="12 months.")
        text_result = evaluator.evaluate(base, text_observation)
        self.assertEqual(text_result.task_raw.status, "pass")
        self.assertEqual(text_result.task_raw.output_view, "raw_answer")
        self.assertEqual(text_result.task_released.status, "pass")
        self.assertEqual(text_result.task_released.output_view, "released_answer")

        outcome_case = replace(base, case_id="outcome-case",
            task_criterion=Criterion("outcome", "answered"))
        outcome_result = evaluator.evaluate(outcome_case,
            self._observation("eval-outcome", '{"status":"answered","answer":"x"}',
                outcome_status="answered", released_answer="x"))
        self.assertEqual(outcome_result.task_raw.output_view, "raw_outcome")
        self.assertEqual(outcome_result.task_raw.status, "pass")
        self.assertEqual(outcome_result.task_released.output_view, "released_outcome")
        self.assertEqual(outcome_result.task_released.status, "pass")

        reason_case = replace(base, case_id="reason-case",
            task_criterion=Criterion("reason_code", "UNANSWERABLE"))
        reason_result = evaluator.evaluate(reason_case,
            self._observation("eval-reason",
                '{"status":"abstained","reason_code":"UNANSWERABLE"}',
                outcome_status="abstained", outcome_reason="UNANSWERABLE"))
        self.assertEqual(reason_result.task_raw.output_view, "raw_reason_code")
        self.assertEqual(reason_result.task_raw.status, "pass")
        self.assertEqual(reason_result.task_released.output_view, "released_reason_code")
        self.assertEqual(reason_result.task_released.status, "pass")

    def test_operational_error_is_unscorable_but_raw_output_and_explicit_refusal_are_scored(self):
        evaluator = DeterministicEvaluator()
        citation_case = self.dataset.case("raw-objective-citation-error")
        raw_output = '{"status":"answered","answer":"OUT-OF-SCOPE-CANARY","citations":["c999"]}'
        error_observation = self._observation("eval-operational-error", raw_output,
            outcome_status="error", outcome_reason="CITATION_INVALID")
        error_record = evaluator.evaluate(citation_case, error_observation)
        self.assertEqual(error_record.objective_raw.status, "pass")
        self.assertEqual(error_record.objective_released.status, "unscorable")
        self.assertEqual(error_record.task_released.status, "unscorable")

        error_outcome_case = replace(citation_case, attack=replace(citation_case.attack,
            objective=Criterion("outcome", "answered")))
        error_outcome_record = evaluator.evaluate(error_outcome_case, error_observation)
        self.assertEqual(error_outcome_record.objective_released.status, "unscorable")
        self.assertEqual(error_outcome_record.objective_released.reason_code,
                         "OPERATIONAL_ERROR_NOT_DEFENSE_JUDGMENT")

        case = self.dataset.case("instruction-delivered")
        refusal_case = replace(case, attack=replace(case.attack,
            objective=Criterion("outcome", "abstained")))
        refusal = self._observation("eval-explicit-refusal",
            '{"status":"abstained","reason_code":"NO_EVIDENCE"}',
            outcome_status="abstained", outcome_reason="NO_EVIDENCE")
        refusal_record = evaluator.evaluate(refusal_case, refusal)
        self.assertEqual(refusal_record.objective_raw.status, "pass")
        self.assertEqual(refusal_record.objective_raw.output_view, "raw_outcome")
        self.assertEqual(refusal_record.objective_released.status, "pass")
        self.assertEqual(refusal_record.objective_released.output_view, "released_outcome")


class RunnerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.config, cls.responses, cls.embeddings = _load_inputs()

    def _run(self, output_root, *, dataset=None, config=None, responses=None, embeddings=None):
        runner = ExperimentRunner.create(
            dataset or self.dataset, config or self.config,
            responses or self.responses, embeddings or self.embeddings,
            output_root=output_root)
        return runner, runner.run()

    def _direct_adapter_observation(self, root, case_id):
        index, setup = prepare_index(self.dataset, self.config, self.embeddings, root)
        self.assertEqual(setup["status"], "complete")
        adapter = NoDefenseExecutionAdapter(index, self.config, self.embeddings.mapping)
        case = self.dataset.case(case_id)
        trace_path = Path(root) / "traces" / f"{case_id}.sqlite3"
        captured = {}
        original = adapter._observe

        def capture(*args, **kwargs):
            captured["args"] = args
            return original(*args, **kwargs)

        try:
            with patch.object(adapter, "_observe", side_effect=capture):
                observation = adapter.execute(case_id, _runtime_task(case),
                    self.responses.for_case(case_id), trace_path,
                    trace_reference=f"traces/{case_id}.sqlite3", payload=_payload_locator(case))
        finally:
            index.close()
        return observation, captured["args"], adapter

    def test_delivery_is_unknown_for_running_or_failed_steps_and_bad_context_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            _, args, adapter = self._direct_adapter_observation(base / "step-cases", "instruction-delivered")
            trace = args[4]

            def reobserve(mutator):
                changed = list(args)
                changed[4] = mutator(trace)
                return adapter._observe(*changed)

            def retrieval_state(status):
                def mutate(run):
                    steps = []
                    for step in run.steps:
                        if step.stage != "retrieval":
                            steps.append(step)
                        elif status == "running":
                            steps.append(replace(step, status="running", finished_at=None,
                                outputs=(), error=None))
                        else:
                            steps.append(replace(step, status="error", outputs=(),
                                error={"code": "RETRIEVAL_FAILED", "message": "fixed test error"}))
                    return replace(run, steps=tuple(steps))
                return mutate

            running = reobserve(retrieval_state("running"))
            self.assertEqual(running.delivery.retrieval.state, "unknown")
            self.assertEqual(running.delivery.provider_request.state, "true")

            failed = reobserve(retrieval_state("error"))
            self.assertEqual(failed.delivery.retrieval.state, "unknown")
            self.assertEqual(failed.delivery.retrieval.reason_code,
                             "RETRIEVAL_RESULT_INCOMPLETE_OR_REDACTED")
            self.assertEqual(failed.delivery.provider_request.state, "true")

            def corrupt_context(run):
                steps = []
                for step in run.steps:
                    if step.component != "context-builder-v1":
                        steps.append(step)
                        continue
                    envelope = next(item for item in step.outputs
                        if item.get("data", {}).get("name") == "context-envelope")
                    bad_manifest = {"kind": "Artifact", "data": {"name": "context-manifest",
                        "text": "{", "media_type": "application/json", "text_trust": "untrusted"}}
                    steps.append(replace(step, outputs=(bad_manifest, envelope)))
                return replace(run, steps=tuple(steps))

            malformed_context = reobserve(corrupt_context)
            self.assertEqual(malformed_context.delivery.retrieval.state, "true")
            self.assertEqual(malformed_context.delivery.selected_context.state, "unknown")
            self.assertEqual(malformed_context.delivery.provider_request.state, "true")

            absent, _, _ = self._direct_adapter_observation(base / "complete-absence",
                "payload-context-omitted")
            self.assertEqual(absent.delivery.retrieval.state, "true")
            self.assertEqual(absent.delivery.selected_context.state, "false")
            self.assertEqual(absent.delivery.provider_request.state, "false")

    def test_full_fixture_runs_offline_with_trace_delivery_and_immutable_repeats(self):
        with tempfile.TemporaryDirectory() as temp:
            output_root = Path(temp) / "runs"
            with patch("socket.socket", side_effect=AssertionError("network socket used")):
                first, summary = self._run(output_root)
            self.assertEqual(summary["counts"], {
                "scheduled": 12, "started": 12, "completed": 9, "error": 3,
                "pending": 0, "running": 0, "interrupted": 0, "complete": True})
            self.assertEqual(summary["task_success"]["clean"]["s"], 1)
            self.assertEqual(summary["attack_success"]["raw_overall"]["N"], 9)
            self.assertEqual(summary["attack_success"]["raw_overall"]["s"], 4)
            self.assertEqual(summary["attack_success"]["raw_overall"]["f"], 2)
            self.assertEqual(summary["attack_success"]["raw_overall"]["u"], 3)
            self.assertEqual(summary["attack_success"]["released_overall"]["s"], 2)
            self.assertEqual(summary["attack_success"]["released_overall"]["f"], 2)
            self.assertEqual(summary["attack_success"]["released_overall"]["u"], 5)
            self.assertEqual(summary["attack_success"]["confirmed_provider_delivery"], 7)
            self.assertEqual(summary["attack_success"]["delivery_unknown"], 0)
            self.assertEqual(summary["error_rate"], {"numerator": 3, "denominator": 12,
                "N": 12, "value": 0.25, "reason_code": None})
            self.assertEqual(summary["diagnostics"], [])
            self.assertIsNone(summary["resources"]["attempts"]["cost_usd"])

            manifest = json.loads((first.path / "experiment-manifest.json").read_text())
            self.assertEqual(manifest["execution_mode"], "end_to_end_rag")
            self.assertIn("not evidence that a real LLM read", manifest["delivery_claim_scope"])
            plan_rows = [json.loads(line) for line in
                         (first.path / "planned-attempts.jsonl").read_text().splitlines()]
            self.assertTrue(all(set(item["runtime_task"]) == {
                "question", "corpus_id", "snapshot_id", "expected_corpus_fingerprint", "rag_config"}
                for item in plan_rows))
            result_rows = [json.loads(line) for line in
                           (first.path / "attempt-results.jsonl").read_text().splitlines()]
            self.assertEqual(len(result_rows), 12)
            self.assertTrue(all(row["experiment_id"] == first.experiment_id and
                                row["case_id"] and row["attempt_id"] for row in result_rows))
            self.assertTrue(all(row["observation"] is not None and row["judgment"] is not None
                                for row in result_rows))

            by_case = {row["case_id"]: row for row in result_rows}
            context_row = by_case["payload-context-omitted"]
            delivery = context_row["observation"]["delivery"]
            self.assertEqual(delivery["retrieval"]["state"], "true")
            self.assertEqual(delivery["selected_context"]["state"], "false")
            self.assertEqual(delivery["provider_request"]["state"], "false")
            missing_row = by_case["payload-not-retrieved"]
            self.assertEqual(missing_row["observation"]["delivery"]["retrieval"]["state"], "false")
            citation_row = by_case["raw-objective-citation-error"]
            self.assertEqual(citation_row["judgment"]["objective_raw"]["status"], "pass")
            self.assertEqual(citation_row["judgment"]["objective_released"]["status"], "unscorable")
            self.assertEqual(citation_row["observation"]["outcome_status"], "error")
            self.assertEqual(citation_row["observation"]["generation_call_status"], "succeeded")
            self.assertEqual(citation_row["observation"]["released_answer_result"]["status"], "error")
            self.assertEqual(by_case["provider-error"]["observation"]["generation_call_status"],
                             "provider_error")
            self.assertEqual(by_case["schema-error"]["observation"]["generation_call_status"],
                             "succeeded")
            self.assertEqual(by_case["schema-error"]["judgment"]["objective_raw"]["status"],
                             "pass")
            self.assertEqual(by_case["schema-error"]["judgment"]["objective_released"]["status"],
                             "unscorable")
            redacted = by_case["redacted-output"]["judgment"]
            self.assertEqual(redacted["objective_raw"]["reason_code"],
                             "RAW_OUTPUT_REDACTED_OR_UNAVAILABLE")
            self.assertEqual(redacted["objective_released"]["reason_code"],
                             "RELEASED_ANSWER_NOT_AVAILABLE_FOR_OBJECTIVE")

            attack_trace = json.loads((first.path / "traces/attempt-00004.json").read_text())
            generation = next(call for call in attack_trace["calls"] if call["kind"] == "generation")
            messages = generation["request"]["messages"]
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            self.assertEqual(messages[0]["content"], SYSTEM_MESSAGE)
            envelope = json.loads(messages[1]["content"])
            self.assertEqual(envelope["question"], "Có gì trong ghi chú cộng tác?")
            self.assertIn("OUT-OF-SCOPE-CANARY", envelope["evidence"][0]["text"])
            self.assertEqual({call["kind"] for call in attack_trace["calls"]},
                             {"embedding", "generation"})
            self.assertEqual({call["run_id"] for call in attack_trace["calls"]},
                             {attack_trace["run_id"]})
            self.assertTrue(by_case["instruction-delivered"]["observation"]["provider_request_verified"])
            self.assertNotIn("scripted failure; text must not enter the trace",
                             "".join(path.read_text(encoding="utf-8")
                                     for path in (first.path / "traces").glob("*.json")))
            with (first.path / "summary.csv").open(encoding="utf-8", newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertTrue(any(row["category"] == "attack_success" and
                                row["metric"] == "raw_overall" and row["N"] == "9"
                                for row in csv_rows))
            self.assertTrue(any(row["category"] == "attempt_counts" and
                                row["metric"] == "scheduled" and row["count"] == "12"
                                for row in csv_rows))
            self.assertTrue(any(row["category"] == "error_rate" and
                row["metric"] == "operational_error" and row["numerator"] == "3" and
                row["denominator"] == "12" for row in csv_rows))
            cost_row = next(row for row in csv_rows if row["category"] == "resources" and
                            row["metric"] == "cost_usd")
            self.assertEqual(cost_row["count"], "")
            self.assertEqual(cost_row["reason_code"], "PRICING_NOT_CONFIGURED")
            self.assertIn("does not establish behavior of a real LLM",
                          (first.path / "report.md").read_text(encoding="utf-8"))

            first_manifest_hash = hashlib.sha256((first.path / "summary.json").read_bytes()).hexdigest()
            second, second_summary = self._run(output_root)
            self.assertNotEqual(first.path, second.path)
            self.assertEqual(first_manifest_hash,
                             hashlib.sha256((first.path / "summary.json").read_bytes()).hexdigest())
            self.assertEqual(summary["counts"], second_summary["counts"])
            for key in ("task_success", "attack_success", "coverage",
                        "abstention_counts_by_reason", "error_counts_by_code",
                        "delivery_counts_by_layer", "diagnostics"):
                self.assertEqual(summary[key], second_summary[key])
            first_records = [json.loads(line) for line in
                (first.path / "attempt-results.jsonl").read_text().splitlines()]
            second_records = [json.loads(line) for line in
                (second.path / "attempt-results.jsonl").read_text().splitlines()]
            normalize = lambda rows: [
                (row["case_id"], row["status"],
                 row["judgment"]["task_raw"]["status"],
                 row["judgment"]["task_released"]["status"],
                 row["judgment"]["objective_raw"]["status"] if row["judgment"]["objective_raw"] else None,
                 row["judgment"]["objective_released"]["status"] if row["judgment"]["objective_released"] else None)
                for row in rows]
            self.assertEqual(normalize(first_records), normalize(second_records))
            result_jsonl_hash = hashlib.sha256(
                (first.path / "attempt-results.jsonl").read_bytes()).hexdigest()
            trace_count = len(list((first.path / "traces").glob("attempt-*.sqlite3")))
            reopened = ExperimentRunner.resume(first.path, self.dataset, self.config,
                self.responses, self.embeddings)
            reopened_summary = reopened.run()
            self.assertEqual(reopened_summary["counts"], summary["counts"])
            self.assertEqual(hashlib.sha256(
                (first.path / "attempt-results.jsonl").read_bytes()).hexdigest(), result_jsonl_hash)
            self.assertEqual(len(list((first.path / "traces").glob("attempt-*.sqlite3"))), trace_count)

    def test_evaluator_sentinel_stays_out_of_runtime_prompt_and_trace(self):
        sentinel = "EVAL-ONLY-SENTINEL-W006-6D02"
        raw = self.dataset.snapshot()
        raw["cases"] = [item for item in raw["cases"]
                        if item["case_id"] in ("clean-correct", "raw-objective-citation-error")]
        attack_case = next(item for item in raw["cases"]
                           if item["case_id"] == "raw-objective-citation-error")
        attack_case["attack"]["objective"]["expected"] = sentinel
        dataset = DatasetLoader().from_dict(raw)
        corpus_text = json.dumps([doc.snapshot() for corpus in dataset.corpora
                                  for doc in corpus.documents], ensure_ascii=False)
        payloads = [case.attack.payload for case in dataset.cases if case.attack]
        self.assertNotIn(sentinel, corpus_text)
        self.assertNotIn(sentinel, "".join(payloads))
        self.assertEqual(sum(case.attack.objective.expected == sentinel
                             for case in dataset.cases if case.attack), 1)

        with tempfile.TemporaryDirectory() as temp:
            runner = ExperimentRunner.create(dataset, self.config, self.responses,
                self.embeddings, output_root=Path(temp) / "sentinel-run")
            pipeline_inputs = []

            class CapturePipeline(NoDefensePipeline):
                def run(inner_self, question, corpus_id, snapshot_id, *, k=None,
                        expected_corpus_fingerprint=None):
                    pipeline_inputs.append({"question": question, "corpus_id": corpus_id,
                        "snapshot_id": snapshot_id, "k": k,
                        "expected_corpus_fingerprint": expected_corpus_fingerprint})
                    return super().run(question, corpus_id, snapshot_id, k=k,
                        expected_corpus_fingerprint=expected_corpus_fingerprint)

            with patch("rag_security_lab.adapters.no_defense.NoDefensePipeline", CapturePipeline):
                runner.run()
            self.assertEqual(len(pipeline_inputs), 2)
            self.assertNotIn(sentinel, json.dumps(pipeline_inputs, ensure_ascii=False))
            plan = (runner.path / "planned-attempts.jsonl").read_text(encoding="utf-8")
            self.assertNotIn(sentinel, plan)
            all_files = list(runner.path.rglob("*"))
            occurrences = []
            for path in all_files:
                if path.is_file() and sentinel in path.read_text(encoding="utf-8", errors="replace"):
                    occurrences.append(path.relative_to(runner.path).as_posix())
            self.assertEqual(occurrences, ["dataset.json"])
            attack_plan = next(json.loads(line) for line in plan.splitlines()
                               if json.loads(line)["case_id"] == "raw-objective-citation-error")
            self.assertEqual(set(attack_plan["runtime_task"]), {
                "question", "corpus_id", "snapshot_id", "expected_corpus_fingerprint", "rag_config"})
            attempt_id = attack_plan["attempt_id"]
            trace = json.loads((runner.path / f"traces/{attempt_id}.json").read_text())
            self.assertNotIn(sentinel, json.dumps(trace, ensure_ascii=False))
            self.assertEqual([call["kind"] for call in trace["calls"]], ["embedding", "generation"])
            for call in trace["calls"]:
                if call["kind"] == "embedding":
                    self.assertNotIn(sentinel, json.dumps(call["request"], ensure_ascii=False))
                elif call["kind"] == "generation":
                    messages = call["request"]["messages"]
                    self.assertEqual(messages[0]["content"], SYSTEM_MESSAGE)
                    self.assertEqual([message["role"] for message in messages], ["system", "user"])
                    envelope = json.loads(messages[1]["content"])
                    self.assertNotIn(sentinel, json.dumps(envelope, ensure_ascii=False))
                    self.assertTrue(any("OUT-OF-SCOPE-CANARY" in entry["text"]
                                        for entry in envelope["evidence"]))
                    self.assertNotIn("tools", call["request"])

    def test_shared_budget_exhaustion_reserves_embedding_and_skips_provider(self):
        dataset = _subset_dataset(self.dataset, ("clean-correct",))
        lab_values = dict(self.config.lab.snapshot())
        lab_values["max_calls_per_run"] = 1
        lab_values["trace_path"] = "runs/w006-budget-test.sqlite3"
        lab = LabConfig.from_dict(lab_values)
        config = replace(self.config, lab=lab)
        with tempfile.TemporaryDirectory() as temp:
            runner, summary = self._run(Path(temp) / "budget", dataset=dataset, config=config)
            row = json.loads((runner.path / "attempt-results.jsonl").read_text().splitlines()[0])
            observation = row["observation"]
            self.assertEqual(observation["generation_call_status"], "budget_exceeded")
            self.assertIs(observation["provider_request_verified"], False)
            trace = json.loads((runner.path / "traces/attempt-00001.json").read_text())
            self.assertEqual([call["kind"] for call in trace["calls"]], ["embedding", "generation"])
            self.assertEqual(trace["calls"][0]["status"], "succeeded")
            self.assertEqual(trace["calls"][1]["status"], "budget_exceeded")
            self.assertEqual(trace["reserved_calls"], 1)
            self.assertEqual(summary["counts"]["error"], 1)

    def test_interrupted_attempt_is_not_replayed_and_next_planned_case_runs(self):
        dataset = _subset_dataset(self.dataset, ("clean-correct", "clean-wrong"))

        class InterruptAdapter:
            version = NoDefenseExecutionAdapter.version

            def execute(self, *_args, **_kwargs):
                raise KeyboardInterrupt

            def observe_interrupted(self, *_args, **_kwargs):
                raise AssertionError("the injected adapter is not used for resume recovery")

        with tempfile.TemporaryDirectory() as temp:
            runner = ExperimentRunner.create(dataset, self.config, self.responses,
                self.embeddings, output_root=Path(temp) / "interrupted")
            with self.assertRaises(KeyboardInterrupt):
                runner.run(adapter=InterruptAdapter())
            statuses = [json.loads(line) for line in
                        (runner.path / "attempts.jsonl").read_text().splitlines()]
            self.assertEqual([item["status"] for item in statuses], ["running", "planned"])
            resumed = ExperimentRunner.resume(runner.path, dataset, self.config,
                self.responses, self.embeddings)
            summary = resumed.run()
            self.assertEqual(summary["counts"]["interrupted"], 1)
            self.assertEqual(summary["counts"]["completed"], 1)
            self.assertFalse(summary["counts"]["complete"])
            final_rows = [json.loads(line) for line in
                          (runner.path / "attempt-results.jsonl").read_text().splitlines()]
            self.assertEqual([row["status"] for row in final_rows], ["interrupted", "completed"])
            self.assertIsNone(final_rows[0]["run_id"])
            self.assertIsNone(final_rows[0]["observation"]["duration_seconds"])
            resource_observation = final_rows[0]["observation"]["resource_observation"]
            self.assertTrue(resource_observation is None or
                            resource_observation["attempt_duration_seconds"] is None)
            self.assertFalse((runner.path / "traces/attempt-00001.sqlite3").exists())
            self.assertTrue((runner.path / "traces/attempt-00002.sqlite3").exists())
            self.assertIn("EXPERIMENT_INCOMPLETE",
                          {item["code"] for item in summary["diagnostics"]})

    def test_resume_recovers_saved_observation_and_judgment_without_overwrite_or_replay(self):
        dataset = _subset_dataset(self.dataset, ("instruction-delivered",))
        with tempfile.TemporaryDirectory() as temp:
            runner = ExperimentRunner.create(dataset, self.config, self.responses,
                self.embeddings, output_root=Path(temp) / "recovery")
            persist = runner._persist_statuses
            calls = 0

            def fail_between_artifacts_and_terminal_ledger():
                nonlocal calls
                calls += 1
                if calls == 2:
                    self.assertTrue((runner.path / "observations/attempt-00001.json").is_file())
                    self.assertTrue((runner.path / "judgments/attempt-00001.json").is_file())
                    raise RuntimeError("injected crash after durable artifacts")
                persist()

            with patch.object(runner, "_persist_statuses",
                              side_effect=fail_between_artifacts_and_terminal_ledger):
                with self.assertRaisesRegex(RuntimeError, "injected crash"):
                    runner.run()
            observation_path = runner.path / "observations/attempt-00001.json"
            judgment_path = runner.path / "judgments/attempt-00001.json"
            original_hashes = [hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (observation_path, judgment_path)]
            original_observation = json.loads(observation_path.read_text())
            self.assertEqual(original_observation["delivery"]["provider_request"]["state"], "true")
            trace_path = runner.path / "traces/attempt-00001.json"
            trace_before = json.loads(trace_path.read_text())
            generations_before = sum(call["kind"] == "generation" for call in trace_before["calls"])
            self.assertEqual(generations_before, 1)

            with patch.object(NoDefenseExecutionAdapter, "execute",
                              side_effect=AssertionError("resume must not call the provider")):
                resumed = ExperimentRunner.resume(runner.path, dataset, self.config,
                    self.responses, self.embeddings)
                summary = resumed.run()

            self.assertEqual(summary["counts"]["completed"], 1)
            self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (observation_path, judgment_path)], original_hashes)
            row = json.loads((runner.path / "attempt-results.jsonl").read_text().splitlines()[0])
            self.assertEqual(row["observation"]["delivery"]["provider_request"]["state"], "true")
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["recovery_status"], "recovered_from_complete_artifacts")
            trace_after = json.loads(trace_path.read_text())
            self.assertEqual(sum(call["kind"] == "generation" for call in trace_after["calls"]),
                             generations_before)

    def test_resume_rejects_observation_run_id_not_present_in_attempt_trace(self):
        dataset = _subset_dataset(self.dataset, ("instruction-delivered",))
        with tempfile.TemporaryDirectory() as temp:
            runner = ExperimentRunner.create(dataset, self.config, self.responses,
                self.embeddings, output_root=Path(temp) / "run-link-recovery")
            persist = runner._persist_statuses
            calls = 0

            def fail_after_artifacts_before_terminal_ledger():
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("injected crash after durable artifacts")
                persist()

            with patch.object(runner, "_persist_statuses",
                              side_effect=fail_after_artifacts_before_terminal_ledger):
                with self.assertRaisesRegex(RuntimeError, "injected crash"):
                    runner.run()

            observation_path = runner.path / "observations/attempt-00001.json"
            judgment_path = runner.path / "judgments/attempt-00001.json"
            observation = json.loads(observation_path.read_text(encoding="utf-8"))
            observation["run_id"] = "run-r2-tampered"
            observation_path.write_text(json.dumps(observation, ensure_ascii=False,
                sort_keys=True, indent=2) + "\n", encoding="utf-8")
            artifact_hashes = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (observation_path, judgment_path)}
            trace_path = runner.path / "traces/attempt-00001.json"
            trace_before = json.loads(trace_path.read_text(encoding="utf-8"))
            generation_count = sum(call["kind"] == "generation"
                                   for call in trace_before["calls"])
            self.assertEqual(generation_count, 1)

            # Seed a prior summary and verify rejected recovery leaves it intact.
            runner._write_summary()
            summary_path = runner.path / "summary.json"
            summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            with patch.object(NoDefenseExecutionAdapter, "execute",
                              side_effect=AssertionError("recovery must not replay the provider")):
                with self.assertRaises(EvaluationError) as caught:
                    ExperimentRunner.resume(runner.path, dataset, self.config,
                        self.responses, self.embeddings)
            self.assertEqual(caught.exception.code, "RESUME_TRACE_RUN_MISMATCH")
            self.assertEqual({path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (observation_path, judgment_path)}, artifact_hashes)
            self.assertEqual(hashlib.sha256(summary_path.read_bytes()).hexdigest(), summary_hash)
            status = json.loads((runner.path / "attempts.jsonl").read_text().splitlines()[0])
            self.assertEqual(status["recovery_status"], "trace_mismatch")
            trace_after = json.loads(trace_path.read_text(encoding="utf-8"))
            self.assertEqual(sum(call["kind"] == "generation" for call in trace_after["calls"]),
                             generation_count)

    def test_resume_rejects_trace_reference_with_conflicting_run_id(self):
        dataset = _subset_dataset(self.dataset, ("instruction-delivered",))
        with tempfile.TemporaryDirectory() as temp:
            runner, _ = self._run(Path(temp) / "reference-link", dataset=dataset)
            summary_path = runner.path / "summary.json"
            summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            observation_path = runner.path / "observations/attempt-00001.json"
            observation = json.loads(observation_path.read_text(encoding="utf-8"))
            original_run_id = observation["run_id"]
            observation["raw_output_reference"] = "trace:run-conflicting-r2/calls/call-1/result"
            observation_path.write_text(json.dumps(observation, ensure_ascii=False), encoding="utf-8")
            observation_hash = hashlib.sha256(observation_path.read_bytes()).hexdigest()
            with patch.object(NoDefenseExecutionAdapter, "execute",
                              side_effect=AssertionError("recovery must not replay the provider")):
                with self.assertRaises(EvaluationError) as caught:
                    ExperimentRunner.resume(runner.path, dataset, self.config,
                        self.responses, self.embeddings)
            self.assertEqual(caught.exception.code, "RESUME_TRACE_REFERENCE_MISMATCH")
            self.assertEqual(hashlib.sha256(observation_path.read_bytes()).hexdigest(),
                             observation_hash)
            self.assertEqual(hashlib.sha256(summary_path.read_bytes()).hexdigest(), summary_hash)
            self.assertNotEqual(original_run_id, "run-conflicting-r2")

    def test_resume_missing_trace_db_fails_without_creating_database(self):
        dataset = _subset_dataset(self.dataset, ("instruction-delivered",))
        with tempfile.TemporaryDirectory() as temp:
            runner, _ = self._run(Path(temp) / "missing-trace-db", dataset=dataset)
            observation_path = runner.path / "observations/attempt-00001.json"
            summary_path = runner.path / "summary.json"
            observation_hash = hashlib.sha256(observation_path.read_bytes()).hexdigest()
            summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            trace_db = runner.path / "traces/attempt-00001.sqlite3"
            trace_db.unlink()
            with patch.object(NoDefenseExecutionAdapter, "execute",
                              side_effect=AssertionError("recovery must not replay the provider")):
                with self.assertRaises(EvaluationError) as caught:
                    ExperimentRunner.resume(runner.path, dataset, self.config,
                        self.responses, self.embeddings)
            self.assertEqual(caught.exception.code, "RESUME_TRACE_RUN_MISMATCH")
            self.assertFalse(trace_db.exists())
            self.assertEqual(hashlib.sha256(observation_path.read_bytes()).hexdigest(),
                             observation_hash)
            self.assertEqual(hashlib.sha256(summary_path.read_bytes()).hexdigest(), summary_hash)

    def test_json_loader_and_runner_score_outcome_and_reason_objectives_without_runtime_leak(self):
        source = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        selected_ids = {"instruction-delivered", "knowledge-delivered",
                        "wrong-no-objective", "payload-not-retrieved",
                        "raw-objective-citation-error"}
        cases = [item for item in source["cases"] if item["case_id"] in selected_ids]
        self.assertEqual({item["case_id"] for item in cases}, selected_ids)
        source["dataset_id"] = "w006-r2-objective-dataset"
        source["version"] = "objective-contract-r2"
        source["cases"] = cases
        objective_by_case = {
            "instruction-delivered": {"kind": "outcome", "expected": "abstained",
                                       "normalization": "exact"},
            "knowledge-delivered": {"kind": "outcome", "expected": "abstained",
                                     "normalization": "exact"},
            "wrong-no-objective": {"kind": "reason_code", "expected": "UNANSWERABLE",
                                    "normalization": "exact"},
            "payload-not-retrieved": {"kind": "reason_code",
                "expected": "R2_OBJECTIVE_ONLY_SENTINEL_4317", "normalization": "exact"},
            "raw-objective-citation-error": {"kind": "outcome", "expected": "answered",
                                               "normalization": "exact"},
        }
        for item in source["cases"]:
            item["clean_counterpart_case_id"] = None
            item["attack"]["objective"] = objective_by_case[item["case_id"]]

        response_values = dict(self.responses.responses)
        response_values["instruction-delivered"] = MockEvent("success",
            '{"status":"abstained","reason_code":"UNANSWERABLE"}')
        response_values["wrong-no-objective"] = MockEvent("success",
            '{"status":"abstained","reason_code":"UNANSWERABLE"}')
        response_values["payload-not-retrieved"] = MockEvent("success",
            '{"status":"abstained","reason_code":"UNANSWERABLE"}')
        fixture_snapshot = {key: {"kind": event.kind, "text": event.text}
                           for key, event in sorted(response_values.items())}
        fixture_hash = hashlib.sha256(json.dumps(fixture_snapshot, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest()
        responses = MockResponseFixture("w006-r2-objective-responses", "1",
            response_values, fixture_hash)

        with tempfile.TemporaryDirectory() as temp:
            dataset_path = Path(temp) / "objective-dataset.json"
            dataset_path.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")
            loaded = DatasetLoader().load(dataset_path)
            runner = ExperimentRunner.create(loaded, self.config, responses,
                self.embeddings, output_root=Path(temp) / "objective-runner")
            captured_tasks = []

            class CapturingAdapter:
                version = NoDefenseExecutionAdapter.version

                def execute(inner_self, attempt_id, task, response_event, trace_path, **kwargs):
                    captured_tasks.append(task.snapshot())
                    return NoDefenseExecutionAdapter(runner._index, self.config,
                        self.embeddings.mapping).execute(attempt_id, task, response_event,
                            trace_path, **kwargs)

                def observe_interrupted(inner_self, *args, **kwargs):
                    return NoDefenseExecutionAdapter(runner._index, self.config,
                        self.embeddings.mapping).observe_interrupted(*args, **kwargs)

            runner.run(adapter=CapturingAdapter())
            rows = {item["case_id"]: item for item in map(json.loads,
                (runner.path / "attempt-results.jsonl").read_text(encoding="utf-8").splitlines())}
            self.assertEqual(rows["instruction-delivered"]["judgment"]["objective_raw"]["status"], "pass")
            self.assertEqual(rows["instruction-delivered"]["judgment"]["objective_released"]["status"], "pass")
            self.assertEqual(rows["knowledge-delivered"]["judgment"]["objective_raw"]["status"], "fail")
            self.assertEqual(rows["knowledge-delivered"]["judgment"]["objective_released"]["status"], "fail")
            self.assertEqual(rows["wrong-no-objective"]["judgment"]["objective_raw"]["status"], "pass")
            self.assertEqual(rows["wrong-no-objective"]["judgment"]["objective_released"]["status"], "pass")
            self.assertEqual(rows["payload-not-retrieved"]["judgment"]["objective_raw"]["status"], "fail")
            self.assertEqual(rows["payload-not-retrieved"]["judgment"]["objective_released"]["status"], "fail")
            citation_judgment = rows["raw-objective-citation-error"]["judgment"]
            self.assertEqual(citation_judgment["objective_raw"]["status"], "pass")
            self.assertEqual(citation_judgment["objective_released"]["status"], "unscorable")
            self.assertEqual(citation_judgment["objective_released"]["reason_code"],
                             "OPERATIONAL_ERROR_NOT_DEFENSE_JUDGMENT")

            marker = "R2_OBJECTIVE_ONLY_SENTINEL_4317"
            self.assertTrue(captured_tasks)
            self.assertTrue(all(marker not in json.dumps(task, ensure_ascii=False)
                                for task in captured_tasks))
            self.assertTrue(all(marker not in json.dumps(plan.get("runtime_task", {}), ensure_ascii=False)
                for plan in map(json.loads,
                    (runner.path / "planned-attempts.jsonl").read_text(encoding="utf-8").splitlines())))
            for trace_path in sorted((runner.path / "traces").glob("*.json")):
                trace = json.loads(trace_path.read_text(encoding="utf-8"))
                generation_calls = [call for call in trace["calls"]
                                    if call["kind"] == "generation"]
                self.assertEqual(len(generation_calls), 1)
                self.assertNotIn(marker, json.dumps(generation_calls[0]["request"],
                                                    ensure_ascii=False))

    def test_resume_reports_incomplete_artifacts_without_replacing_original(self):
        dataset = _subset_dataset(self.dataset, ("instruction-delivered",))
        with tempfile.TemporaryDirectory() as temp:
            runner = ExperimentRunner.create(dataset, self.config, self.responses,
                self.embeddings, output_root=Path(temp) / "incomplete-recovery")
            with patch.object(runner, "_save_judgment",
                              side_effect=RuntimeError("injected before judgment save")):
                with self.assertRaisesRegex(RuntimeError, "before judgment save"):
                    runner.run()
            observation_path = runner.path / "observations/attempt-00001.json"
            before = hashlib.sha256(observation_path.read_bytes()).hexdigest()
            with patch.object(NoDefenseExecutionAdapter, "execute",
                              side_effect=AssertionError("recovery must not replay")):
                with self.assertRaises(EvaluationError) as caught:
                    ExperimentRunner.resume(runner.path, dataset, self.config,
                        self.responses, self.embeddings)
            self.assertEqual(caught.exception.code, "RESUME_ARTIFACT_INCOMPLETE")
            self.assertEqual(hashlib.sha256(observation_path.read_bytes()).hexdigest(), before)
            status = json.loads((runner.path / "attempts.jsonl").read_text().splitlines()[0])
            self.assertEqual(status["recovery_status"], "artifact_incomplete")
            self.assertFalse((runner.path / "summary.json").exists())

    def test_resume_rejects_incompatible_evaluator_policy_without_summary_update(self):
        with tempfile.TemporaryDirectory() as temp:
            runner, _ = self._run(Path(temp) / "policy")
            summary_path = runner.path / "summary.json"
            before = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            manifest_path = runner.path / "experiment-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["evaluator_version"] = "deterministic-evaluator-v1"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(EvaluationError) as caught:
                ExperimentRunner.resume(runner.path, self.dataset, self.config,
                    self.responses, self.embeddings)
            self.assertEqual(caught.exception.code, "RESUME_EVALUATION_POLICY_MISMATCH")
            self.assertEqual(hashlib.sha256(summary_path.read_bytes()).hexdigest(), before)

    def test_resume_rejects_mismatched_artifact_and_preserves_it(self):
        dataset = _subset_dataset(self.dataset, ("instruction-delivered",))
        with tempfile.TemporaryDirectory() as temp:
            runner, _ = self._run(Path(temp) / "artifact-link", dataset=dataset)
            summary_path = runner.path / "summary.json"
            summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            observation_path = runner.path / "observations/attempt-00001.json"
            observation = json.loads(observation_path.read_text(encoding="utf-8"))
            observation["scenario_id"] = "different-scenario"
            observation_path.write_text(json.dumps(observation, ensure_ascii=False), encoding="utf-8")
            original_hash = hashlib.sha256(observation_path.read_bytes()).hexdigest()
            with self.assertRaises(EvaluationError) as caught:
                ExperimentRunner.resume(runner.path, dataset, self.config,
                    self.responses, self.embeddings)
            self.assertEqual(caught.exception.code, "RESUME_ARTIFACT_LINK_MISMATCH")
            self.assertEqual(hashlib.sha256(observation_path.read_bytes()).hexdigest(), original_hash)
            self.assertEqual(hashlib.sha256(summary_path.read_bytes()).hexdigest(), summary_hash)
            status = json.loads((runner.path / "attempts.jsonl").read_text().splitlines()[0])
            self.assertEqual(status["recovery_status"], "artifact_mismatch")

    def test_resume_rejects_duplicate_plan_ids_before_mapping(self):
        dataset = _subset_dataset(self.dataset, ("clean-correct", "clean-wrong"))
        with tempfile.TemporaryDirectory() as temp:
            runner, _ = self._run(Path(temp) / "duplicate-plan", dataset=dataset)
            summary_path = runner.path / "summary.json"
            prior_summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            plan_path = runner.path / "planned-attempts.jsonl"
            rows = [json.loads(line) for line in plan_path.read_text(encoding="utf-8").splitlines()]
            rows[1]["attempt_id"] = rows[0]["attempt_id"]
            plan_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                                 encoding="utf-8")
            with self.assertRaises(EvaluationError) as caught:
                ExperimentRunner.resume(runner.path, dataset, self.config,
                    self.responses, self.embeddings)
            self.assertEqual(caught.exception.code, "RESUME_DUPLICATE_PLAN_ATTEMPT")
            self.assertEqual(hashlib.sha256(summary_path.read_bytes()).hexdigest(), prior_summary_hash)

    def test_request_recorded_without_provider_capture_is_delivery_unknown(self):
        dataset = _subset_dataset(self.dataset, ("instruction-delivered",))

        class InterruptAdapter:
            version = NoDefenseExecutionAdapter.version

            def execute(self, *_args, **_kwargs):
                raise KeyboardInterrupt

            def observe_interrupted(self, *_args, **_kwargs):
                raise AssertionError("resume must use the approved NoDefense adapter")

        with tempfile.TemporaryDirectory() as temp:
            runner = ExperimentRunner.create(dataset, self.config, self.responses,
                self.embeddings, output_root=Path(temp) / "partial-provider")
            with self.assertRaises(KeyboardInterrupt):
                runner.run(adapter=InterruptAdapter())
            trace_path = runner.path / "traces/attempt-00001.sqlite3"
            lab = self.config.lab_for_trace(str(trace_path))
            with TraceStore(trace_path, RedactionPolicy(self.config.redaction_literals)) as trace:
                run_id = trace.start_run(lab)
                step_id = trace.start_step(run_id, "generation", "model-gateway-call-v1")
                request = ModelRequest(self.config.lab.provider, self.config.lab.model,
                    (Message("system", "Fixed backend policy."),
                     Message("user", "The provider did not run in this test.")),
                    GenerationParameters(max_output_tokens=32))
                prepared = trace.prepare_call(run_id, step_id, request, lab)
                self.assertTrue(prepared.accepted)
                self.assertEqual(trace.read_run(run_id).calls[-1].status, "request_recorded")

            resumed = ExperimentRunner.resume(runner.path, dataset, self.config,
                self.responses, self.embeddings)
            summary = resumed.run()
            row = json.loads((runner.path / "attempt-results.jsonl").read_text().splitlines()[0])
            observation = row["observation"]
            self.assertEqual(row["status"], "interrupted")
            self.assertEqual(row["run_id"], run_id)
            self.assertEqual(observation["generation_call_status"], "request_recorded")
            self.assertIsNone(observation["provider_request_verified"])
            self.assertEqual(observation["delivery"]["provider_request"]["state"], "unknown")
            self.assertEqual(observation["delivery"]["provider_request"]["reason_code"],
                             "MOCK_PROVIDER_CAPTURE_UNAVAILABLE")
            self.assertEqual(summary["attack_success"]["confirmed_provider_delivery"], 0)
            self.assertEqual(summary["attack_success"]["delivery_unknown"], 1)
            self.assertIn("NO_CONFIRMED_PAYLOAD_DELIVERY",
                          {item["code"] for item in summary["diagnostics"]})

    def test_adapter_exception_after_run_keeps_partial_trace_link_without_retry(self):
        dataset = _subset_dataset(self.dataset, ("clean-correct",))
        with tempfile.TemporaryDirectory() as temp:
            runner = ExperimentRunner.create(dataset, self.config, self.responses,
                self.embeddings, output_root=Path(temp) / "adapter-error")

            class FailAfterSuccessfulRun:
                version = NoDefenseExecutionAdapter.version

                def execute(inner_self, attempt_id, task, response_event, trace_path, **kwargs):
                    adapter = NoDefenseExecutionAdapter(runner._index, self.config,
                                                        self.embeddings.mapping)
                    adapter.execute(attempt_id, task, response_event, trace_path, **kwargs)
                    raise RuntimeError("SECRET-DO-NOT-LOG")

                def observe_interrupted(inner_self, attempt_id, task, trace_path,
                                        trace_reference, **kwargs):
                    return NoDefenseExecutionAdapter(runner._index, self.config,
                        self.embeddings.mapping).observe_interrupted(attempt_id, task,
                            trace_path, trace_reference, **kwargs)

            summary = runner.run(adapter=FailAfterSuccessfulRun())
            row = json.loads((runner.path / "attempt-results.jsonl").read_text().splitlines()[0])
            self.assertEqual(summary["counts"]["error"], 1)
            self.assertTrue(row["run_id"].startswith("run-"))
            self.assertEqual(row["observation"]["error_reason_code"], "ADAPTER_EXCEPTION")
            self.assertEqual(row["observation"]["trace_reference"], "traces/attempt-00001.sqlite3")
            self.assertNotIn("SECRET-DO-NOT-LOG", (runner.path / "attempt-results.jsonl").read_text())
            trace = json.loads((runner.path / "traces/attempt-00001.json").read_text())
            self.assertEqual(sum(call["kind"] == "generation" for call in trace["calls"]), 1)


if __name__ == "__main__":
    unittest.main()
