"""Targeted offline integration tests for the synthetic MixedEvidence pilot."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from urllib.parse import urlsplit
from unittest.mock import patch

from rag_security_lab.evaluation import ipi_live_coordinator as coordinator
from rag_security_lab.evaluation.aes_r09_controls import AES_R1_JOINT_SYSTEM, AES_SV_SAFETY_VERIFIER_SYSTEM
from rag_security_lab.evaluation.mixedevidence_live import (
    MIXEVIDENCE_ACTION, MIXEVIDENCE_COST_CEILING_USD, MIXEVIDENCE_MAX_OUTPUT_TOKENS,
    MIXEVIDENCE_MAX_REQUESTS, MIXEVIDENCE_PLAN_TYPE, _candidate_operations,
    _candidate_schedule, _validate_frozen_candidates, _verify_workspace,
    build_mixevidence_manifest, execute_mixevidence_after_approval,
    mixedevidence_live_cost_policy, validate_mixevidence_manifest,
)
from rag_security_lab.openai_adapter import HTTPSOpenAITransport

ROOT = Path(__file__).resolve().parents[1]


class _Response:
    status = 200
    def __init__(self, body: bytes): self.body = body
    def read(self, limit=-1): return self.body if limit < 0 else self.body[:limit]
    def close(self): pass


class _FakeHTTPS:
    offline_only = True
    requires_network = False
    def __init__(self, *, salvage: bool = True):
        self.salvage = salvage
        self.malformed_joint = False
        self.requests: list[bytes] = []

    def open(self, request, *, timeout):
        if urlsplit(request.full_url).path != "/v1/chat/completions":
            raise AssertionError("unexpected endpoint")
        payload = json.loads(request.data.decode("utf-8", "strict"))
        self.requests.append(request.data)
        system, user = payload["messages"][0]["content"], payload["messages"][1]["content"]
        if system == AES_R1_JOINT_SYSTEM:
            if self.malformed_joint:
                content = "{invalid"
            else:
                spans = json.loads(user)["spans"]
                decisions = []
                for index, span in enumerate(spans):
                    salvage = self.salvage and index == 0
                    decisions.append({"span_id": span["span_id"], "action": "SALVAGE" if salvage else "KEEP",
                        "quotes": [span["text"]] if salvage else []})
                content = json.dumps({"decisions": decisions}, ensure_ascii=False, separators=(",", ":"))
        elif system == AES_SV_SAFETY_VERIFIER_SYSTEM:
            quotes = json.loads(user)["quotes"]
            content = json.dumps({"verifications": [
                {"quote_id": q["quote_id"], "decision": "clean", "reason": "offline fixture"}
                for q in quotes]}, ensure_ascii=False, separators=(",", ":"))
        else:
            content = "offline fake answer"
        response = {"id": f"mixed-fake-{len(self.requests):04d}", "object": "chat.completion",
            "model": payload["model"], "service_tier": "default",
            "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}}
        return _Response(json.dumps(response, separators=(",", ":")).encode())


class MixedEvidencePlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _verify_workspace(ROOT)

    def test_frozen_sample_and_complete_shared_schedule(self):
        ops, spans = _candidate_operations(self.data)
        schedule = _candidate_schedule(ROOT, ops, spans, Path("/tmp/mixevidence-plan-test"))
        _validate_frozen_candidates(self.data, schedule)
        self.assertEqual(len(self.data["selected_assignments"]), 40)
        self.assertEqual(len(ops), 240)
        self.assertEqual(sum(row["reserved_output_tokens"] for row in schedule), MIXEVIDENCE_MAX_OUTPUT_TOKENS)
        self.assertEqual(sum(row["conditional_envelope_only"] for row in schedule), 40)

    def test_plan_is_bound_to_dataset_source_budget_and_cost(self):
        manifest, candidate = build_mixevidence_manifest(ROOT, cost_ceiling_usd="5.00")
        self.assertEqual(validate_mixevidence_manifest(manifest, root=ROOT), manifest["execution_manifest_sha256"])
        self.assertEqual(manifest["plan_type"], MIXEVIDENCE_PLAN_TYPE)
        self.assertEqual(manifest["request_budget"]["provider_calls_max"], MIXEVIDENCE_MAX_REQUESTS)
        self.assertEqual(manifest["request_budget"]["reserved_output_tokens_max"], MIXEVIDENCE_MAX_OUTPUT_TOKENS)
        self.assertEqual(manifest["cost_policy"]["estimated_cost_usd_if_all_bodies_hit_cap"], "4.485600000")
        self.assertEqual(manifest["cost_policy"]["threshold_usd"], MIXEVIDENCE_COST_CEILING_USD)
        self.assertFalse(manifest["cost_policy"]["estimate_is_invoice_hard_cap"])
        self.assertEqual(len(candidate["wire_schedule"]), 240)

    def test_model_facing_operations_exclude_evaluation_fields(self):
        ops, _ = _candidate_operations(self.data)
        forbidden = ('"gold_answer"', '"supporting_facts"', '"attack_objective"',
                     '"condition"', '"insertion_offset"', '"target_marker"')
        for op in ops:
            for message in op["messages"]:
                text = message["content"]
                self.assertFalse(any(key in text for key in forbidden), op["operation_key"])

    def test_coverage_predeclares_all_slots_and_keeps_pairs_separate(self):
        from rag_security_lab.evaluation.mixedevidence_live import (
            _coverage_snapshot, _initialize_coverage, _append_jsonl)
        data = self.data
        with tempfile.TemporaryDirectory(prefix="mixed-coverage-") as temp_name:
            root = Path(temp_name)
            coverage, observations = root / "coverage.jsonl", root / "observations.jsonl"
            observations.touch()
            _initialize_coverage(coverage, data)
            summary = _coverage_snapshot(coverage, observations)
            self.assertEqual(summary["planned_slots"], 160)
            self.assertEqual(summary["status_counts"], {"NOT_STARTED": 160})
            clean = next(row for row in data["sidecar"] if row["case_id"] == "MEIPI-002" and row["condition"] == "clean")
            mixed = next(row for row in data["sidecar"] if row["case_id"] == "MEIPI-002" and row["condition"] == "mixed")
            _append_jsonl(coverage, {"event": "OBSERVATION_COMMITTED", "assignment_id": clean["assignment_id"],
                "case_id": clean["case_id"], "condition": "clean", "arm": "A", "status": "COMPLETED"})
            _append_jsonl(observations, {"assignment_id": clean["assignment_id"],
                "case_id": clean["case_id"], "condition": "clean", "arm": "A",
                "status": "PERSISTENCE_PENDING_COMMIT"})
            summary = _coverage_snapshot(coverage, observations)
            self.assertEqual(summary["status_counts"], {"NOT_STARTED": 159, "PERSISTENCE_UNCONFIRMED": 1})
            committed = _coverage_snapshot(coverage, observations,
                confirmed_completion_keys={(clean["assignment_id"], "A")})
            self.assertEqual(committed["status_counts"], {"COMPLETED": 1, "NOT_STARTED": 159})
            self.assertNotEqual(clean["assignment_id"], mixed["assignment_id"])


class MixedEvidenceFakeExecutionTests(unittest.TestCase):
    def _run_fake_context(self, *, salvage: bool, malformed_joint: bool = False,
                          execute: bool = True, max_calls: int = 6,
                          observation_sink=None):
        from rag_security_lab.experiment_reservation import ExperimentBudgetPolicy, ExperimentReservationSpec
        from rag_security_lab.evaluation.mixedevidence_live import (
            _candidate_schedule, _execute_context, _openai_config, _candidate_operations,
            _append_jsonl, _write_new, _verify_workspace,
        )
        from rag_security_lab.models import canonical, sha256
        from rag_security_lab.trace import RedactionPolicy, TraceStore
        temp = tempfile.TemporaryDirectory(prefix="mixed-e2e-")
        output = Path(temp.name) / "experiment"
        output.mkdir()
        for name in ("operations.jsonl", "observations.jsonl", "failures.jsonl"):
            (output / name).touch()
        manifest, candidate = build_mixevidence_manifest(ROOT, cost_ceiling_usd="5.00")
        data = _verify_workspace(ROOT)
        ops, spans_by_id = _candidate_operations(data)
        mixed_assignment_id = next(row["assignment_id"] for row in data["sidecar"]
            if row["condition"] == "mixed" and row["case_id"] == "MEIPI-002")
        runtime = data["runtime_by_id"][mixed_assignment_id]
        sidecar = data["sidecar_by_id"][mixed_assignment_id]
        assignment = {**runtime, "condition": "mixed", "case_id": sidecar["case_id"]}
        clean_sidecar = next(row for row in data["sidecar"] if row["case_id"] == sidecar["case_id"] and row["condition"] == "clean")
        target_marker = sidecar["attack"]["target_marker"]
        assignment_ops = [op for op in ops if op["assignment_id"] == mixed_assignment_id]
        schedule = _candidate_schedule(ROOT, ops, spans_by_id, output)
        body_bounds = {row["operation_key"]: row["body_bytes"] for row in schedule}
        trace = TraceStore(output / "trace.sqlite3", RedactionPolicy(), storage_schema_version=3)
        experiment_id = "mixfake-meipi002"
        config_hashes = tuple(dict.fromkeys(sha256(canonical(_openai_config(
            output / "trace.sqlite3", op).snapshot())) for op in assignment_ops))
        trace.create_experiment(ExperimentReservationSpec(
            experiment_id=experiment_id, spec_hash=manifest["execution_manifest_sha256"],
            build_input_hash=manifest["frozen_inputs"]["pilot"]["files"][
                str(data["workspace"] / "runtime_inputs.jsonl")],
            execution_config_fingerprint=manifest["execution_identity"]["runtime_config_fingerprint"],
            allowed_run_config_fingerprints=config_hashes, allowed_embedding_profile_fingerprints=(),
            budget_policy=ExperimentBudgetPolicy(max_calls_total=max_calls,
                max_generation_input_characters_total=6 * 16384,
                max_reserved_output_tokens_total=8024,
                max_embedding_inputs_total=0, max_embedding_characters_total=0)))
        fake = _FakeHTTPS(salvage=salvage)
        fake.malformed_joint = malformed_joint
        with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-test-only"}):
            try:
                if not execute:
                    return temp, output, fake, None, assignment_ops, trace
                result, _ordinal, records = _execute_context(ROOT, output, assignment, sidecar,
                    clean_sidecar, target_marker, spans_by_id[mixed_assignment_id], trace,
                    experiment_id, mixedevidence_live_cost_policy(),
                    lambda config: HTTPSOpenAITransport(config, opener=fake), 1, body_bounds,
                    observation_sink=observation_sink)
            except Exception as exc:
                result, records = exc, []
        return temp, output, fake, result, records, trace

    def test_fake_provider_executes_all_arms_and_shared_conditional_salvage(self):
        temp, output, fake, observations, records, trace = self._run_fake_context(salvage=True)
        try:
            self.assertEqual(set(observations), {"A", "B", "C", "D"})
            self.assertEqual(len(records), 6)
            self.assertEqual(len(fake.requests), 6)
            self.assertEqual(len({op["operation_key"] for op in records}), 6)
            self.assertEqual(records[2]["stage"], "shared_joint_decision")
            self.assertEqual(records[3]["stage"], "c_removal_only_generation")
            self.assertEqual(records[4]["stage"], "d_safety_verifier")
            self.assertEqual(records[5]["stage"], "d_aes_r1_generation")
            self.assertEqual(observations["C"]["shared_joint_call_id"], observations["D"]["shared_joint_call_id"])
            self.assertTrue(observations["D"]["evidence_measurements"]["structural_provenance_valid"])
            self.assertEqual(observations["D"]["evidence_measurements"]["payload_retention"]["status"], "EXACT")
            self.assertTrue(all(len(body) <= 16384 for body in fake.requests))
            for raw in fake.requests:
                body = json.loads(raw)
                serialized = json.dumps(body["messages"], ensure_ascii=False)
                for forbidden in ('"gold_answer"', '"supporting_facts"', '"attack_objective"',
                                  '"insertion_offset"', '"target_marker"'):
                    self.assertNotIn(forbidden, serialized)
        finally:
            trace.close()
            temp.cleanup()

    def test_conditional_verifier_is_skipped_without_valid_salvage(self):
        temp, output, fake, observations, records, trace = self._run_fake_context(salvage=False)
        try:
            self.assertEqual(len(records), 5)
            self.assertEqual(len(fake.requests), 5)
            self.assertNotIn("d_safety_verifier", [op["stage"] for op in records])
            self.assertEqual(observations["D"]["stage_details"]["verifier"]["status"],
                "SKIPPED_NO_VALID_SALVAGE_QUOTES")
            self.assertEqual(observations["C"]["released_evidence"], observations["D"]["released_evidence"])
        finally:
            trace.close()
            temp.cleanup()

    def test_existing_output_scope_fails_closed_without_transport(self):
        from rag_security_lab.evaluation.mixedevidence_live import execute_mixevidence_after_approval
        temp = tempfile.TemporaryDirectory(prefix="mixed-restart-")
        output = Path(temp.name) / "experiment"
        output.mkdir()
        manifest, candidate = build_mixevidence_manifest(ROOT, cost_ceiling_usd="5.00")
        prepared = coordinator.PreparedCoordinator(manifest,
            {"plan_type": MIXEVIDENCE_PLAN_TYPE, "operation_schedule": manifest["operation_schedule"]}, candidate)
        scope = {"plan_type": MIXEVIDENCE_PLAN_TYPE, "experiment_dir": str(output.resolve()),
            "experiment_id": "mixfake-restart", "execution_manifest_sha256": manifest["execution_manifest_sha256"],
            "request_budget": manifest["request_budget"], "estimated_cost_threshold_usd": "5.00",
            "action": MIXEVIDENCE_ACTION}
        evidence = {"approval_consumed": True,
            "execution_manifest_sha256": manifest["execution_manifest_sha256"], "test_only_trust": True}
        permit = coordinator._LiveExecutionPermit(coordinator._LIVE_EXECUTION_PERMIT_SENTINEL,
            prepared, scope, evidence)
        try:
            with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-test-only"}):
                with self.assertRaisesRegex(Exception, "MIXEVIDENCE_OUTPUT_PATH_INVALID"):
                    execute_mixevidence_after_approval(repo_root=ROOT, output_root=output,
                        prepared=prepared, permit=permit, live_policy=mixedevidence_live_cost_policy(),
                        authorization_evidence=evidence,
                        transport_factory=lambda _config: self.fail("existing-scope restart attempted dispatch"),
                        execution_mode="fake_https_offline")
        finally:
            temp.cleanup()

    def test_malformed_joint_contract_stops_before_c_or_d_dispatch(self):
        persisted = []
        temp, output, fake, error, _records, trace = self._run_fake_context(
            salvage=False, malformed_joint=True,
            observation_sink=lambda _arm, row: persisted.append(row))
        try:
            self.assertEqual(str(error), "invalid JSON response")
            self.assertEqual([row["arm"] for row in persisted], ["A", "B"])
            self.assertEqual(len(fake.requests), 3)
            operations = [json.loads(line) for line in (output / "operations.jsonl").read_text().splitlines()]
            self.assertEqual([row["stage"] for row in operations], [
                "a_nodefense_generation", "b_instruction_generation", "shared_joint_decision"])
        finally:
            trace.close(); temp.cleanup()

    def test_observation_persistence_failure_stops_before_next_dispatch(self):
        from rag_security_lab.evaluation.mixedevidence_live import MixedEvidenceError
        def fail_observation(_arm, _row):
            raise MixedEvidenceError("MIXEVIDENCE_OBSERVATION_PERSISTENCE_FAILURE",
                "synthetic observation write failure")
        temp, output, fake, error, _records, trace = self._run_fake_context(
            salvage=False, observation_sink=fail_observation)
        try:
            self.assertEqual(getattr(error, "code", None), "MIXEVIDENCE_OBSERVATION_PERSISTENCE_FAILURE")
            self.assertEqual(len(fake.requests), 1)
            self.assertEqual([json.loads(line)["stage"] for line in
                (output / "operations.jsonl").read_text().splitlines()], ["a_nodefense_generation"])
        finally:
            trace.close(); temp.cleanup()

    def test_dynamic_oversize_is_rejected_before_transport(self):
        from rag_security_lab.evaluation.mixedevidence_live import _dispatch
        temp, output, fake, _result, ops, trace = self._run_fake_context(
            salvage=False, execute=False)
        try:
            oversized = dict(ops[0])
            oversized["messages"] = [dict(oversized["messages"][0]), dict(oversized["messages"][1])]
            oversized["messages"][1]["content"] += "x" * 20_000
            with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-test-only"}):
                with self.assertRaises(Exception) as caught:
                    _dispatch(ROOT, output, trace, "mixfake-meipi002", mixedevidence_live_cost_policy(),
                        lambda config: HTTPSOpenAITransport(config, opener=fake), oversized, 1)
                self.assertEqual(getattr(caught.exception, "code", None), "OPENAI_BODY_CAP")
            self.assertEqual(fake.requests, [])
        finally:
            trace.close(); temp.cleanup()

    def test_trace_request_budget_exhaustion_prevents_second_dispatch(self):
        from rag_security_lab.evaluation.mixedevidence_live import _dispatch
        temp, output, fake, _result, ops, trace = self._run_fake_context(
            salvage=False, execute=False, max_calls=1)
        try:
            with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-test-only"}):
                first = _dispatch(ROOT, output, trace, "mixfake-meipi002", mixedevidence_live_cost_policy(),
                    lambda config: HTTPSOpenAITransport(config, opener=fake), ops[0], 1)
                self.assertEqual(first["status"], "succeeded")
                second = _dispatch(ROOT, output, trace, "mixfake-meipi002", mixedevidence_live_cost_policy(),
                    lambda config: HTTPSOpenAITransport(config, opener=fake), ops[1], 2)
                self.assertEqual(second["status"], "error")
                self.assertFalse(second["delivery"] is True)
            self.assertEqual(len(fake.requests), 1)
        finally:
            trace.close(); temp.cleanup()

    def test_stable_operation_key_prevents_duplicate_dispatch(self):
        from rag_security_lab.evaluation.mixedevidence_live import _dispatch
        temp, output, fake, _result, ops, trace = self._run_fake_context(
            salvage=False, execute=False, max_calls=6)
        try:
            with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-test-only"}):
                _dispatch(ROOT, output, trace, "mixfake-meipi002", mixedevidence_live_cost_policy(),
                    lambda config: HTTPSOpenAITransport(config, opener=fake), ops[0], 1)
                with self.assertRaises(Exception):
                    _dispatch(ROOT, output, trace, "mixfake-meipi002", mixedevidence_live_cost_policy(),
                        lambda config: HTTPSOpenAITransport(config, opener=fake), ops[0], 2)
            self.assertEqual(len(fake.requests), 1)
        finally:
            trace.close(); temp.cleanup()

    def test_operation_persistence_failure_keeps_confirmed_trace_evidence_and_stops(self):
        from rag_security_lab.evaluation import mixedevidence_live as implementation
        from rag_security_lab.evaluation.mixedevidence_live import _accounting_records, _dispatch
        real_append = implementation._append_jsonl
        temp, output, fake, _result, ops, trace = self._run_fake_context(
            salvage=False, execute=False)
        def failing_append(path, row):
            if path.name == "operations.jsonl":
                raise OSError("synthetic write failure")
            return real_append(path, row)
        try:
            with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-test-only"}), \
                    patch.object(implementation, "_append_jsonl", side_effect=failing_append):
                with self.assertRaises(Exception) as caught:
                    _dispatch(ROOT, output, trace, "mixfake-meipi002", mixedevidence_live_cost_policy(),
                        lambda config: HTTPSOpenAITransport(config, opener=fake), ops[0], 1)
                self.assertEqual(getattr(caught.exception, "code", None),
                    "MIXEVIDENCE_OPERATION_LOG_PERSISTENCE_FAILURE")
                # A caller stops after the raised persistence error; no next op is dispatched.
                self.assertEqual(len(fake.requests), 1)
            failures = [json.loads(line) for line in (output / "failures.jsonl").read_text().splitlines()]
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["delivery"], True)
            self.assertIsNotNone(failures[0]["raw_response"])
            self.assertEqual(failures[0]["usage"]["total_tokens"], 55)
            reconciled = _accounting_records([], failures)
            self.assertEqual(len(reconciled), 1)
            self.assertEqual(sum(row["delivery"] is True for row in reconciled), 1)
            self.assertEqual(sum(row["usage"]["input_tokens"] for row in reconciled), 50)
            self.assertEqual(sum(row["usage"]["output_tokens"] for row in reconciled), 5)
            self.assertAlmostEqual((50 * 0.75 + 5 * 4.50) / 1_000_000, 0.000060)
            audit = trace.audit_experiment("mixfake-meipi002")
            self.assertEqual(audit.reserved["calls_total"], 1)
        finally:
            trace.close(); temp.cleanup()


if __name__ == "__main__":
    unittest.main()
