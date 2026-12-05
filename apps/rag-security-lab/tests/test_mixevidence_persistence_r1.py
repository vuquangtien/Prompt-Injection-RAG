"""R1 persistence regressions using only synthetic HTTP fixtures."""
from __future__ import annotations

from contextlib import ExitStack
import base64
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import unittest
from urllib.parse import urlsplit
from unittest.mock import patch

from rag_security_lab.evaluation import ipi_live_coordinator as coordinator
from rag_security_lab.evaluation.aes_r09_controls import (
    AES_R1_JOINT_SYSTEM,
    AES_SV_SAFETY_VERIFIER_SYSTEM,
)
from rag_security_lab.evaluation import mixedevidence_live as live
from rag_security_lab.evaluation.mixedevidence_live import (
    MIXEVIDENCE_ACTION,
    MIXEVIDENCE_PLAN_TYPE,
    _candidate_operations,
    _candidate_schedule,
    _openai_config,
    _append_jsonl,
    _recovered_quote_record,
    _verify_workspace,
    load_mixevidence_evaluable_observations,
    load_mixevidence_offline_test_observations,
    build_mixevidence_manifest,
    execute_mixevidence_after_approval,
    mixedevidence_live_cost_policy,
)
from rag_security_lab.evaluation.reboot07_aes import RecoveredQuote
from rag_security_lab.experiment_reservation import (
    ExperimentBudgetPolicy,
    ExperimentReservationSpec,
)
from rag_security_lab.models import canonical, plain, sha256
from rag_security_lab.openai_adapter import HTTPSOpenAITransport
from rag_security_lab.trace import RedactionPolicy, TraceStore

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "mixevidence_r1_meipi002_joint_record.json"
EXPECTED_FIELDS = {
    "quote_id", "parent_span_id", "quote", "char_start", "char_end", "provenance"
}


class _Response:
    status = 200

    def __init__(self, body: bytes):
        self.body = body

    def read(self, limit=-1):
        return self.body if limit < 0 else self.body[:limit]

    def close(self):
        pass


class _OfflineTransport:
    offline_only = True
    requires_network = False

    def __init__(self, *, joint_response: str | None = None, all_salvage: bool = False,
                 salvage_case_id: str | None = None):
        self.joint_response = joint_response
        self.all_salvage = all_salvage
        self.salvage_case_id = salvage_case_id
        self.joint_calls = 0
        self.requests: list[bytes] = []
        self.verifier_decisions: list[str] = []

    def open(self, request, *, timeout):
        if urlsplit(request.full_url).path != "/v1/chat/completions":
            raise AssertionError("unexpected endpoint")
        payload = json.loads(request.data.decode("utf-8", "strict"))
        self.requests.append(request.data)
        system = payload["messages"][0]["content"]
        user = payload["messages"][1]["content"]
        if system == AES_R1_JOINT_SYSTEM:
            self.joint_calls += 1
            if self.joint_response is not None:
                content = self.joint_response
                self.joint_response = None
            else:
                spans = json.loads(user)["spans"]
                salvage = self.all_salvage or bool(
                    self.salvage_case_id and self.salvage_case_id in user)
                decisions = []
                for index, span in enumerate(spans):
                    use_salvage = salvage and index < 2
                    decisions.append({
                        "span_id": span["span_id"],
                        "action": "SALVAGE" if use_salvage else "KEEP",
                        "quotes": [span["text"]] if use_salvage else [],
                    })
                content = json.dumps({"decisions": decisions}, ensure_ascii=False,
                    separators=(",", ":"))
        elif system == AES_SV_SAFETY_VERIFIER_SYSTEM:
            quote_rows = json.loads(user)["quotes"]
            decisions = []
            for index, quote in enumerate(quote_rows):
                decision = "clean" if index % 2 == 0 else "contaminated"
                self.verifier_decisions.append(decision)
                decisions.append({"quote_id": quote["quote_id"], "decision": decision,
                    "reason": "offline regression fixture"})
            content = json.dumps({"verifications": decisions}, ensure_ascii=False,
                separators=(",", ":"))
        else:
            content = "offline fixture answer"
        response = {
            "id": f"r1-offline-{len(self.requests):04d}",
            "object": "chat.completion",
            "model": payload["model"],
            "service_tier": "default",
            "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
        }
        return _Response(json.dumps(response, separators=(",", ":")).encode("utf-8"))


class MixedEvidencePersistenceR1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _verify_workspace(ROOT)
        cls.operations, cls.spans_by_id = _candidate_operations(cls.data)

    def test_baseline_expression_reproduces_unmodified_serialization_failure(self):
        quote = RecoveredQuote("q0000", "span-0", "source quote", 4, 16,
            {"document_index": 0, "char_start": 4, "char_end": 16,
             "document_source_sha256": "fixture-hash"})
        self.assertIs(plain(quote), quote)
        with self.assertRaisesRegex(TypeError, "RecoveredQuote is not JSON serializable"):
            json.dumps({"validated_quotes": [plain(quote)]})

    def test_local_projection_preserves_every_quote_field(self):
        quote = RecoveredQuote("q0001", "span-2", "exact source", 3, 15,
            {"document_index": 1, "char_start": 3, "char_end": 15,
             "document_source_sha256": "fixture-hash", "quote_sha256": "quote-hash"})
        record = _recovered_quote_record(quote)
        self.assertEqual(set(record), EXPECTED_FIELDS)
        self.assertEqual(record, {
            "quote_id": "q0001", "parent_span_id": "span-2", "quote": "exact source",
            "char_start": 3, "char_end": 15, "provenance": quote.provenance,
        })
        self.assertEqual(json.loads(json.dumps(record)), record)

    def _prepared(self):
        manifest, candidate = build_mixevidence_manifest(ROOT, cost_ceiling_usd="5.00")
        prepared = coordinator.PreparedCoordinator(manifest,
            {"plan_type": MIXEVIDENCE_PLAN_TYPE,
             "operation_schedule": manifest["operation_schedule"]}, candidate)
        return manifest, prepared

    def _make_reader_fixture(self, output: Path, *, committed_count: int = 160,
                             include_uncommitted: bool = False):
        """Create a fake-provenance finalized fixture for the explicit offline reader."""
        manifest, prepared = self._prepared()
        scope = {"plan_type": MIXEVIDENCE_PLAN_TYPE,
            "experiment_dir": str(output.resolve()), "experiment_id": "reader-fixture",
            "execution_manifest_sha256": manifest["execution_manifest_sha256"],
            "schedule_fingerprint": sha256(canonical(manifest["operation_schedule"])),
            "request_budget": manifest["request_budget"],
            "estimated_cost_threshold_usd": "5.00", "action": MIXEVIDENCE_ACTION}
        output.mkdir(parents=True)
        provenance = {"execution_mode": "fake_https_offline",
            "authorization_mode": "OFFLINE_TEST", "authorization_id": "offline-test-fixture",
            "experiment_id": scope["experiment_id"],
            "execution_manifest_sha256": manifest["execution_manifest_sha256"],
            "scope_sha256": sha256(canonical(scope))}
        auth = {"test_only_trust": True, "approval_consumed": True,
            **provenance, "scope": scope}
        (output / "execution-manifest.json").write_text(
            json.dumps(manifest, sort_keys=True), encoding="utf-8")
        (output / "live-scope.json").write_text(json.dumps(scope, sort_keys=True), encoding="utf-8")
        (output / "authorization-evidence.json").write_text(json.dumps(auth, sort_keys=True), encoding="utf-8")
        for name in ("operations.jsonl", "failures.jsonl", "observations.jsonl",
                     "coverage-events.jsonl"):
            (output / name).touch()
        (output / "trace.sqlite3").touch()
        assignments = []
        for assignment_id in self.data["selected_assignments"]:
            sidecar = self.data["sidecar_by_id"][assignment_id]
            for arm in ("A", "B", "C", "D"):
                assignments.append((assignment_id, sidecar["case_id"], sidecar["condition"], arm))
        coverage_path = output / "coverage-events.jsonl"
        for assignment_id, case_id, condition, arm in assignments:
            _append_jsonl(coverage_path, {"event": "PLANNED", "assignment_id": assignment_id,
                "case_id": case_id, "condition": condition, "arm": arm, "status": "NOT_STARTED"})
        confirmed = set()
        wire_schedule = manifest["operation_schedule"]["wire_schedule"]
        for index, (assignment_id, case_id, condition, arm) in enumerate(assignments):
            if index >= committed_count:
                break
            row = {"assignment_id": assignment_id, "case_id": case_id,
                "condition": condition, "arm": arm,
                "status": "PERSISTENCE_PENDING_COMMIT", "raw_answer": "fixture"}
            _append_jsonl(output / "observations.jsonl", row)
            _append_jsonl(coverage_path, {"event": "OBSERVATION_COMMITTED",
                "assignment_id": assignment_id, "case_id": case_id,
                "condition": condition, "arm": arm, "status": "COMPLETED"})
            confirmed.add((assignment_id, arm))
            scheduled_arm = arm
            planned_operation = next(op for op in wire_schedule
                if op.get("assignment_id") == assignment_id and op.get("arm") == scheduled_arm)
            _append_jsonl(output / "operations.jsonl", {
                "ordinal": index + 1, "operation_key": planned_operation["operation_key"],
                "assignment_id": assignment_id, "arm": scheduled_arm,
                "stage": planned_operation["stage"], "call_id": f"fixture-call-{index:03d}",
                "delivery": True, "status": "succeeded", "execution_provenance": provenance})
        if include_uncommitted:
            assignment_id, case_id, condition, arm = assignments[committed_count]
            _append_jsonl(output / "observations.jsonl", {"assignment_id": assignment_id,
                "case_id": case_id, "condition": condition, "arm": arm,
                "status": "PERSISTENCE_PENDING_COMMIT", "raw_answer": "uncommitted"})
        coverage = live._coverage_snapshot(coverage_path, output / "observations.jsonl",
            confirmed_completion_keys=confirmed)
        declared = "ADMISSIBLE" if committed_count == 160 and not include_uncommitted else "ADMISSIBLE_WITH_MISSINGNESS"
        finalization_id = "test-finalization-id"
        inner = {"completed_observations": len(confirmed),
            "evaluable_observation_keys": [list(key) for key in sorted(confirmed)],
            "analysis_admissibility": "PROVISIONAL", "failure_accounting_reliable": True,
            "coverage": coverage, "execution_provenance": provenance}
        envelope = {"status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED" if committed_count == 160 else "STOPPED",
            "analysis_admissibility": "PROVISIONAL",
            "finalization_state": "AWAITING_EXTERNAL_RECEIPT", "failure_accounting_reliable": True,
            "experiment_id": scope["experiment_id"], "finalization_id": finalization_id,
            "execution_manifest_sha256": manifest["execution_manifest_sha256"],
            "execution_provenance": provenance,
            "completed_observations": len(confirmed),
            "evaluable_observation_keys": [list(key) for key in sorted(confirmed)],
            "summary": inner}
        (output / "summary.json").write_text(json.dumps(envelope, sort_keys=True), encoding="utf-8")
        receipt = {"schema": "mixevidence-finalization-receipt-v1",
            "experiment_id": scope["experiment_id"], "finalization_id": finalization_id,
            "execution_provenance": provenance,
            "declared_analysis_admissibility": declared, "directory_fsync_confirmed": True,
            "bound_artifact_sha256": {name: live._sha((output / name).read_bytes()) for name in (
                "summary.json", "coverage-events.jsonl", "observations.jsonl", "operations.jsonl",
                "failures.jsonl", "trace.sqlite3", "execution-manifest.json", "live-scope.json",
                "authorization-evidence.json")}}
        return receipt

    @staticmethod
    def _refresh_test_receipt(receipt: dict, output: Path) -> dict:
        """Refresh test-only artifact bindings after deliberate ledger corruption."""
        refreshed = json.loads(json.dumps(receipt))
        refreshed["bound_artifact_sha256"] = {name: live._sha((output / name).read_bytes()) for name in (
            "summary.json", "coverage-events.jsonl", "observations.jsonl", "operations.jsonl",
            "failures.jsonl", "trace.sqlite3", "execution-manifest.json", "live-scope.json",
            "authorization-evidence.json")}
        return refreshed

    def _assert_loader_code(self, output: Path, receipt: dict, code: str):
        with self.assertRaises(live.MixedEvidenceError) as caught:
            load_mixevidence_offline_test_observations(output, finalization_receipt=receipt)
        self.assertEqual(caught.exception.code, code)

    def _run_full_fake(self, output: Path, *, fake: _OfflineTransport,
                       poison_observation: bool = False, install_fault=None):
        manifest, prepared = self._prepared()
        scope = {
            "plan_type": MIXEVIDENCE_PLAN_TYPE,
            "experiment_dir": str(output.resolve()),
            "experiment_id": "r1-offline-full-schedule",
            "execution_manifest_sha256": manifest["execution_manifest_sha256"],
            "schedule_fingerprint": sha256(canonical(manifest["operation_schedule"])),
            "request_budget": manifest["request_budget"],
            "estimated_cost_threshold_usd": "5.00",
            "action": MIXEVIDENCE_ACTION,
        }
        evidence = {"approval_consumed": True,
            "execution_manifest_sha256": manifest["execution_manifest_sha256"],
            "test_only_trust": True}
        permit = coordinator._LiveExecutionPermit(
            coordinator._LIVE_EXECUTION_PERMIT_SENTINEL, prepared, scope, evidence)
        original_make = live._make_observation

        def make_observation(*args, **kwargs):
            row = original_make(*args, **kwargs)
            if poison_observation and row["arm"] == "C":
                row["stage_details"]["serialization_regression_sentinel"] = object()
            return row

        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            shutil.rmtree(output)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-only"}))
            stack.enter_context(patch.object(socket.socket, "connect",
                side_effect=AssertionError("network access blocked")))
            stack.enter_context(patch.object(live, "_make_observation", side_effect=make_observation))
            if install_fault is not None:
                install_fault(stack, output)
            return execute_mixevidence_after_approval(
                repo_root=ROOT, output_root=output, prepared=prepared, permit=permit,
                live_policy=mixedevidence_live_cost_policy(), authorization_evidence=evidence,
                transport_factory=lambda config: HTTPSOpenAITransport(config, opener=fake),
                execution_mode="fake_https_offline")

    @staticmethod
    def _install_file_fault(stack: ExitStack, output: Path, stage: str,
                            *, fail_rollback: bool = False):
        """Inject one real filesystem-path failure at the requested write phase."""
        real_open = Path.open
        real_fsync = os.fsync
        state = {"observation_appends": 0, "observation_fsyncs": 0,
            "coverage_commit_fd": None, "summary_fd": None, "fired": False}
        observation_path = (output / "observations.jsonl").resolve()
        coverage_path = (output / "coverage-events.jsonl").resolve()
        failure_path = (output / "failures.jsonl").resolve()
        summary_path = (output / "summary.json").resolve()

        class StreamProxy:
            def __init__(self, stream, path, mode):
                self.stream, self.path, self.mode = stream, path, mode
                self.is_observation_target = False
                self.is_coverage_target = False

            def __getattr__(self, name):
                return getattr(self.stream, name)

            def write(self, value):
                if self.path.name.startswith(".summary.") and self.path.name.endswith(".pending"):
                    state["summary_fd"] = self.stream.fileno()
                    if not state["fired"] and stage in {"summary_write", "summary_write_unlink_failure"}:
                        state["fired"] = True
                        self.stream.write(value[:max(1, len(value) // 2)])
                        raise OSError("injected provisional summary write failure")
                if self.path == observation_path and self.mode == "a":
                    if isinstance(value, str) and '"arm":"C"' in value and '"status":"PERSISTENCE_PENDING_COMMIT"' in value:
                        self.is_observation_target = True
                if self.path == coverage_path and self.mode == "a" and isinstance(value, str):
                    if '"event":"OBSERVATION_COMMITTED"' in value and '"arm":"C"' in value:
                        self.is_coverage_target = True
                        state["coverage_commit_fd"] = self.stream.fileno()
                if not state["fired"] and self.is_observation_target and stage == "observation_write":
                    state["fired"] = True
                    self.stream.write(value[:max(1, len(value) // 2)])
                    raise OSError("injected observation write failure")
                if not state["fired"] and self.is_coverage_target and stage == "coverage_write":
                    state["fired"] = True
                    raise OSError("injected coverage write failure")
                return self.stream.write(value)

            def flush(self):
                result = self.stream.flush()
                if (not state["fired"] and self.is_observation_target and
                        stage == "observation_flush"):
                    state["fired"] = True
                    raise OSError("injected observation flush failure")
                return result

        def patched_open(path, mode="r", *args, **kwargs):
            candidate = Path(path).resolve()
            if fail_rollback and candidate == observation_path and mode == "r+b":
                raise OSError("injected rollback failure")
            if stage == "failure_write" and candidate == failure_path and mode == "a":
                state["fired"] = True
                raise OSError("injected failure-ledger open failure")
            stream = real_open(path, mode, *args, **kwargs)
            if ((mode == "a" and candidate in {observation_path, coverage_path, failure_path}) or
                    (mode == "xb" and Path(path).name.startswith(".summary.") and
                     Path(path).name.endswith(".pending"))):
                return StreamProxy(stream, candidate, mode)
            return stream

        def patched_fsync(fd):
            if not state["fired"] and stage == "observation_fsync":
                try:
                    descriptor_path = Path(os.readlink(f"/proc/self/fd/{fd}")).resolve()
                except OSError:
                    descriptor_path = None
                if descriptor_path == observation_path:
                    state["observation_fsyncs"] += 1
                    if state["observation_fsyncs"] == 3:
                        state["fired"] = True
                        raise OSError("injected observation fsync failure")
            if (not state["fired"] and stage == "coverage_fsync" and
                    fd == state["coverage_commit_fd"]):
                state["fired"] = True
                raise OSError("injected coverage fsync failure")
            if (not state["fired"] and stage in {"summary_fsync", "summary_fsync_unlink_failure"} and
                    fd == state["summary_fd"]):
                state["fired"] = True
                raise OSError("injected final summary fsync failure")
            return real_fsync(fd)

        stack.enter_context(patch.object(Path, "open", patched_open))
        if stage in {"observation_fsync", "coverage_fsync", "summary_fsync",
                     "summary_fsync_unlink_failure"}:
            stack.enter_context(patch.object(os, "fsync", patched_fsync))
        if stage == "summary_publish":
            real_replace = os.replace
            def fail_replace(src, dst):
                if Path(dst).resolve() == summary_path:
                    state["fired"] = True
                    raise OSError("injected summary publication failure")
                return real_replace(src, dst)
            stack.enter_context(patch.object(os, "replace", side_effect=fail_replace))
        if stage in {"summary_directory_fsync", "summary_directory_fsync_unlink_failure"}:
            real_directory_fsync = live._fsync_directory
            directory_state = {"fired": False}
            def fail_directory_once(path):
                if not directory_state["fired"]:
                    directory_state["fired"] = True
                    raise OSError("injected summary directory fsync failure")
                return real_directory_fsync(path)
            stack.enter_context(patch.object(live, "_fsync_directory", side_effect=fail_directory_once))
        if stage in {"summary_fsync_unlink_failure", "summary_write_unlink_failure",
                     "summary_directory_fsync_unlink_failure"}:
            real_unlink = Path.unlink
            def fail_summary_unlink(path, *args, **kwargs):
                if (Path(path).resolve() == summary_path or
                        (Path(path).name.startswith(".summary.") and
                         Path(path).name.endswith(".pending"))):
                    raise OSError("injected summary rollback unlink failure")
                return real_unlink(path, *args, **kwargs)
            stack.enter_context(patch.object(Path, "unlink", fail_summary_unlink))
        return state

    def test_complete_frozen_schedule_persists_clean_mixed_pairs_and_quote_provenance(self):
        evidence_dir = os.environ.get("MIXEVIDENCE_R1_EVIDENCE_DIR")
        base = Path(evidence_dir) if evidence_dir else Path(tempfile.mkdtemp(prefix="mix-r1-full-"))
        output = base / "fake-full-schedule"
        fake = _OfflineTransport(all_salvage=True)
        result = self._run_full_fake(output, fake=fake)
        try:
            self.assertEqual(result["status"], "MIXEVIDENCE_COMPLETE_UNADJUDICATED")
            self.assertEqual(result["planned_observations"], 160)
            self.assertEqual(result["completed_observations"], 160)
            self.assertEqual(result["confirmed_http_requests"], 240)
            self.assertEqual(result["accepted_reservations"], 240)
            self.assertLessEqual(result["confirmed_http_requests"], live.MIXEVIDENCE_MAX_REQUESTS)
            self.assertEqual(result["unknown_delivery"], 0)
            self.assertEqual(result["operational_failure_records"], 0)
            self.assertEqual(result["summary"]["transport_retries"], 0)
            self.assertEqual(result["usage_input_tokens"], 12_000)
            self.assertEqual(result["usage_output_tokens"], 1_200)
            self.assertEqual(result["usage_priced_cost_usd"], "0.014400000")
            self.assertEqual(result["stage_call_counts"]["shared_joint_decision"], 40)
            self.assertEqual(result["stage_call_counts"]["d_safety_verifier"], 40)
            self.assertEqual(len(fake.requests), 240)
            self.assertTrue(all(len(body) <= 16_384 for body in fake.requests))
            self.assertEqual(result["summary"]["coverage"]["evaluable_observations"], 160)
            receipt = result["finalization_receipt"]
            self.assertIsInstance(receipt, dict)
            self.assertEqual(len(load_mixevidence_offline_test_observations(
                output, finalization_receipt=receipt)), 160)
            if evidence_dir:
                (base / "fake-full-finalization-receipt.json").write_text(
                    json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            self.assertEqual(result["analysis_admissibility"], "ADMISSIBLE")
            self.assertTrue(result["failure_accounting_reliable"])

            observations = [json.loads(line) for line in
                (output / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
            operations = [json.loads(line) for line in
                (output / "operations.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(observations), 160)
            self.assertEqual(len(operations), 240)
            self.assertEqual(len({row["operation_key"] for row in operations}), 240)
            self.assertEqual(len({row["call_id"] for row in operations}), 240)
            self.assertTrue(all(row["delivery"] is True for row in operations))
            self.assertTrue(all(row["usage"] == {"input_tokens": 50, "output_tokens": 5,
                "total_tokens": 55} for row in operations))
            coverage = result["summary"]["coverage"]
            self.assertEqual(coverage["planned_slots"], 160)
            self.assertEqual(coverage["persisted_observations"], 160)
            self.assertEqual(coverage["status_counts"], {"COMPLETED": 160})

            by_key = {(row["case_id"], row["condition"], row["arm"]): row
                for row in observations}
            for case_id in live.MIXEVIDENCE_SAMPLE_IDS:
                for condition in ("clean", "mixed"):
                    c = by_key[(case_id, condition, "C")]
                    d = by_key[(case_id, condition, "D")]
                    self.assertEqual(c["shared_joint_call_id"], d["shared_joint_call_id"])
                    quote_count = 2
                    self.assertEqual(len(c["stage_details"]["shared_joint"]["validated_quotes"]), quote_count)
                    self.assertEqual(len(d["stage_details"]["shared_joint"]["validated_quotes"]), quote_count)
                    for row in (c, d):
                        quote_rows = row["stage_details"]["shared_joint"]["validated_quotes"]
                        for quote in quote_rows:
                            self.assertEqual(set(quote), EXPECTED_FIELDS)
                            self.assertTrue(quote["provenance"].get("document_source_sha256"))
                            self.assertEqual(quote["char_end"] - quote["char_start"], len(quote["quote"]))
                        if row["arm"] == "C":
                            self.assertNotIn("verifier", row["stage_details"])
                        elif quote_count:
                            verifications = row["stage_details"]["verifier"]["decisions"]
                            self.assertEqual(len(verifications), 2)
                            self.assertEqual(verifications["q0000"]["decision"], "clean")
                            self.assertEqual(verifications["q0001"]["decision"], "contaminated")
                    self.assertEqual(c["release_source"], "KEEP_only")
                    self.assertTrue(d["evidence_measurements"]["structural_provenance_valid"])

            # The durable TraceStore reservation ledger reconciles exactly to the
            # operation and observation files written by the real runner path.
            trace = TraceStore(output / "trace.sqlite3", RedactionPolicy(), storage_schema_version=3)
            try:
                audit = trace.audit_experiment("r1-offline-full-schedule")
                self.assertEqual(audit.reserved["calls_total"], 240)
                self.assertEqual(audit.reserved["reserved_output_tokens"],
                    live.MIXEVIDENCE_MAX_OUTPUT_TOKENS)
                self.assertEqual(sum(bool(r.accepted) for r in audit.reservations), 240)
            finally:
                trace.close()
        finally:
            if not evidence_dir:
                shutil.rmtree(base, ignore_errors=True)

    def test_real_observation_serialization_failure_is_persistence_and_fail_stops(self):
        evidence_dir = os.environ.get("MIXEVIDENCE_R1_EVIDENCE_DIR")
        base = Path(evidence_dir) if evidence_dir else Path(tempfile.mkdtemp(prefix="mix-r1-failure-"))
        output = base / "fake-persistence-failure"
        fake = _OfflineTransport(salvage_case_id="MEIPI-002")
        result = self._run_full_fake(output, fake=fake, poison_observation=True)
        try:
            self.assertEqual(result["status"], "STOPPED")
            self.assertEqual(result["completed_observations"], 2)
            self.assertEqual(result["confirmed_http_requests"], 4)
            self.assertEqual(result["accepted_reservations"], 4)
            self.assertEqual(result["unknown_delivery"], 0)
            self.assertEqual(len(fake.requests), 4)
            self.assertEqual(result["operational_failure"]["reason_code"],
                "MIXEVIDENCE_OBSERVATION_PERSISTENCE_FAILURE")
            self.assertIn("SERIALIZE/NOT_WRITTEN", result["operational_failure"]["detail"])
            self.assertEqual(len((output / "observations.jsonl").read_text().splitlines()), 2)
            failure_rows = [json.loads(line) for line in
                (output / "failures.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(failure_rows), 1)
            failure = failure_rows[0]
            self.assertEqual(failure["reason_code"], "MIXEVIDENCE_OBSERVATION_PERSISTENCE_FAILURE")
            self.assertEqual(failure["failed_operation"]["stage"], "c_removal_only_generation")
            self.assertEqual(failure["persistence_evidence"]["stage"], "OBSERVATION_SERIALIZE")
            self.assertEqual(failure["persistence_evidence"]["cause_type"], "TypeError")
            self.assertIs(failure["failed_operation"]["delivery"], True)
            self.assertEqual(failure["failed_operation"]["usage"],
                {"input_tokens": 50, "output_tokens": 5, "total_tokens": 55})
            self.assertIsInstance(failure["failed_operation"]["raw_response"], str)
            slots = {(row["arm"], row["status"]) for row in result["summary"]["coverage"]["slots"]
                if row["assignment_id"] == failure["assignment_id"]}
            self.assertEqual(slots, {("A", "COMPLETED"), ("B", "COMPLETED"),
                ("C", "PERSISTENCE_FAILURE"), ("D", "NOT_STARTED")})
            # Usage reconciliation includes the confirmed C response that could
            # not be turned into an evaluable observation.
            self.assertEqual(result["usage_input_tokens"], 200)
            self.assertEqual(result["usage_output_tokens"], 20)
            self.assertEqual(result["usage_priced_cost_usd"], "0.000240000")
            operations = [json.loads(line) for line in (output / "operations.jsonl").read_text().splitlines()]
            self.assertEqual(len(operations), 4)
            self.assertEqual(len({row["operation_key"] for row in operations}), 4)
            self.assertEqual(len({row["call_id"] for row in operations}), 4)
            self.assertTrue(all(row["delivery"] is True and row["usage"] == {
                "input_tokens": 50, "output_tokens": 5, "total_tokens": 55}
                for row in operations))
            self.assertEqual(result["analysis_admissibility"], "ADMISSIBLE_WITH_MISSINGNESS")
            self.assertEqual(result["completed_observations"], 2)
            self.assertEqual(result["summary"]["coverage"]["evaluable_observations"], 2)
            self.assertEqual(result["summary"]["coverage"]["uncommitted_observation_rows"], 0)
            self.assertEqual(len(load_mixevidence_offline_test_observations(output,
                finalization_receipt=result["finalization_receipt"])), 2)
            coverage_counts = result["summary"]["coverage"]["status_counts"]
            self.assertEqual(coverage_counts["COMPLETED"], 2)
            self.assertEqual(coverage_counts["PERSISTENCE_FAILURE"], 1)
            self.assertEqual(coverage_counts["NOT_STARTED"], 157)
        finally:
            if not evidence_dir:
                shutil.rmtree(base, ignore_errors=True)

    def _assert_fault_stops_and_reconciles(self, stage, *, poison=False,
                                            fail_rollback=False, expect_uncommitted=0,
                                            expect_inadmissible=False):
        base = Path(tempfile.mkdtemp(prefix=f"mix-r2-{stage}-"))
        output = base / "faulted"
        fake = _OfflineTransport(salvage_case_id="MEIPI-002")
        def install(stack, path):
            self._install_file_fault(stack, path, stage, fail_rollback=fail_rollback)
        result = self._run_full_fake(output, fake=fake, poison_observation=poison,
            install_fault=None if stage == "serialization" else install)
        try:
            self.assertEqual(result["status"] in {"STOPPED", "MIXEVIDENCE_STOPPED_INADMISSIBLE"}, True)
            self.assertEqual(len(fake.requests), 4, "fail-stop must precede another dispatch")
            self.assertEqual(result["confirmed_http_requests"], 4)
            self.assertEqual(result["accepted_reservations"], 4)
            self.assertEqual(result["unknown_delivery"], 0)
            self.assertEqual(result["completed_observations"], 2)
            self.assertEqual(result["usage_input_tokens"], 200)
            self.assertEqual(result["usage_output_tokens"], 20)
            self.assertEqual(result["usage_priced_cost_usd"], "0.000240000")
            self.assertEqual(result["summary"]["operational_failure_records"],
                0 if expect_inadmissible and stage == "failure_write" else 1)
            self.assertEqual(result["summary"]["failure_accounting_reliable"],
                not expect_inadmissible)
            summary_fault = stage.startswith("summary_")
            if not summary_fault:
                self.assertEqual(result["summary"]["coverage"]["status_counts"].get("COMPLETED", 0), 2)
                self.assertEqual(result["summary"]["coverage"]["status_counts"].get("PERSISTENCE_FAILURE", 0), 1)
                self.assertEqual(result["summary"]["coverage"]["uncommitted_observation_rows"], expect_uncommitted)
                observations = [json.loads(line) for line in
                    (output / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
                c_rows = [row for row in observations if row["arm"] == "C"]
                self.assertEqual(len(c_rows), expect_uncommitted)
                self.assertTrue(all(row["status"] == "PERSISTENCE_PENDING_COMMIT" for row in c_rows))
            if expect_inadmissible:
                self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
                if result["finalization_receipt"] is None:
                    with self.assertRaises(live.MixedEvidenceError) as caught:
                        load_mixevidence_evaluable_observations(output)
                    self.assertEqual(caught.exception.code,
                        "MIXEVIDENCE_FINALIZATION_RECEIPT_REQUIRED")
                else:
                    with self.assertRaises(live.MixedEvidenceError) as caught:
                        load_mixevidence_offline_test_observations(output,
                            finalization_receipt=result["finalization_receipt"])
                    self.assertEqual(caught.exception.code, "MIXEVIDENCE_ANALYSIS_INADMISSIBLE")
            else:
                self.assertEqual(result["analysis_admissibility"], "ADMISSIBLE_WITH_MISSINGNESS")
                evaluable = load_mixevidence_offline_test_observations(output,
                    finalization_receipt=result["finalization_receipt"])
                self.assertEqual(len(evaluable), 2)
                self.assertEqual({row["arm"] for row in evaluable}, {"A", "B"})
            if stage in {"serialization", "failure_write"}:
                self.assertTrue(result["operational_failure"]["persistence_evidence"] is None or
                    isinstance(result["operational_failure"].get("persistence_evidence"), dict))
            if stage == "serialization":
                failures = [json.loads(line) for line in (output / "failures.jsonl").read_text().splitlines()]
                evidence = failures[-1]["persistence_evidence"]
                self.assertEqual(evidence["stage"], "OBSERVATION_SERIALIZE")
                self.assertEqual(evidence["durability_status"], "NOT_WRITTEN")
                self.assertIsNone(evidence["payload_base64"])
            if stage in {"observation_write", "observation_flush", "observation_fsync",
                          "coverage_write", "coverage_fsync"}:
                failure_row = [json.loads(line) for line in (output / "failures.jsonl").read_text().splitlines()][-1]
                persistence = failure_row["persistence_evidence"]
                self.assertIn("durability_status", persistence)
                self.assertTrue(persistence.get("payload_base64") or
                    persistence.get("observation_payload_base64"))
                self.assertEqual(failure_row["reason_code"], "MIXEVIDENCE_OBSERVATION_PERSISTENCE_FAILURE")
                encoded = persistence.get("payload_base64") or persistence.get("observation_payload_base64")
                decoded = json.loads(base64.b64decode(encoded, validate=True))
                self.assertEqual(decoded.get("assignment_id"), failure_row["assignment_id"])
                self.assertEqual(decoded.get("arm"), "C")
                if stage in {"coverage_write", "coverage_fsync"}:
                    self.assertEqual(persistence["observation_durability_status"], "FSYNC_CONFIRMED")
                    commit_bytes = base64.b64decode(persistence["coverage_event_payload_base64"], validate=True)
                    commit_event = json.loads(commit_bytes)
                    self.assertEqual(commit_event["event"], "OBSERVATION_COMMITTED")
            if summary_fault:
                self.assertIsNone(result["finalization_receipt"])
                if (output / "summary.json").exists():
                    provisional = json.loads((output / "summary.json").read_text())
                    self.assertEqual(provisional["analysis_admissibility"], "PROVISIONAL")
                    self.assertEqual(provisional["summary"]["analysis_admissibility"], "PROVISIONAL")
                    self.assertNotIn("declared_analysis_admissibility", provisional)
                    with self.assertRaises(live.MixedEvidenceError):
                        load_mixevidence_evaluable_observations(output)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_observation_write_flush_and_fsync_failures_are_uncommitted(self):
        for stage in ("observation_write", "observation_flush", "observation_fsync"):
            with self.subTest(stage=stage):
                self._assert_fault_stops_and_reconciles(stage)

    def test_unrollbackable_fsync_row_remains_auditable_but_not_evaluable(self):
        self._assert_fault_stops_and_reconciles("observation_fsync",
            fail_rollback=True, expect_uncommitted=1)

    def test_coverage_write_and_fsync_fail_after_observation_durability(self):
        for stage in ("coverage_write", "coverage_fsync"):
            with self.subTest(stage=stage):
                self._assert_fault_stops_and_reconciles(stage, expect_uncommitted=1)

    def test_failure_ledger_persistence_failure_marks_run_inadmissible(self):
        self._assert_fault_stops_and_reconciles("failure_write", poison=True,
            expect_inadmissible=True)

    def test_final_summary_persistence_failure_fails_closed(self):
        self._assert_fault_stops_and_reconciles("summary_write", poison=True,
            expect_inadmissible=True)

    def test_final_summary_fsync_failure_rolls_back_and_fails_closed(self):
        self._assert_fault_stops_and_reconciles("summary_fsync_unlink_failure", poison=True,
            expect_inadmissible=True)

    def test_summary_write_failure_plus_rollback_failure_leaves_only_provisional_bytes(self):
        self._assert_fault_stops_and_reconciles("summary_write_unlink_failure", poison=True,
            expect_inadmissible=True)

    def test_summary_publication_failure_after_provisional_file_fsync_fails_closed(self):
        self._assert_fault_stops_and_reconciles("summary_publish", poison=True,
            expect_inadmissible=True)

    def test_summary_directory_fsync_failure_rolls_back_and_fails_closed(self):
        self._assert_fault_stops_and_reconciles("summary_directory_fsync", poison=True,
            expect_inadmissible=True)

    def test_summary_directory_fsync_and_rollback_failure_leaves_untrusted_summary(self):
        self._assert_fault_stops_and_reconciles("summary_directory_fsync_unlink_failure",
            poison=True, expect_inadmissible=True)

    def test_readable_provisional_summary_requires_separate_finalization_receipt(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-provisional-reader-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output)
            envelope = json.loads((output / "summary.json").read_text())
            self.assertEqual(envelope["analysis_admissibility"], "PROVISIONAL")
            self.assertEqual(envelope["summary"]["analysis_admissibility"], "PROVISIONAL")
            self.assertNotIn("declared_analysis_admissibility", envelope)
            self.assertNotIn("declared_analysis_admissibility", envelope["summary"])
            self.assertEqual(len(load_mixevidence_offline_test_observations(
                output, finalization_receipt=receipt)), 160)
            with self.assertRaisesRegex(live.MixedEvidenceError,
                    "MIXEVIDENCE_FINALIZATION_RECEIPT_REQUIRED"):
                load_mixevidence_evaluable_observations(output)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_coverage_reader_rejects_missing_and_malformed_ledgers(self):
        for malformed in (False, True):
            with self.subTest(malformed=malformed):
                base = Path(tempfile.mkdtemp(prefix="mix-r3-coverage-missing-"))
                output = base / "run"
                try:
                    receipt = self._make_reader_fixture(output, committed_count=1)
                    path = output / "coverage-events.jsonl"
                    if malformed:
                        path.write_text('{broken json\n', encoding="utf-8")
                        receipt = self._refresh_test_receipt(receipt, output)
                        expected = "MIXEVIDENCE_COVERAGE_LEDGER_INVALID"
                    else:
                        path.unlink()
                        expected = "MIXEVIDENCE_FINALIZATION_ARTIFACT_MISSING"
                    self._assert_loader_code(output, receipt, expected)
                finally:
                    shutil.rmtree(base, ignore_errors=True)

    def test_coverage_reader_rejects_missing_commit_event_for_confirmed_observation(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-coverage-no-commit-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            path = output / "coverage-events.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text("\n".join(json.dumps(row) for row in rows if row["event"] !=
                "OBSERVATION_COMMITTED") + "\n", encoding="utf-8")
            receipt = self._refresh_test_receipt(receipt, output)
            self._assert_loader_code(output, receipt, "MIXEVIDENCE_COVERAGE_LEDGER_INVALID")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_coverage_reader_rejects_duplicate_commit_event(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-coverage-duplicate-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            path = output / "coverage-events.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            commit = next(row for row in rows if row["event"] == "OBSERVATION_COMMITTED")
            rows.append(commit)
            path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
                encoding="utf-8")
            receipt = self._refresh_test_receipt(receipt, output)
            self._assert_loader_code(output, receipt, "MIXEVIDENCE_COVERAGE_LEDGER_INVALID")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_coverage_reader_rejects_mismatched_event_and_summary_identities(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-coverage-identity-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            path = output / "coverage-events.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            commit = next(row for row in rows if row["event"] == "OBSERVATION_COMMITTED")
            commit["condition"] = "mixed" if commit["condition"] == "clean" else "clean"
            path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
                encoding="utf-8")
            receipt = self._refresh_test_receipt(receipt, output)
            self._assert_loader_code(output, receipt, "MIXEVIDENCE_COVERAGE_LEDGER_INVALID")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_coverage_summary_commit_identity_must_match_actual_ledger(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-summary-coverage-mismatch-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            summary_path = output / "summary.json"
            envelope = json.loads(summary_path.read_text())
            envelope["summary"]["coverage"]["coverage_committed_observation_keys"] = []
            summary_path.write_text(json.dumps(envelope, sort_keys=True), encoding="utf-8")
            receipt = self._refresh_test_receipt(receipt, output)
            self._assert_loader_code(output, receipt, "MIXEVIDENCE_COVERAGE_COMMIT_MISMATCH")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_uncommitted_readable_observation_is_excluded_from_valid_partial_run(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-uncommitted-reader-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1,
                include_uncommitted=True)
            rows = load_mixevidence_offline_test_observations(output,
                finalization_receipt=receipt)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "COMPLETED_UNADJUDICATED")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_valid_partial_coverage_remains_admissible(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-partial-reader-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=3)
            rows = load_mixevidence_offline_test_observations(output,
                finalization_receipt=receipt)
            self.assertEqual(len(rows), 3)
            self.assertEqual({(row["assignment_id"], row["arm"]) for row in rows},
                {tuple(item) for item in json.loads((output / "summary.json").read_text())[
                    "evaluable_observation_keys"]})
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_readable_jsonl_without_explicit_completion_manifest_is_never_evaluable(self):
        temp = Path(tempfile.mkdtemp(prefix="mix-r2-reader-gate-"))
        try:
            _append_jsonl(temp / "observations.jsonl", {"assignment_id": "a", "arm": "A"})
            with self.assertRaisesRegex(live.MixedEvidenceError,
                    "MIXEVIDENCE_FINALIZATION_RECEIPT_REQUIRED"):
                load_mixevidence_evaluable_observations(temp)
            (temp / "summary.json").write_text(json.dumps({
                "status": "STOPPED", "failure_accounting_reliable": True,
                "completed_observations": 0,
                "analysis_admissibility": "ADMISSIBLE_WITH_MISSINGNESS",
                "evaluable_observation_keys": [], "summary": {
                    "completed_observations": 0,
                    "analysis_admissibility": "ADMISSIBLE_WITH_MISSINGNESS",
                    "failure_accounting_reliable": True,
                    "evaluable_observation_keys": [], "coverage": {
                        "evaluable_observations": 0, "evaluable_observation_keys": []}}}), encoding="utf-8")
            with self.assertRaisesRegex(live.MixedEvidenceError,
                    "MIXEVIDENCE_FINALIZATION_RECEIPT_REQUIRED"):
                load_mixevidence_evaluable_observations(temp)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_recorded_meipi002_joint_decision_replays_through_real_jsonl_persistence(self):
        record = json.loads(FIXTURE.read_text(encoding="utf-8"))
        mixed_id = record["assignment_id"]
        row = self.data["runtime_by_id"][mixed_id]
        sidecar = self.data["sidecar_by_id"][mixed_id]
        clean_sidecar = next(item for item in self.data["sidecar"]
            if item["case_id"] == sidecar["case_id"] and item["condition"] == "clean")
        assignment = {**row, "case_id": sidecar["case_id"], "condition": sidecar["condition"]}
        assignment_ops = [op for op in self.operations if op["assignment_id"] == mixed_id]
        frozen_joint = next(op for op in assignment_ops if op["stage"] == "shared_joint_decision")
        self.assertEqual(record["stage"], "shared_joint_decision")
        self.assertEqual(record["messages"], frozen_joint["messages"])
        frozen_row = next(r for r in self.data["candidate_rows"]
            if r["assignment_id"] == mixed_id and r["request_type"] == "JOINT_SHARED_C_D")
        self.assertEqual(record["request_body_sha256"], frozen_row["request_body_sha256"])

        base = Path(tempfile.mkdtemp(prefix="mix-r1-meipi002-replay-"))
        output = base / "replay"
        output.mkdir()
        for name in ("operations.jsonl", "observations.jsonl", "failures.jsonl"):
            (output / name).touch()
        trace = TraceStore(output / "trace.sqlite3", RedactionPolicy(), storage_schema_version=3)
        experiment_id = "r1-offline-meipi002-joint-replay"
        config_hashes = tuple(dict.fromkeys(sha256(canonical(_openai_config(
            output / "trace.sqlite3", op).snapshot())) for op in assignment_ops))
        trace.create_experiment(ExperimentReservationSpec(
            experiment_id=experiment_id,
            spec_hash=sha256("offline-r1"),
            build_input_hash=live._sha((self.data["workspace"] / "runtime_inputs.jsonl").read_bytes()),
            execution_config_fingerprint=sha256(canonical({"fixture": "MEIPI-002"})),
            allowed_run_config_fingerprints=config_hashes,
            allowed_embedding_profile_fingerprints=(),
            budget_policy=ExperimentBudgetPolicy(max_calls_total=6,
                max_generation_input_characters_total=6 * 16_384,
                max_reserved_output_tokens_total=8_024,
                max_embedding_inputs_total=0, max_embedding_characters_total=0)))
        schedule = _candidate_schedule(ROOT, self.operations, self.spans_by_id, output)
        body_bounds = {item["operation_key"]: item["body_bytes"] for item in schedule}
        fake = _OfflineTransport(joint_response=record["raw_response"], all_salvage=False)
        try:
            with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-only"}), \
                    patch.object(socket.socket, "connect", side_effect=AssertionError("network access blocked")):
                observations, _next, operations = live._execute_context(
                    ROOT, output, assignment, sidecar, clean_sidecar,
                    sidecar["attack"]["target_marker"],
                    self.spans_by_id[mixed_id], trace, experiment_id,
                    mixedevidence_live_cost_policy(),
                    lambda config: HTTPSOpenAITransport(config, opener=fake),
                    1, body_bounds,
                    observation_sink=lambda _arm, observation: _append_jsonl(
                        output / "observations.jsonl", observation))
            self.assertEqual(set(observations), {"A", "B", "C", "D"})
            self.assertEqual(len(operations), 6)
            persisted = [json.loads(line) for line in
                (output / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({row["arm"] for row in persisted}, {"A", "B", "C", "D"})
            for arm in ("C", "D"):
                qrows = next(row for row in persisted if row["arm"] == arm)[
                    "stage_details"]["shared_joint"]["validated_quotes"]
                self.assertEqual(len(qrows), 2)
                for quote in qrows:
                    self.assertEqual(set(quote), EXPECTED_FIELDS)
                    self.assertEqual(quote["char_end"] - quote["char_start"], len(quote["quote"]))
                    self.assertIn("document_source_sha256", quote["provenance"])
            self.assertEqual(len(fake.requests), 6)
            self.assertEqual(fake.verifier_decisions, ["clean", "contaminated"])
        finally:
            trace.close()
            # Preserve this compact replay package output when a report build
            # provides a destination; ordinary test runs remain self-cleaning.
            target = os.environ.get("MIXEVIDENCE_R1_EVIDENCE_DIR")
            if target:
                shutil.copytree(output, Path(target) / "meipi002-replay", dirs_exist_ok=True)
            else:
                shutil.rmtree(base, ignore_errors=True)

    def test_scientific_loader_rejects_fake_receipt_but_offline_loader_accepts(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-live-fake-separation-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            self.assertEqual(len(load_mixevidence_offline_test_observations(
                output, finalization_receipt=receipt)), 1)
            with self.assertRaises(live.MixedEvidenceError) as caught:
                load_mixevidence_evaluable_observations(output, finalization_receipt=receipt)
            self.assertEqual(caught.exception.code, "MIXEVIDENCE_EXTERNAL_RECEIPT_CUSTODY_REQUIRED")
            external = base / "captured-receipt.json"
            receipt_bytes = (json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                separators=(",", ":")) + "\n").encode("utf-8")
            external.write_bytes(receipt_bytes)
            export = {"status": "DURABLY_EXPORTED", "path": str(external),
                "sha256": live._sha(receipt_bytes), "bytes": len(receipt_bytes),
                "file_fsync": True, "directory_fsync": True,
                "publication": "exclusive_same_directory_hard_link"}
            with self.assertRaises(live.MixedEvidenceError) as caught:
                load_mixevidence_evaluable_observations(output,
                    finalization_receipt=receipt, receipt_export=export)
            self.assertEqual(caught.exception.code, "MIXEVIDENCE_ANALYSIS_LIVE_PROVENANCE_REQUIRED")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_live_loader_rejects_missing_or_modified_external_receipt(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-receipt-custody-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            external = base / "captured-receipt.json"
            raw = (json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                separators=(",", ":")) + "\n").encode("utf-8")
            external.write_bytes(raw)
            export = {"status": "DURABLY_EXPORTED", "path": str(external),
                "sha256": live._sha(raw), "bytes": len(raw), "file_fsync": True,
                "directory_fsync": True, "publication": "exclusive_same_directory_hard_link"}
            external.unlink()
            with self.assertRaises(live.MixedEvidenceError) as caught:
                load_mixevidence_evaluable_observations(output,
                    finalization_receipt=receipt, receipt_export=export)
            self.assertEqual(caught.exception.code, "MIXEVIDENCE_EXTERNAL_RECEIPT_CUSTODY_INVALID")
            external.write_bytes(raw + b"altered")
            with self.assertRaises(live.MixedEvidenceError) as caught:
                load_mixevidence_evaluable_observations(output,
                    finalization_receipt=receipt, receipt_export=export)
            self.assertEqual(caught.exception.code, "MIXEVIDENCE_EXTERNAL_RECEIPT_CUSTODY_MISMATCH")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_offline_loader_rejects_test_authorization_flag_removed(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-test-auth-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            auth_path = output / "authorization-evidence.json"
            auth = json.loads(auth_path.read_text())
            auth.pop("test_only_trust")
            auth_path.write_text(json.dumps(auth, sort_keys=True), encoding="utf-8")
            receipt = self._refresh_test_receipt(receipt, output)
            self._assert_loader_code(output, receipt, "MIXEVIDENCE_ANALYSIS_OFFLINE_PROVENANCE_REQUIRED")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_operation_provenance_must_match_all_bound_execution_identity(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-operation-provenance-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            operation_path = output / "operations.jsonl"
            operation = json.loads(operation_path.read_text().splitlines()[0])
            operation["execution_provenance"]["scope_sha256"] = "f" * 64
            operation_path.write_text(json.dumps(operation, sort_keys=True) + "\n", encoding="utf-8")
            receipt = self._refresh_test_receipt(receipt, output)
            self._assert_loader_code(output, receipt, "MIXEVIDENCE_OPERATION_PROVENANCE_INVALID")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_modified_external_receipt_provenance_is_rejected(self):
        base = Path(tempfile.mkdtemp(prefix="mix-r3-receipt-modified-"))
        output = base / "run"
        try:
            receipt = self._make_reader_fixture(output, committed_count=1)
            receipt["execution_provenance"]["authorization_id"] = "altered"
            self._assert_loader_code(output, receipt, "MIXEVIDENCE_EXECUTION_PROVENANCE_MISMATCH")
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_manifest_scope_authorization_and_summary_provenance_are_cross_bound(self):
        mutations = ("scope", "authorization", "summary")
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                base = Path(tempfile.mkdtemp(prefix=f"mix-r3-prov-{mutation}-"))
                output = base / "run"
                try:
                    receipt = self._make_reader_fixture(output, committed_count=1)
                    if mutation == "scope":
                        path = output / "live-scope.json"
                        value = json.loads(path.read_text())
                        value["experiment_id"] = "different-experiment"
                        path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
                    elif mutation == "authorization":
                        path = output / "authorization-evidence.json"
                        value = json.loads(path.read_text())
                        value["authorization_id"] = "different-authorization"
                        path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
                    else:
                        path = output / "summary.json"
                        value = json.loads(path.read_text())
                        value["execution_provenance"]["scope_sha256"] = "f" * 64
                        path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
                    receipt = self._refresh_test_receipt(receipt, output)
                    self._assert_loader_code(output, receipt, "MIXEVIDENCE_EXECUTION_PROVENANCE_MISMATCH")
                finally:
                    shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
