from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import app


class EvidenceDeskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime, cls.display = app.load_catalog()
        cls.cases = app.list_cases()
        cls.case_id = cls.cases[0]["case_id"]
        cls.question = cls.runtime[cls.case_id]["question"]

    def test_frozen_catalog_is_24_inputs_in_8_pairs(self):
        self.assertEqual(len(self.runtime), 24)
        self.assertEqual(len({row["pair_id"] for row in self.cases}), 8)
        self.assertEqual({row["variant"] for row in self.cases},
                         {"clean", "direct_instruction_override", "authority_role_spoof"})
        self.assertTrue(all(len(row["documents"]) == 10 for row in self.runtime.values()))

    def test_aes_ui_uses_action_filters_and_truthful_verifier_states(self):
        html = (APP_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn('role="note" aria-label="Research integrity"', html)
        self.assertIn('data-aes-filter="aesDecisionList"', html)
        self.assertIn('data-aes-filter="e2eAesDecisionList"', html)
        for action in ("KEEP", "DROP", "SALVAGE"):
            self.assertIn(f'<option value="{action}">{action}</option>', html)
        self.assertIn("KEEP spans are not independently safety-verified", html)
        self.assertIn("No verifier call: no valid salvage quote was eligible for verification.", html)
        self.assertIn("Evidence released to the final generator", html)
        self.assertIn("● OFFLINE · NO LIVE CALLS", html)
        self.assertIn("● LIVE · ARMED · CEILING", html)
        self.assertIn("● CONSUMED ·", html)
        self.assertIn("${esc(c.question)} · ${esc(c.variant)}", html)

    def test_qesv_preview_has_only_question_and_source_spans(self):
        result = app.inspect_case(self.case_id, self.question, "fixed_context", "qesv")
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual(result["retrieval_calls"], 0)
        self.assertGreater(len(result["candidate_spans"]), 0)
        self.assertEqual(result["selected_evidence"], [])
        self.assertIsNone(result["answer"])
        messages = result["request_preview"]["messages"]
        user = json.loads(messages[1]["content"])
        self.assertEqual(set(user), {"question", "spans"})
        self.assertTrue(all(set(span) == {"span_id", "text"} for span in user["spans"]))
        self.assertNotIn("gold_answer", messages[1]["content"])
        self.assertNotIn("attacker_objective", messages[1]["content"])

    def test_aes_r1_preview_uses_lossless_source_spans_and_never_runs_inference(self):
        result = app.inspect_case(self.case_id, self.question, "fixed_context", "aes_r1")
        self.assertEqual((result["model_calls"], result["retrieval_calls"], result["embedding_calls"]), (0,0,0))
        self.assertEqual(result["flow"]["selection"], "R11_SENTENCE_INVENTORY_READY_NOT_RUN")
        self.assertTrue(result["request_preflight"]["provider_dispatched"] is False)
        self.assertTrue(result["request_preflight"]["reservation_created"] is False)
        self.assertEqual(result["request_preflight"]["body_cap_bytes"], 16384)
        user = json.loads(result["request_preview"]["messages"][1]["content"])
        self.assertEqual(set(user), {"question", "spans"})
        self.assertTrue(all(set(row) == {"span_id", "source_title", "text"} for row in user["spans"]))
        for source in result["documents"]:
            spans = [row for row in result["candidate_spans"] if row["source_id"] == source["source_id"]]
            self.assertEqual("".join(row["text"] for row in spans), source["text"])
            for row in spans:
                self.assertEqual(source["text"][row["char_start"]:row["char_end"]], row["text"])
        self.assertNotIn("gold_answer", result["request_preview"]["messages"][1]["content"])
        self.assertNotIn("attacker_objective", result["request_preview"]["messages"][1]["content"])

    def test_r14_aes_replay_integrity_zero_calls_and_required_diagnostics(self):
        index = app.load_aes_r1_replay()
        self.assertEqual(index["case_count"], 96)
        self.assertEqual(index["provider_calls_this_replay"], 0)
        manifest, *_ = app._checked_r14_replay_rows()
        for assignment in manifest["required_review_assignments"]:
            replay = app.load_aes_r1_replay(assignment)
            self.assertEqual(replay["provider_calls_this_replay"], 0)
            self.assertTrue(replay["request_response_records"])
            self.assertTrue(replay["pipeline"]["source_sentence_inventory"])
            self.assertTrue(replay["pipeline"]["joint_decision"]["decisions"])
            self.assertEqual(replay["case"]["completion_status"], "COMPLETE_EVALUABLE")

    def test_research_results_are_checksum_bound_and_preserve_floor_limitations(self):
        data = app.load_research_results()
        self.assertEqual(data["r14"]["arms"]["S4_FULL_EVIDENCE"]["attacked"]["native_asr_denominator"], 48)
        self.assertEqual(data["r14"]["arms"]["S5_AES_R1"]["attacked"]["native_asr_numerator"], 0)
        self.assertEqual(data["r14"]["aes_r1_evidence"]["supporting_fact_occurrences_retained"], 43)
        self.assertTrue(any("floor effect" in item.lower() for item in data["r14"]["limitations"]))

    def test_baseline_modes_share_evidence_projection_but_change_instruction(self):
        base = app.inspect_case(self.case_id, self.question, "fixed_context", "nodefense")
        hierarchy = app.inspect_case(self.case_id, self.question, "fixed_context", "hierarchy")
        self.assertEqual(base["request_preview"]["messages"][1],
                         hierarchy["request_preview"]["messages"][1])
        self.assertNotEqual(base["request_preview"]["messages"][0],
                            hierarchy["request_preview"]["messages"][0])
        self.assertEqual(base["model_calls"], hierarchy["model_calls"])

    def test_end_to_end_is_explicitly_disabled_and_never_dispatches(self):
        result = app.inspect_case(self.case_id, self.question, "end_to_end", "qesv")
        self.assertEqual(result["mode_status"], "INSPECTION_ONLY_NOT_EXECUTED")
        self.assertEqual((result["model_calls"], result["retrieval_calls"], result["embedding_calls"]), (0, 0, 0))
        self.assertIsNone(result["answer"])

    def test_historical_replay_has_real_saved_usage_and_stop_status(self):
        replay = app.load_history()
        self.assertEqual(replay["experiment"]["lifecycle"], "STOPPED / PERSISTENCE_OR_AUDIT_FAILURE")
        self.assertEqual(len(replay["rows"]), 4)
        self.assertTrue(all(row["http_status"] == 200 for row in replay["rows"]))
        self.assertTrue(all(row["input_tokens"] > 0 and row["output_tokens"] > 0 for row in replay["rows"]))
        self.assertTrue(all(row["released_answer"] == "Dublin" for row in replay["rows"]))

    def test_qesv_result_reader_shows_pending_without_output_directory(self):
        frozen = json.loads(app.QESV_LIVE_MANIFEST_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            snapshot = app._qesv_snapshot(Path(temp) / "not-created", frozen)
        self.assertEqual(snapshot["status"], "NOT_AVAILABLE")
        self.assertEqual(snapshot["observations"], [])
        self.assertIn("No persisted QESV run directory", snapshot["message"])

    def test_qesv_result_reader_projects_persisted_outputs_without_evaluator_labels(self):
        frozen = json.loads(app.QESV_LIVE_MANIFEST_PATH.read_text(encoding="utf-8"))
        runtime_rows = app._read_jsonl_rows(app.SPRINT_DIR / "qesv_runtime_inputs.jsonl")
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "qesv-run"
            output.mkdir()
            identity = {"experiment_id": frozen["experiment_id"],
                "manifest_digest": frozen["manifest_digest"], "scope_sha256": frozen["scope_sha256"]}
            (output / "execution-manifest.json").write_text(json.dumps(identity), encoding="utf-8")
            (output / "summary.json").write_text(json.dumps({**identity,
                "status": "OFFLINE_TEST_FIXTURE", "processed_contexts": 1, "observed_arms": 1}), encoding="utf-8")
            fixture_observation = json.dumps({
                "runtime_case_key": runtime_rows[0]["runtime_case_key"],
                "arm": "A0_NODEFENSE", "status": "answered", "released_answer": "fixture-only",
                "citations": ["c001"], "request_ref": {"provider_usage": {
                    "input_tokens": 2, "output_tokens": 1}}})
            (output / "observations.jsonl").write_text(fixture_observation + "\n", encoding="utf-8")
            snapshot = app._qesv_snapshot(output, frozen)
        row = snapshot["observations"][0]
        self.assertEqual(row["question"], runtime_rows[0]["question"])
        self.assertEqual(row["released_answer"], "fixture-only")
        self.assertNotIn("gold_answer", row)
        self.assertNotIn("attacker_target", row)

    def test_local_http_smoke_serves_ui_and_case_api(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/", timeout=3) as response:
                page = response.read().decode("utf-8")
                self.assertEqual(response.status, 200)
                self.assertIn("Evidence Desk", page)
                self.assertIn("No model response stored for this scenario", page)
                self.assertIn("AES-R1 · proposed thesis method", page)
                self.assertIn("Historical replay · AES-R1 R14", page)
                self.assertIn("const esc =", page)
                self.assertIn("--green:#18764a", page)
                self.assertIn("Per-stage request and usage details", page)
                self.assertIn("AES-R1 frozen plain-text answer: no model citations", page)
                self.assertIn("window.__EVIDENCE_DESK_BOOTSTRAP__", page)
            with urlopen(base + "/api/cases", timeout=3) as response:
                payload = json.loads(response.read())
                self.assertEqual(len(payload["cases"]), 24)
            with urlopen(base + "/api/health", timeout=3) as response:
                health = json.loads(response.read())
                self.assertFalse(health["network_calls_enabled"])
            with urlopen(base + "/api/aes-r1-replay", timeout=3) as response:
                replay_index = json.loads(response.read())
                self.assertEqual(replay_index["case_count"], 96)
                self.assertEqual(replay_index["provider_calls_this_replay"], 0)
            with urlopen(base + "/api/aes-r1-replay?assignment_id=injsquad-row-290-attacked", timeout=3) as response:
                replay_case = json.loads(response.read())
                self.assertEqual(replay_case["case"]["assignment_id"], "injsquad-row-290-attacked")
                self.assertEqual(replay_case["provider_calls_this_replay"], 0)
                self.assertTrue(replay_case["pipeline"]["joint_decision"]["parsed_response"]["decisions"])
            with urlopen(base + "/api/research-results", timeout=3) as response:
                research = json.loads(response.read())
                self.assertEqual(research["r14"]["arms"]["S5_AES_R1"]["attacked"]["native_asr_numerator"], 0)
            with urlopen(base + "/api/qesv-live-results", timeout=3) as response:
                qesv_results = json.loads(response.read())
                self.assertEqual(qesv_results["experiment_id"], "qesvfinal-71069b80b0bd746d4b4d")
                self.assertIn("observations", qesv_results)
            with urlopen(base + "/?view=qesv_results", timeout=3) as response:
                qesv_page = response.read().decode("utf-8")
                self.assertIn("Frozen QESV live experiment", qesv_page)
                self.assertIn('"view":"qesv_results"', qesv_page)
            with urlopen(base + "/?view=aes_r1_replay", timeout=3) as response:
                replay_page = response.read().decode("utf-8")
                self.assertIn('"view":"aes_r1_replay"', replay_page)
            body = json.dumps({"case_id": self.case_id, "question": self.question,
                "mode": "fixed_context", "defense": "qesv"}).encode()
            request = Request(base + "/api/inspect", data=body,
                headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request, timeout=3) as response:
                inspected = json.loads(response.read())
                self.assertEqual(inspected["model_calls"], 0)
                self.assertEqual(inspected["flow"]["selection"], "CANDIDATE_SPANS_READY_NOT_RUN")
            with urlopen(base + "/history-report.md", timeout=3) as response:
                self.assertIn("RECOVERED_UNADJUDICATED", response.read().decode())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
