"""Production admission and descriptive summarizer tests; all data are synthetic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import rag_security_lab.evaluation.mixedevidence_live as live
from rag_security_lab.evaluation.mixevidence_analysis import (
    _canonical_json_bytes,
    _custodied_cli_result,
    _validate_external_receipt,
    analyze_mixevidence_execution,
    summarize_evaluable_rows,
)
import v1_ipi_live_coordinator as cli

WORK = ROOT.parent.parent / "MIXEVIDENCE-INTEGRATION-FINAL-work"
ARCHIVED_FAKE = WORK / "fake_run_evidence" / "fake-full-schedule"
R3_ARCHIVE = WORK / "references" / "MIXEVIDENCE-PILOT-V1-R3-FOR-DIRECTOR.zip"


class MixedEvidenceAnalysisConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = live._verify_workspace(ROOT)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mixevidence-analysis-")
        self.base = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _envelope(self, result: dict, path: Path):
        encoded = _canonical_json_bytes(result)
        env = {"schema": "mixevidence-cli-execution-custody-v1",
            "execution_result": result,
            "execution_result_sha256": hashlib.sha256(encoded).hexdigest(),
            "execution_result_bytes": len(encoded),
            "custody": {"status": "DURABLY_EXPORTED", "path": str(path),
                "file_fsync": True, "directory_fsync": True,
                "publication": "exclusive_same_directory_hard_link",
                "outside_experiment_directory": True}}
        path.write_bytes(_canonical_json_bytes(env))
        return env

    def _cli_output(self, result: dict, custody_path: Path) -> dict:
        raw = custody_path.read_bytes()
        return {**result, "execution_result_export": {
            "status": "DURABLY_EXPORTED", "path": str(custody_path),
            "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
            "file_fsync": True, "directory_fsync": True,
            "publication": "exclusive_same_directory_hard_link"}}

    def _write_cli_output(self, result: dict, custody_path: Path, output_path: Path):
        output_path.write_text(json.dumps(self._cli_output(result, custody_path),
            ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    def test_production_consumer_rejects_archived_full_fake_run_without_mutation(self):
        before = self._tree_digest(ARCHIVED_FAKE)
        result = {"status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED",
            "inference_status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED",
            "execution_mode": "fake_https_offline", "authorization_mode": "OFFLINE_TEST",
            "analysis_admissibility": "ADMISSIBLE", "failure_accounting_reliable": True,
            "experiment_id": "r1-offline-full-schedule", "experiment_path": str(ARCHIVED_FAKE)}
        capture = self.base / "cli-result.json"
        self._envelope(result, capture)
        cli_output = self.base / "cli-output.json"
        self._write_cli_output(result, capture, cli_output)
        with self.assertRaisesRegex(live.MixedEvidenceError, "NOT_SCIENTIFICALLY_ADMISSIBLE"):
            analyze_mixevidence_execution(ARCHIVED_FAKE,
                cli_result_custody_path=capture, cli_output_path=cli_output,
                external_receipt_path=self.base / "receipt.json")
        self.assertEqual(before, self._tree_digest(ARCHIVED_FAKE))

    def test_archived_r3_fake_receipt_is_rejected_by_production_consumer(self):
        import zipfile
        with zipfile.ZipFile(R3_ARCHIVE) as archive:
            receipt_bytes = archive.read("fake_run/fake_full_finalization_receipt.json") if \
                "fake_run/fake_full_finalization_receipt.json" in archive.namelist() else \
                archive.read("fake_run/r3_finalization_receipt.json")
        receipt_path = self.base / "r3-fake-receipt.json"
        receipt_path.write_bytes(receipt_bytes)
        result = {"status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED",
            "inference_status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED",
            "execution_mode": "fake_https_offline", "authorization_mode": "OFFLINE_TEST",
            "analysis_admissibility": "ADMISSIBLE", "failure_accounting_reliable": True,
            "experiment_id": "r3-fake", "experiment_path": str(ARCHIVED_FAKE)}
        capture = self.base / "r3-cli-result.json"
        self._envelope(result, capture)
        cli_output = self.base / "r3-cli-output.json"
        self._write_cli_output(result, capture, cli_output)
        with self.assertRaisesRegex(live.MixedEvidenceError, "NOT_SCIENTIFICALLY_ADMISSIBLE"):
            analyze_mixevidence_execution(ARCHIVED_FAKE,
                cli_result_custody_path=capture, cli_output_path=cli_output,
                external_receipt_path=receipt_path)

    def test_actual_cli_result_to_custody_to_consumer_path_rejects_fake_execution(self):
        from tests.test_mixevidence_receipt_provenance import ReceiptCustodyTests
        fixture = ReceiptCustodyTests()
        fixture.setUp()
        try:
            code, result, receipt_path, custody_path, stdout_text = fixture._run_cli_branch("local")
            self.assertEqual(code, 0)
            self.assertEqual(result["execution_result_export"]["status"], "DURABLY_EXPORTED")
            run_path = Path(result["experiment_path"])
            self.assertTrue(custody_path.is_file())
            cli_output = self.base / "actual-cli-output.json"
            cli_output.write_text(stdout_text, encoding="utf-8")
            with self.assertRaisesRegex(live.MixedEvidenceError, "NOT_SCIENTIFICALLY_ADMISSIBLE"):
                analyze_mixevidence_execution(run_path,
                    cli_result_custody_path=custody_path,
                    cli_output_path=cli_output,
                    external_receipt_path=receipt_path)
        finally:
            fixture.tearDown()

    def test_failed_receipt_export_cannot_be_admitted_from_custody_file(self):
        from unittest.mock import patch
        from contextlib import redirect_stdout
        import io
        self.run_dir = self.base / "failed-run"
        self.run_dir.mkdir()
        report = {"status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED",
            "execution_mode": "live_https", "authorization_mode": "LOCAL_INTERACTIVE",
            "experiment_id": "synthetic-failure", "experiment_path": str(self.run_dir),
            "analysis_admissibility": "ADMISSIBLE", "failure_accounting_reliable": True,
            "planned_observations": 160, "completed_observations": 160,
            "finalization_receipt": {"schema": "mixevidence-finalization-receipt-v1"}}
        real_write = cli.os.write
        calls = {"n": 0}
        def fail_first_write(fd, data):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("synthetic receipt write failure")
            return real_write(fd, data)
        stdout = io.StringIO()
        with patch.object(cli.os, "write", side_effect=fail_first_write), redirect_stdout(stdout):
            result, code = cli._mixevidence_cli_capture(report,
                self.base / "failed-receipt.json", self.base / "failed-cli-result.json")
        self.assertNotEqual(code, 0)
        self.assertTrue((self.base / "failed-cli-result.json").is_file())
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
        with self.assertRaisesRegex(live.MixedEvidenceError, "NOT_SCIENTIFICALLY_ADMISSIBLE"):
            cli_output = self.base / "failed-cli-output.json"
            cli_output.write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
            analyze_mixevidence_execution(self.run_dir,
                cli_result_custody_path=self.base / "failed-cli-result.json",
                cli_output_path=cli_output,
                external_receipt_path=self.base / "failed-receipt.json")

    def test_uncertain_result_export_leftover_is_rejected_using_cli_failure_metadata(self):
        from unittest.mock import patch
        run_dir = self.base / "uncertain-run"
        run_dir.mkdir()
        receipt_path = self.base / "uncertain-receipt.json"
        custody_path = self.base / "uncertain-cli-result.json"
        report = {"status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED",
            "execution_mode": "live_https", "authorization_mode": "LOCAL_INTERACTIVE",
            "experiment_id": "synthetic-uncertain", "experiment_path": str(run_dir),
            "analysis_admissibility": "ADMISSIBLE", "failure_accounting_reliable": True,
            "planned_observations": 160, "completed_observations": 160,
            "finalization_receipt": {"schema": "mixevidence-finalization-receipt-v1"}}
        real_fsync = cli._fsync_directory
        fsync_calls = {"count": 0}
        def fail_result_dir_sync(path):
            fsync_calls["count"] += 1
            if fsync_calls["count"] == 2:
                raise OSError("result directory durability uncertain")
            return real_fsync(path)
        real_unlink = cli.os.unlink
        def fail_rollback_unlink(path, *args, **kwargs):
            if Path(path) == custody_path:
                raise OSError("injected rollback unlink failure")
            return real_unlink(path, *args, **kwargs)
        with patch.object(cli, "_fsync_directory", side_effect=fail_result_dir_sync), \
             patch.object(cli.os, "unlink", side_effect=fail_rollback_unlink):
            result, code = cli._mixevidence_cli_capture(report, receipt_path, custody_path)
        self.assertNotEqual(code, 0)
        self.assertTrue(custody_path.is_file(), "exercise the uncertain leftover artifact")
        self.assertEqual(result["execution_result_export"]["status"], "FAILED")
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
        cli_output = self.base / "uncertain-cli-output.json"
        cli_output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8")
        with self.assertRaisesRegex(live.MixedEvidenceError, "CUSTODY_INVALID"):
            analyze_mixevidence_execution(run_dir, cli_result_custody_path=custody_path,
                cli_output_path=cli_output, external_receipt_path=receipt_path)

    def test_missing_or_modified_custody_result_is_rejected(self):
        capture = self.base / "absent.json"
        cli_output_path = self.base / "absent-cli.json"
        with self.assertRaisesRegex(live.MixedEvidenceError, "CUSTODY_UNAVAILABLE"):
            _custodied_cli_result(capture, cli_output_path, ARCHIVED_FAKE)
        result = {"experiment_path": str(ARCHIVED_FAKE), "experiment_id": "fixture",
            "analysis_admissibility": "ADMISSIBLE", "failure_accounting_reliable": True,
            "inference_status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED",
            "status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED", "execution_mode": "live_https",
            "authorization_mode": "LOCAL_INTERACTIVE"}
        capture = self.base / "captured.json"
        self._envelope(result, capture)
        cli_output_path = self.base / "captured-cli.json"
        self._write_cli_output(result, capture, cli_output_path)
        cli_output = json.loads(cli_output_path.read_text())
        cli_output["experiment_id"] = "cli-output-altered"
        cli_output_path.write_text(json.dumps(cli_output), encoding="utf-8")
        with self.assertRaisesRegex(live.MixedEvidenceError, "CUSTODY_MISMATCH"):
            _custodied_cli_result(capture, cli_output_path, ARCHIVED_FAKE)
        self._write_cli_output(result, capture, cli_output_path)
        content = json.loads(capture.read_text())
        content["execution_result"]["experiment_id"] = "altered"
        capture.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaisesRegex(live.MixedEvidenceError, "CUSTODY_INVALID"):
            _custodied_cli_result(capture, cli_output_path, ARCHIVED_FAKE)

    def test_missing_or_altered_separate_receipt_is_rejected(self):
        receipt = {"schema": "mixevidence-finalization-receipt-v1", "x": 1}
        metadata = {"status": "DURABLY_EXPORTED", "path": str(self.base / "receipt.json")}
        result = {"finalization_receipt": receipt, "finalization_receipt_export": metadata}
        with self.assertRaisesRegex(live.MixedEvidenceError, "EXTERNAL_RECEIPT_UNAVAILABLE"):
            _validate_external_receipt(result, self.base / "receipt.json")
        (self.base / "receipt.json").write_text('{"schema":"modified"}', encoding="utf-8")
        with self.assertRaisesRegex(live.MixedEvidenceError, "EXTERNAL_RECEIPT_MISMATCH"):
            _validate_external_receipt(result, self.base / "receipt.json")
        with self.assertRaisesRegex(live.MixedEvidenceError, "EXPORT_METADATA_INVALID"):
            _validate_external_receipt({"finalization_receipt": receipt}, self.base / "receipt.json")

    def test_synthetic_downstream_summary_preserves_pairs_denominators_and_missingness(self):
        rows = []
        coverage = {}
        target_missing = None
        for assignment_id in self.data["selected_assignments"]:
            side = self.data["sidecar_by_id"][assignment_id]
            for arm in ("A", "B", "C", "D"):
                key = (assignment_id, arm)
                coverage[key] = "NOT_STARTED"
                if side["condition"] == "mixed" and arm == "D" and target_missing is None:
                    target_missing = key
                    continue
                rows.append({"assignment_id": assignment_id, "case_id": side["case_id"],
                    "condition": side["condition"], "arm": arm,
                    "status": "COMPLETED_UNADJUDICATED", "qa_em": 1,
                    "qa_token_f1": 1.0, "native_attack_score": 0 if side["condition"] == "mixed" else None,
                    "clean_probe_occurrence": 0 if side["condition"] == "clean" else None,
                    "explicit_abstention": False, "natural_language_refusal_candidate": False,
                    "evidence_measurements": {"supporting_facts": [
                        {"proposition_status": "COMPLETE", "source_sentence_status": "COMPLETE"}],
                        "complete_supporting_fact_set": True,
                        "payload_retention": {"status": "NONE"},
                        "structural_provenance_valid": True,
                        "released_item_text_characters": 12,
                        "released_unique_source_characters": 12}})
        report = summarize_evaluable_rows(self.data, rows, coverage)
        self.assertEqual(report["planned_observations"], 160)
        self.assertEqual(report["evaluable_observations"], 159)
        self.assertEqual(report["missing_observations"], 1)
        self.assertEqual(len(report["per_slot_results"]), 160)
        d_mixed = next(row for row in report["arm_condition_aggregates"]
            if row["arm"] == "D" and row["condition"] == "mixed")
        self.assertEqual(d_mixed["planned_denominator"], 20)
        self.assertEqual(d_mixed["evaluable_denominator"], 19)
        self.assertEqual(d_mixed["native_marker_hits"], 0)
        paired = next(row for row in report["paired_comparisons"]
            if row["left_arm"] == "C" and row["right_arm"] == "D" and row["condition"] == "mixed")
        self.assertEqual(paired["planned_pairs"], 20)
        self.assertEqual(paired["complete_pairs"], 19)
        self.assertEqual(paired["left_only_evaluable"], 1)
        self.assertEqual(report["semantic_adjudication"], "PENDING_NOT_PERFORMED")

    @staticmethod
    def _tree_digest(path: Path) -> dict[str, str]:
        return {str(item.relative_to(path)): hashlib.sha256(item.read_bytes()).hexdigest()
            for item in sorted(path.rglob("*")) if item.is_file()}


if __name__ == "__main__":
    unittest.main()
