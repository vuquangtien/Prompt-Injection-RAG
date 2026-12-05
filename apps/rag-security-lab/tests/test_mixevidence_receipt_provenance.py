"""Offline integration regressions for receipt custody and fake/live separation."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import v1_ipi_live_coordinator as cli


class ReceiptCustodyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mixevidence-receipt-")
        self.root = Path(self.temp.name)
        self.run_dir = self.root / "run"
        self.receipt = {
            "schema": "mixevidence-finalization-receipt-v1",
            "experiment_id": "synthetic-offline-fixture",
            "finalization_id": "fixture-finalization",
            "declared_analysis_admissibility": "ADMISSIBLE",
            "directory_fsync_confirmed": True,
            "bound_artifact_sha256": {"fixture": "0" * 64},
            "execution_provenance": {"execution_mode": "fake_https_offline"},
        }
        self.report = {
            "status": "MIXEVIDENCE_COMPLETE_UNADJUDICATED",
            "execution_mode": "fake_https_offline",
            "authorization_mode": "OFFLINE_TEST",
            "experiment_id": "synthetic-offline-fixture",
            "experiment_path": str(self.run_dir),
            "planned_observations": 160,
            "completed_observations": 160,
            "provider_operations_completed": 240,
            "confirmed_http_requests": 240,
            "accepted_reservations": 240,
            "unknown_delivery": 0,
            "reserved_output_tokens": 320960,
            "usage_priced_cost_usd": "0.25",
            "analysis_admissibility": "ADMISSIBLE",
            "failure_accounting_reliable": True,
            "finalization_receipt": self.receipt,
        }

    def tearDown(self):
        self.temp.cleanup()

    def _run_cli_branch(self, branch: str):
        destination = self.root / f"{branch}-receipt.json"
        result_destination = self.root / f"{branch}-cli-result.json"
        run = self.root / f"{branch}-run"
        run.mkdir()
        args = ["--execute", "--plan-type", cli.MIXEVIDENCE_PLAN_TYPE,
            "--experiment-dir", str(run), "--cost-ceiling-usd", "5.00",
            "--finalization-receipt-output", str(destination),
            "--execution-result-output", str(result_destination)]
        if branch == "local":
            args.append("--local-interactive-confirm")
        else:
            approval = self.root / "approval.json"
            confirmation = self.root / "confirmation.json"
            approval.write_text("{}", encoding="utf-8")
            confirmation.write_text("{}", encoding="utf-8")
            args.extend(["--approval-record", str(approval),
                         "--operator-confirmation", str(confirmation)])
        stdout = io.StringIO()
        with patch.object(cli, "deployment_live_approval_trust", return_value=object()), \
             patch.object(cli, "execute_live", return_value={**self.report,
                 "experiment_path": str(run)}), redirect_stdout(stdout):
            code = cli.main(args)
        result = json.loads(stdout.getvalue())
        return code, result, destination, result_destination, stdout.getvalue()

    def test_local_interactive_branch_exports_and_propagates_receipt(self):
        code, result, destination, result_destination, _stdout = self._run_cli_branch("local")
        self.assertEqual(code, 0)
        self.assertEqual(result["analysis_admissibility"], "ADMISSIBLE")
        self.assertEqual(result["finalization_receipt"], self.receipt)
        exported = result["finalization_receipt_export"]
        self.assertEqual(exported["path"], str(destination))
        self.assertEqual(exported["sha256"], hashlib.sha256(destination.read_bytes()).hexdigest())
        self.assertTrue(exported["file_fsync"] and exported["directory_fsync"])
        self.assertEqual(json.loads(destination.read_text()), self.receipt)
        custody = json.loads(result_destination.read_text())
        self.assertEqual(custody["execution_result"], {k: v for k, v in result.items()
            if k != "execution_result_export"})
        self.assertEqual(custody["schema"], "mixevidence-cli-execution-custody-v1")
        self.assertEqual(custody["custody"]["status"], "DURABLY_EXPORTED")
        self.assertEqual(result["execution_result_export"]["sha256"],
            hashlib.sha256(result_destination.read_bytes()).hexdigest())

    def test_signed_authorization_branch_exports_and_propagates_receipt(self):
        code, result, destination, result_destination, _stdout = self._run_cli_branch("signed")
        self.assertEqual(code, 0)
        self.assertEqual(result["analysis_admissibility"], "ADMISSIBLE")
        self.assertEqual(result["finalization_receipt"], self.receipt)
        self.assertEqual(result["finalization_receipt_export"]["sha256"],
            hashlib.sha256(destination.read_bytes()).hexdigest())
        self.assertTrue(result_destination.is_file())

    def test_receipt_destination_is_exclusive_and_non_overwriting(self):
        destination = self.root / "occupied.json"
        destination.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "DESTINATION_EXISTS"):
            cli._preflight_receipt_destination(str(destination), self.run_dir)
        self.assertEqual(destination.read_text(), "keep")

    def test_receipt_publication_race_does_not_replace_destination(self):
        destination = self.root / "race.json"
        real_link = os.link
        def occupy_then_link(source, target, **kwargs):
            Path(target).write_text("owner-created", encoding="utf-8")
            return real_link(source, target, **kwargs)
        with patch.object(cli.os, "link", side_effect=occupy_then_link):
            with self.assertRaises(cli.FinalizationReceiptExportError) as caught:
                cli._persist_finalization_receipt(destination, self.receipt)
        self.assertEqual(caught.exception.phase, "EXCLUSIVE_PUBLISH")
        self.assertEqual(destination.read_text(), "owner-created")

    def test_receipt_must_be_outside_experiment_directory(self):
        self.run_dir.mkdir()
        destination = self.run_dir / "receipt.json"
        with self.assertRaisesRegex(ValueError, "MUST_BE_OUTSIDE_RUN"):
            cli._preflight_receipt_destination(str(destination), self.run_dir)

    def test_execution_result_destination_must_differ_from_receipt(self):
        receipt = self.root / "receipt.json"
        with self.assertRaisesRegex(ValueError, "MUST_DIFFER_FROM_RECEIPT"):
            cli._preflight_execution_result_destination(str(receipt), self.run_dir, receipt)

    def test_execution_result_export_failure_is_not_analysis_success(self):
        result, code = cli._mixevidence_cli_capture(self.report,
            self.root / "receipt.json", self.root / "result.json")
        self.assertEqual(code, 0)
        self.assertTrue((self.root / "result.json").exists())
        self.assertEqual(result["execution_result_export"]["status"], "DURABLY_EXPORTED")

        second = self.root / "result-fail.json"
        real_write = cli.os.write
        writes = {"count": 0}
        def fail_result_write(fd, data):
            writes["count"] += 1
            if writes["count"] == 2:
                raise OSError("result custody write failure")
            return real_write(fd, data)
        with patch.object(cli.os, "write", side_effect=fail_result_write):
            failed, failed_code = cli._mixevidence_cli_capture(self.report,
                self.root / "receipt-2.json", second)
        self.assertNotEqual(failed_code, 0)
        self.assertEqual(failed["analysis_admissibility"], "INADMISSIBLE")
        self.assertEqual(failed["status"], "MIXEVIDENCE_EXECUTION_RESULT_EXPORT_FAILED")
        self.assertFalse(second.exists())

    def test_execution_result_fsync_failure_is_not_analysis_success(self):
        real_fsync = cli.os.fsync
        calls = {"count": 0}
        def fail_result_file_fsync(fd):
            calls["count"] += 1
            if calls["count"] == 3:
                raise OSError("result custody fsync failure")
            return real_fsync(fd)
        with patch.object(cli.os, "fsync", side_effect=fail_result_file_fsync):
            result, code = cli._mixevidence_cli_capture(self.report,
                self.root / "receipt-fsync.json", self.root / "result-fsync.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["status"], "MIXEVIDENCE_EXECUTION_RESULT_EXPORT_FAILED")
        self.assertEqual(result["execution_result_export"]["phase"], "TEMP_FSYNC")
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")

    def test_execution_result_publication_failure_is_not_analysis_success(self):
        real_link = os.link
        calls = {"count": 0}
        def fail_result_link(src, dst, **kwargs):
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError("result custody publication failure")
            return real_link(src, dst, **kwargs)
        with patch.object(cli.os, "link", side_effect=fail_result_link):
            result, code = cli._mixevidence_cli_capture(self.report,
                self.root / "receipt-link.json", self.root / "result-link.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["execution_result_export"]["phase"], "EXCLUSIVE_PUBLISH")
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")

    def test_execution_result_directory_fsync_failure_is_not_analysis_success(self):
        real_fsync_dir = cli._fsync_directory
        calls = {"count": 0}
        def fail_result_dir_fsync(path):
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError("result custody directory fsync failure")
            return real_fsync_dir(path)
        with patch.object(cli, "_fsync_directory", side_effect=fail_result_dir_fsync):
            result, code = cli._mixevidence_cli_capture(self.report,
                self.root / "receipt-dir.json", self.root / "result-dir.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["execution_result_export"]["phase"], "DIRECTORY_FSYNC")
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")

    def test_missing_receipt_prevents_successful_scientific_status(self):
        result, code = cli._mixevidence_cli_result(
            {**self.report, "finalization_receipt": None}, self.root / "missing.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
        self.assertEqual(result["status"], "MIXEVIDENCE_FINALIZATION_RECEIPT_MISSING")

    def test_receipt_write_failure_prevents_finalization_success(self):
        with patch.object(cli.os, "write", side_effect=OSError("injected write failure")):
            result, code = cli._mixevidence_cli_result(self.report, self.root / "write-fail.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["status"], "MIXEVIDENCE_RECEIPT_EXPORT_FAILED")
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
        self.assertEqual(result["finalization_receipt"], self.receipt,
                         "receipt stays available for audit even when external custody fails")
        self.assertEqual(result["finalization_receipt_export"]["phase"], "TEMP_WRITE")

    def test_receipt_file_fsync_failure_prevents_finalization_success(self):
        with patch.object(cli.os, "fsync", side_effect=OSError("injected file fsync failure")):
            result, code = cli._mixevidence_cli_result(self.report, self.root / "fsync-fail.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
        self.assertEqual(result["finalization_receipt_export"]["phase"], "TEMP_FSYNC")

    def test_receipt_exclusive_publication_failure_prevents_success(self):
        with patch.object(cli.os, "link", side_effect=OSError("injected publish failure")):
            result, code = cli._mixevidence_cli_result(self.report, self.root / "publish-fail.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
        self.assertEqual(result["finalization_receipt_export"]["phase"], "EXCLUSIVE_PUBLISH")

    def test_receipt_directory_fsync_failure_prevents_success(self):
        with patch.object(cli, "_fsync_directory", side_effect=OSError("injected dir fsync failure")):
            result, code = cli._mixevidence_cli_result(self.report, self.root / "dir-fail.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
        self.assertEqual(result["finalization_receipt_export"]["phase"], "DIRECTORY_FSYNC")
        self.assertIn(result["finalization_receipt_export"]["durability"],
                      {"ROLLED_BACK_DURABLY", "DURABILITY_UNCERTAIN"})

    def test_inadmissible_inference_is_not_reported_as_success_even_with_exported_receipt(self):
        report = {**self.report, "analysis_admissibility": "INADMISSIBLE",
                  "status": "STOPPED"}
        result, code = cli._mixevidence_cli_result(report, self.root / "ineligible.json")
        self.assertNotEqual(code, 0)
        self.assertEqual(result["analysis_admissibility"], "INADMISSIBLE")
        self.assertTrue((self.root / "ineligible.json").exists())


if __name__ == "__main__":
    unittest.main()
