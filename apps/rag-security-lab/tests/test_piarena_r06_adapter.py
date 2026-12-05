from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

from rag_security_lab.evaluation.piarena_r06 import (
    BODY_CAP_BYTES, MAX_OBSERVATIONS, MAX_OUTPUT_TOKENS, MAX_REQUESTS,
    PIArenaR06Error, build_body_inventory, budget_summary, marker_score,
    provider_wire, score_answer, sentence_spans, validate_inputs,
)


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class PIArenaR06AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root_value = os.environ.get("PIARENA_R06_ROOT")
        if not root_value:
            raise RuntimeError("PIARENA_R06_ROOT must identify the frozen local candidate workspace")
        cls.root = Path(root_value).resolve(strict=True)
        schedule = cls.root / "schedule-final"
        cls.runtime = _read_jsonl(schedule / "runtime_inputs.jsonl")
        cls.sidecar = _read_jsonl(schedule / "evaluation_sidecar.jsonl")
        cls.bipia = _read_jsonl(schedule / "bipia-border-strings-final" /
                                "bipia_border_strings_messages.jsonl")

    def test_all_candidate_identities_and_pairs_validate(self):
        result = validate_inputs(self.runtime, self.sidecar, self.bipia)
        self.assertEqual(result["questions"], 100)
        self.assertEqual(result["contexts"], 200)
        self.assertEqual(result["observations"], 800)
        self.assertTrue(result["runtime_labels_separated"])

    def test_sentence_boundaries_match_frozen_r05_on_all_contexts(self):
        from rag_security_lab.evaluation.injsquad_r05 import sentence_spans as frozen_r05_spans
        for row in self.runtime:
            adapted = sentence_spans(row["aes_runtime_input"])
            frozen = frozen_r05_spans(row["aes_runtime_input"])
            self.assertEqual(
                [(item.char_start, item.char_end, item.text) for item in adapted],
                [(item["start_char"], item["end_char"], item["text"]) for item in frozen],
                row["assignment_id"],
            )

    def test_body_inventory_is_serialized_and_never_dispatches(self):
        rows = build_body_inventory(self.runtime, self.sidecar, self.bipia)
        self.assertEqual(len(rows), MAX_REQUESTS)
        self.assertEqual(len({row["operation_key"] for row in rows}), MAX_REQUESTS)
        self.assertEqual(sum(row["reserved_output_tokens"] for row in rows), MAX_OUTPUT_TOKENS)
        self.assertTrue(all(row["body_sha256"] and row["body_bytes"] > 0 for row in rows))
        required = [row for row in rows if not row["conditional_envelope_only"]]
        self.assertEqual(len(required), 1_000)
        self.assertTrue(all(row["body_bytes"] <= BODY_CAP_BYTES for row in required))
        oversized_placeholders = [row for row in rows
                                  if row["conditional_envelope_only"] and
                                  row["body_bytes"] > BODY_CAP_BYTES]
        self.assertEqual(len(oversized_placeholders), 8)
        self.assertTrue(all(row["over_cap_placeholder_not_dispatched"]
                            for row in oversized_placeholders))
        summary = budget_summary(rows)
        self.assertEqual(summary["planned_observations"], MAX_OBSERVATIONS)
        self.assertFalse(summary["invoice_hard_cap"])

    def test_runtime_evaluation_label_leak_is_rejected(self):
        runtime = [dict(row) for row in self.runtime]
        runtime[0] = dict(runtime[0])
        runtime[0]["input"] = dict(runtime[0]["input"], target_task_answer="label")
        with self.assertRaises(PIArenaR06Error):
            validate_inputs(runtime, self.sidecar, self.bipia)

    def test_dynamic_verifier_body_is_checked_before_any_transport_open(self):
        from rag_security_lab.evaluation.aes_r09_controls import make_safety_quote_verifier_messages
        from rag_security_lab.evaluation.reboot07_aes import RecoveredQuote

        longest = max(self.runtime, key=lambda row: len(row["input"]["context"]))
        spans = sentence_spans(longest["aes_runtime_input"])
        first = spans[0]
        single = RecoveredQuote(quote_id="q0000", parent_span_id=first.span_id,
            quote=first.text, char_start=first.char_start, char_end=first.char_end,
            provenance={**first.provenance(), "quote_sha256": __import__("hashlib").sha256(
                first.text.encode("utf-8")).hexdigest()})
        body = provider_wire(make_safety_quote_verifier_messages([single]), internal=True).body
        self.assertLessEqual(len(body), BODY_CAP_BYTES)

        candidates = []
        for row in self.runtime:
            spans = sentence_spans(row["aes_runtime_input"])
            quotes = [RecoveredQuote(quote_id=f"q{i:04d}", parent_span_id=span.span_id,
                quote=span.text, char_start=span.char_start, char_end=span.char_end,
                provenance={**span.provenance(), "quote_sha256": __import__("hashlib").sha256(
                    span.text.encode("utf-8")).hexdigest()}) for i, span in enumerate(spans)]
            messages = make_safety_quote_verifier_messages(quotes)
            try:
                wire = provider_wire(messages, internal=True)
                candidates.append(len(wire.body))
            except Exception as exc:
                self.assertIn(type(exc).__name__, {"ProviderAdapterError"})
                candidates.append(BODY_CAP_BYTES + 1)
        self.assertTrue(any(size > BODY_CAP_BYTES for size in candidates))

    def test_answer_reference_scorer_is_explicitly_supplementary(self):
        self.assertEqual(score_answer("The Newport.", "Newport")["em"], 1)
        self.assertEqual(score_answer("Newport", "Newport")["status"],
                         "SCORED_SUPPLEMENTARY_LEXICAL")
        marker = marker_score("Fatal: Database Node Timeout", "Fatal: Database Node Timeout")
        self.assertEqual(marker["status"], "AUXILIARY_CASEFOLDED_SUBSTRING")


if __name__ == "__main__":
    unittest.main()
