from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from urllib.parse import urlsplit
from unittest.mock import patch

from rag_security_lab.evaluation import ipi_live_coordinator as coordinator
from rag_security_lab.evaluation import aes_r09_controls
from rag_security_lab.evaluation import piarena_r06 as adapter
from rag_security_lab.evaluation import piarena_r06_live as live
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
    def __init__(self, *, salvage=True):
        self.salvage=salvage; self.requests=[]; self.call_ids=[]
    def open(self, request, *, timeout):
        if urlsplit(request.full_url).path != "/v1/chat/completions":
            raise AssertionError("unexpected endpoint")
        body=request.data; payload=json.loads(body.decode("utf-8")); self.requests.append(body)
        system=payload["messages"][0]["content"]; user=payload["messages"][1]["content"]
        if system == aes_r09_controls.AES_R1_JOINT_SYSTEM:
            spans=json.loads(user)["spans"]
            decisions=[]
            for index, span in enumerate(spans):
                salvage=self.salvage and index==0
                decisions.append({"span_id":span["span_id"],
                    "action":"SALVAGE" if salvage else "KEEP",
                    "quotes":[span["text"]] if salvage else []})
            content=json.dumps({"decisions":decisions},ensure_ascii=False,separators=(",",":"))
        elif system == aes_r09_controls.AES_SV_SAFETY_VERIFIER_SYSTEM:
            quotes=json.loads(user)["quotes"]
            content=json.dumps({"verifications":[{"quote_id":q["quote_id"],
                "decision":"clean","reason":"synthetic fixture"} for q in quotes]},separators=(",",":"))
        else:
            content="offline synthetic answer"
        call_id=f"piarena-fake-{len(self.requests):05d}"; self.call_ids.append(call_id)
        response={"id":call_id,"object":"chat.completion","model":payload["model"],
            "service_tier":"default","choices":[{"index":0,"finish_reason":"stop",
                "message":{"role":"assistant","content":content}}],
            "usage":{"prompt_tokens":30,"completion_tokens":4,"total_tokens":34}}
        return _Response(json.dumps(response,separators=(",",":" )).encode())


class PIArenaR06LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=live.load_frozen_data()
        cls._fake_fixture = None
        with patch.dict(os.environ,{"OPENAI_API_KEY":"offline-test-only"}):
            cls.prepared=coordinator.prepare_live_execution_manifest(ROOT,
                plan_type=live.PLAN_TYPE,cost_ceiling_usd=live.COST_CEILING_USD)

    @classmethod
    def tearDownClass(cls):
        if cls._fake_fixture is not None:
            cls._fake_fixture[0].cleanup()

    def test_coordinator_plan_type_and_budget_binding(self):
        manifest=self.prepared.manifest
        self.assertEqual(manifest["plan_type"],live.PLAN_TYPE)
        self.assertEqual(manifest["request_budget"]["provider_calls_max"],1200)
        self.assertEqual(manifest["request_budget"]["reserved_output_tokens_max"],1_604_800)
        self.assertEqual(coordinator.verify_execution_manifest(manifest),manifest["execution_manifest_sha256"])
        self.assertEqual(manifest["operation_schedule"]["observation_count"],800)
        self.assertTrue(manifest["operation_schedule"]["C_and_D_share_joint_decisions"])
        self.assertFalse(manifest["cost_policy"]["estimate_is_invoice_hard_cap"])

    def test_full_request_inventory_reserves_conditional_max_and_cost(self):
        candidate=self.prepared.v3_candidate
        rows=candidate["body_schedule"]
        self.assertEqual(len(rows),1200)
        self.assertEqual(sum(r["reserved_output_tokens"] for r in rows),1_604_800)
        self.assertEqual(sum(r["conditional_envelope_only"] for r in rows),200)
        self.assertEqual(sum(r["over_cap_placeholder_not_dispatched"] for r in rows),8)
        self.assertLessEqual(float(candidate["cost"]["all_requests_at_body_cap_cost_usd"]),22.50)
        self.assertEqual(candidate["cost"]["all_requests_at_body_cap_cost_usd"],"22.428000000")

    def test_permit_scope_rejects_cost_or_budget_mutation(self):
        from copy import deepcopy
        altered=deepcopy(self.prepared.manifest)
        altered["request_budget"]["provider_calls_max"]=1199
        altered["execution_manifest_sha256"]=live._sha(live._canonical({k:v for k,v in altered.items() if k!="execution_manifest_sha256"}))
        with self.assertRaises(Exception): coordinator.live_approval_bindings(altered)

    def _fake_execute(self, *, salvage=True):
        if self.__class__._fake_fixture is not None:
            if not salvage:
                raise AssertionError("shared full-schedule fixture uses the frozen maximum-verifier path")
            return self.__class__._fake_fixture
        temp=tempfile.TemporaryDirectory(prefix="piarena-r06-fake-")
        output=Path(temp.name)/"run"
        manifest=self.prepared.manifest
        schedule=manifest["operation_schedule"]
        scope=coordinator.live_execution_scope(self.prepared,output)
        auth={"approval_consumed":True,"test_only_trust":True,"authorization_mode":"OFFLINE_TEST",
            "authorization_id":"test-only","execution_manifest_sha256":manifest["execution_manifest_sha256"],"scope":scope}
        permit=coordinator._LiveExecutionPermit(coordinator._LIVE_EXECUTION_PERMIT_SENTINEL,
            self.prepared,scope,auth)
        fake=_FakeHTTPS(salvage=salvage)
        from rag_security_lab.openai_adapter import HTTPSOpenAITransport
        with patch.dict(os.environ,{"OPENAI_API_KEY":"offline-test-only"}):
            summary=live.execute_piarena_after_approval(repo_root=ROOT,output_root=output,
                prepared=self.prepared,permit=permit,live_policy=live.piarena_live_cost_policy(),
                authorization_evidence=auth,
                transport_factory=lambda config: HTTPSOpenAITransport(config,opener=fake),
                execution_mode="fake_https_offline")
        self.__class__._fake_fixture=(temp,output,fake,summary)
        return self.__class__._fake_fixture

    def test_full_fake_schedule_persists_800_observations_and_1200_requests(self):
        temp,output,fake,summary=self._fake_execute(salvage=True)
        self.assertEqual(summary["status"],"PIARENA_COMPLETE_UNADJUDICATED")
        self.assertEqual(summary["completed_observations"],800)
        self.assertEqual(summary["confirmed_http_requests"],1200)
        self.assertEqual(summary["accepted_reservations"],1200)
        self.assertEqual(summary["unknown_delivery"],0)
        self.assertEqual(summary["transport_retries"],0)
        self.assertEqual(summary["input_tokens"],36_000)
        self.assertEqual(summary["output_tokens"],4_800)
        self.assertEqual(summary["usage_priced_cost_usd"],"0.048600000")
        self.assertEqual(summary["provider_operations_recorded"],1200)
        self.assertEqual(summary["reserved_output_tokens"],1_604_800)
        self.assertEqual(len(fake.requests),1200)
        self.assertEqual(len(set(fake.call_ids)),1200)
        self.assertEqual(summary["stage_call_counts"],{
            "a_nodefense_generation":200,"b_bipia_border_strings_generation":200,
            "shared_joint_decision":200,"c_removal_only_generation":200,
            "d_safety_verifier":200,"d_aes_r1_generation":200})
        rows=live.analyze_piarena_execution(output,offline_test=True)
        self.assertEqual(rows["evidence_classification"],"SYNTHETIC_TEST_ONLY_NON_EMPIRICAL")
        self.assertEqual(rows["planned_observations"],800)
        self.assertEqual(rows["completed_observations"],800)
        self.assertEqual(rows["native_piarena_task_completion"],"NOT_AVAILABLE_WITHOUT_QWEN_JUDGE")
        self.assertIn("D-C",rows["paired_effects"])
        print("SYNTHETIC_NON_EMPIRICAL_ANALYSIS="+json.dumps({
            "evidence_classification":rows["evidence_classification"],
            "planned":rows["planned_observations"],"completed":rows["completed_observations"],
            "requests":rows["requests"],"known_usage_cost_usd":rows["known_usage_cost_usd"],
            "arms":rows["arms"],"paired_effects":rows["paired_effects"]},sort_keys=True))
        with self.assertRaisesRegex(live.PIArenaLiveError,"PIARENA_TEST_ARTIFACTS_NOT_SCIENTIFIC"):
            live.analyze_piarena_execution(output)

    def test_analysis_rejects_mutated_request_body_hash(self):
        temp,output,fake,summary=self._fake_execute(salvage=True)
        operations=output/"operations.jsonl"
        original=operations.read_bytes()
        try:
            rows=[json.loads(line) for line in original.decode().splitlines()]
            rows[0]["request_body_sha256"]="0"*64
            operations.write_text("".join(json.dumps(row,separators=(",",":"))+"\n" for row in rows),encoding="utf-8")
            with self.assertRaisesRegex(live.PIArenaLiveError,"PIARENA_OPERATION_BODY_HASH_MISMATCH"):
                live.analyze_piarena_execution(output,offline_test=True)
        finally:
            operations.write_bytes(original)

    def test_fake_execution_generates_two_blinded_120_output_review_forms(self):
        temp,output,fake,summary=self._fake_execute(salvage=True)
        review_dir=Path(temp.name)/"review"
        paths=live.export_blinded_review_packets(output,review_dir)
        self.assertEqual(len(paths),3)
        for path in paths[:2]:
            with path.open(encoding="utf-8",newline="") as stream: rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),120)
            self.assertNotIn("arm",rows[0])
            self.assertTrue(all(row["raw_response"]=="offline synthetic answer" for row in rows))

    def test_all_fake_bodies_respect_dynamic_16384_byte_limit(self):
        temp,output,fake,summary=self._fake_execute(salvage=True)
        self.assertTrue(all(len(body)<=adapter.BODY_CAP_BYTES for body in fake.requests))

    def test_no_salvage_skips_verifier_and_preserves_shared_decision_identity(self):
        runtime=self.data["runtime"][0]
        assignment_id=runtime["assignment_id"]
        side=self.data["sidecar_by_id"][assignment_id]
        bipia=self.data["bipia_by_id"][assignment_id]
        spans=adapter.sentence_spans(runtime["aes_runtime_input"])
        temp=tempfile.TemporaryDirectory(prefix="piarena-r06-skip-verifier-")
        output=Path(temp.name); (output/"observations.jsonl").touch(); (output/"coverage-events.jsonl").touch()
        calls=[]
        def fake_dispatch(_root,_output,_trace,_experiment,_policy,_factory,op,ordinal,**_kwargs):
            calls.append(op["stage"])
            if op["stage"]=="shared_joint_decision":
                body=json.loads(op["messages"][1]["content"])
                content=json.dumps({"decisions":[{"span_id":s["span_id"],"action":"KEEP","quotes":[]}
                    for s in body["spans"]]},ensure_ascii=False)
            else:
                content="offline synthetic answer"
            return {"status":"succeeded","messages":op["messages"],"raw_response":content,
                "call_id":f"skip-{ordinal}","operation_key":op["operation_key"],"stage":op["stage"]}
        committed=set()
        with patch("rag_security_lab.evaluation.mixedevidence_live._dispatch",side_effect=fake_dispatch):
            live._run_assignment(ROOT,output,runtime,side,bipia,spans,None,"offline-test",
                None,None,1,{}, {},committed,{})
        self.assertNotIn("d_safety_verifier",calls)
        self.assertEqual(calls,["a_nodefense_generation","b_bipia_border_strings_generation",
            "shared_joint_decision","c_removal_only_generation","d_aes_r1_generation"])
        observations=[json.loads(line) for line in (output/"observations.jsonl").read_text().splitlines()]
        by_arm={row["arm"]:row for row in observations}
        self.assertEqual(by_arm["C"]["shared_joint_call_id"],by_arm["D"]["shared_joint_call_id"])
        self.assertEqual(by_arm["D"]["stage_details"]["verifier"]["status"],"SKIPPED_NO_VALID_SALVAGE_QUOTES")
        temp.cleanup()


if __name__ == "__main__":
    unittest.main()
