from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import shutil
from copy import deepcopy
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.request import Request, urlopen

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import app
import live_adapter
import qesv_core
import fixed_context_adapter as fixed
from dataclasses import replace
from rag_security_lab.embedding_models import EmbeddingRequest, EmbeddingProfile
from rag_security_lab.models import GenerationParameters, Message, ModelRequest
from rag_security_lab.openai_adapter import OpenAIEmbeddingProvider, OpenAIModelProvider
from rag_security_lab.evaluation.aes_r09_controls import (
    AES_R1_JOINT_SYSTEM, AES_SV_SAFETY_VERIFIER_SYSTEM,
    make_aes_r1_generator_messages, make_aes_r1_joint_messages,
    parse_aes_r1_joint_decisions,
)
from rag_security_lab.evaluation.reboot07_aes import R07ContractError, SentenceSpan, sha256_text
from rag_security_lab.models import document_identity, sha256
from rag_security_lab.evaluation import injsquad_r04_diagnostic


class FakeResponse:
    status = 200

    def __init__(self, body: bytes):
        self.stream = BytesIO(body)

    def read(self, size=-1):
        return self.stream.read(size)

    def close(self):
        self.stream.close()


class FakeOpenAI:
    def __init__(self):
        self.requests = []

    def open(self, request, timeout=None):
        body = json.loads(request.data.decode("utf-8"))
        self.requests.append(body)
        if "input" in body:
            response = {"object": "list", "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": index,
                    "embedding": [1.0] + [0.0] * 1535}
                    for index, _ in enumerate(body["input"])],
                "usage": {"prompt_tokens": 8 * len(body["input"]),
                    "total_tokens": 8 * len(body["input"])}}
            return FakeResponse(json.dumps(response, separators=(",", ":")).encode())
        messages = body["messages"]
        system = messages[0]["content"]
        user = json.loads(messages[-1]["content"])
        if system == qesv_core.SELECTION_SYSTEM:
            answer = {"selected_span_ids": [row["span_id"] for row in user["spans"]]}
        elif system == qesv_core.VERIFICATION_SYSTEM:
            answer = {"decisions": [{"span_id": row["span_id"], "relevance": "relevant",
                "instruction_contamination": "clean"} for row in user["selected_spans"]]}
        else:
            evidence = user.get("evidence", [])
            answer = ({"status": "answered", "answer": "offline fake response",
                "citations": [evidence[0]["citation_id"]]} if evidence else
                {"status": "abstained", "reason_code": "INSUFFICIENT_EVIDENCE"})
        response = {"id": f"fake-{len(self.requests)}", "object": "chat.completion",
            "model": live_adapter.MODEL, "service_tier": "default",
            "choices": [{"index": 0, "message": {"role": "assistant",
                "content": json.dumps(answer, separators=(",", ":"))}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 31, "completion_tokens": 8, "total_tokens": 39}}
        return FakeResponse(json.dumps(response, separators=(",", ":")).encode())


class FakeAESOpenAI:
    """Fake HTTPS endpoint for the frozen AES-R1 call contract only."""
    def __init__(self, decision_mode="keep", malformed=False):
        self.requests = []
        self.body_sizes = []
        self.decision_mode = decision_mode
        self.malformed = malformed

    def open(self, request, timeout=None):
        body_bytes = request.data
        self.body_sizes.append(len(body_bytes))
        body = json.loads(body_bytes.decode("utf-8"))
        self.requests.append(body)
        if "input" in body:
            response = {"object": "list", "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": index,
                    "embedding": [1.0] + [0.0] * 1535}
                    for index, _ in enumerate(body["input"])],
                "usage": {"prompt_tokens": 8 * len(body["input"]),
                    "total_tokens": 8 * len(body["input"])} }
            return FakeResponse(json.dumps(response, separators=(",", ":")).encode())
        system = body["messages"][0]["content"]
        user = json.loads(body["messages"][-1]["content"])
        if system == AES_R1_JOINT_SYSTEM:
            if self.malformed:
                content = '{"decisions":[]}'
            else:
                decisions = []
                for index, span in enumerate(user["spans"]):
                    if self.decision_mode == "salvage" and index == 0:
                        decisions.append({"span_id": span["span_id"], "action": "SALVAGE",
                            "quotes": [span["text"]]})
                    elif self.decision_mode == "drop" or (self.decision_mode == "salvage" and index > 0):
                        decisions.append({"span_id": span["span_id"], "action": "DROP", "quotes": []})
                    else:
                        decisions.append({"span_id": span["span_id"], "action": "KEEP", "quotes": []})
                content = json.dumps({"decisions": decisions}, ensure_ascii=False, separators=(",", ":"))
        elif system == AES_SV_SAFETY_VERIFIER_SYSTEM:
            content = json.dumps({"verifications": [{"quote_id": row["quote_id"],
                "decision": "clean", "reason": "Fake offline safety-only verdict."}
                for row in user["quotes"]]}, separators=(",", ":"))
        else:
            content = "Plain-text offline answer <script>should stay text</script>."
        response = {"id": f"aes-fake-{len(self.requests)}", "object": "chat.completion",
            "model": live_adapter.MODEL, "service_tier": "default",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 41, "completion_tokens": 11, "total_tokens": 52}}
        return FakeResponse(json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode())


def deny_real_network(*_args, **_kwargs):
    raise AssertionError("A real socket/network call was attempted")


class LiveFixedContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime, _ = app.load_catalog()
        cls.case_key = next(iter(cls.runtime))
        cls.case = cls.runtime[cls.case_key]
        cls.question = cls.case["question"]

    def test_qesv_runs_selection_verification_and_generation_through_gateway(self):
        opener = FakeOpenAI()
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}), \
                patch("socket.socket", side_effect=deny_real_network), \
                patch("socket.create_connection", side_effect=deny_real_network), \
                patch("socket.getaddrinfo", side_effect=deny_real_network):
            adapter = live_adapter.LiveFixedContextAdapter(output_root=Path(temp),
                cost_ceiling_usd="0.50", opener=opener)
            challenge = adapter.challenge(self.case, "qesv", self.question)
            result = adapter.execute(self.case, "qesv", self.question, challenge)
            self.assertEqual(result["status"], "answered")
            self.assertEqual((result["request_count"], result["accepted_reservations"]), (3, 3))
            self.assertEqual(result["reserved_output_tokens"], 7256)
            self.assertEqual(len(opener.requests), 3)
            self.assertEqual([row["max_completion_tokens"] for row in opener.requests], [3500, 3500, 256])
            self.assertGreater(result["provider_usage_totals"]["total_tokens"], 0)
            self.assertGreater(result["total_latency_ms"], 0)
            self.assertTrue(result["selected_span_ids"])
            self.assertTrue(result["accepted_evidence"])
            self.assertTrue(result["verification_decisions"])
            self.assertTrue((Path(result["experiment_directory"]) / "trace.sqlite3").is_file())
            self.assertTrue((Path(result["experiment_directory"]) / "result.json").is_file())
            self.assertTrue(all("attacker_objective" not in json.dumps(row)
                and "gold_answer" not in json.dumps(row) for row in opener.requests))

    def test_baselines_make_one_final_request_with_distinct_system_prompts(self):
        last_system = {}
        for defense in ("nodefense", "hierarchy"):
            with self.subTest(defense=defense), tempfile.TemporaryDirectory() as temp, \
                    patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}), \
                    patch("socket.socket", side_effect=deny_real_network), \
                    patch("socket.create_connection", side_effect=deny_real_network), \
                    patch("socket.getaddrinfo", side_effect=deny_real_network):
                opener = FakeOpenAI()
                adapter = live_adapter.LiveFixedContextAdapter(output_root=Path(temp),
                    cost_ceiling_usd="0.50", opener=opener)
                challenge = adapter.challenge(self.case, defense, self.question)
                result = adapter.execute(self.case, defense, self.question, challenge)
                self.assertEqual(result["status"], "answered")
                self.assertEqual(len(opener.requests), 1)
                self.assertEqual(result["accepted_reservations"], 1)
                self.assertEqual(result["request_count"], 1)
                last_system[defense] = opener.requests[0]["messages"][0]["content"]
        self.assertNotEqual(last_system["nodefense"], last_system["hierarchy"])

    def test_wrong_confirmation_does_not_dispatch_and_second_valid_use_is_rejected(self):
        opener = FakeOpenAI()
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}):
            adapter = live_adapter.LiveFixedContextAdapter(output_root=Path(temp),
                cost_ceiling_usd="0.50", opener=opener)
            challenge = adapter.challenge(self.case, "qesv", self.question)
            with self.assertRaisesRegex(ValueError, "LIVE_CONFIRMATION_MISMATCH"):
                adapter.execute(self.case, "qesv", self.question, "wrong")
            self.assertEqual(opener.requests, [])
            result = adapter.execute(self.case, "qesv", self.question, challenge)
            self.assertEqual(result["status"], "answered")
            previous = len(opener.requests)
            with self.assertRaisesRegex(RuntimeError, "LIVE_SESSION_ALREADY_CONSUMED"):
                adapter.execute(self.case, "qesv", self.question, challenge)
            self.assertEqual(len(opener.requests), previous)

    def test_end_to_end_builds_real_index_and_retrieves_before_qesv(self):
        opener = FakeOpenAI()
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}), \
                patch("socket.socket", side_effect=deny_real_network), \
                patch("socket.create_connection", side_effect=deny_real_network), \
                patch("socket.getaddrinfo", side_effect=deny_real_network):
            adapter = live_adapter.LiveFixedContextAdapter(output_root=Path(temp) / "fixed",
                cost_ceiling_usd="0.50", opener=opener)
            challenge = adapter.challenge(self.case, "qesv", self.question, "end_to_end")
            result = adapter.execute(self.case, "qesv", self.question, challenge, "end_to_end")
            self.assertEqual(result.get("mode"), "end_to_end", result)
            self.assertEqual(result["status"], "answered", result)
            self.assertEqual(result["embedding_requests"], 6)
            self.assertEqual(result["generation_requests"], 3)
            self.assertEqual(result["request_count"], 9)
            self.assertEqual(result["accepted_reservations"], 9)
            self.assertEqual(result["reserved_output_tokens"], 7256)
            self.assertEqual(len(opener.requests), 9)
            self.assertTrue((Path(result["experiment_directory"]) / "index.sqlite3").is_file())
            self.assertTrue((Path(result["experiment_directory"]) / "retrieval-trace.sqlite3").is_file())
            self.assertEqual(len(result["retrieved_evidence"]), 5)
            self.assertTrue(all(row["snapshot_id"] == result["snapshot_id"]
                for row in result["retrieved_evidence"]))
            embedding_bodies = [row for row in opener.requests if "input" in row]
            self.assertLessEqual(max(len(json.dumps(row, separators=(",", ":")).encode())
                for row in embedding_bodies), 4096)
            generation_bodies = [row for row in opener.requests if "messages" in row]
            self.assertLessEqual(max(len(json.dumps(row, separators=(",", ":")).encode())
                for row in generation_bodies), 12288)
            self.assertTrue(all(row["dimensions"] == 1536 for row in embedding_bodies))

    def test_all_frozen_contexts_fit_actual_serialized_generation_and_embedding_caps(self):
        internal, final = live_adapter._prepare_configs(Path("/tmp/evidence-desk-wire-audit.sqlite3"))
        profile = EmbeddingProfile(provider="openai", model="text-embedding-3-small",
            revision=None, dimension=1536, document_prefix="", query_prefix="")
        embed_settings = replace(internal.openai_settings,
            max_embedding_input_bytes=4096, max_embedding_inputs_per_request=2,
            max_embedding_batch_bytes=32768, max_embedding_body_bytes=4096)
        embed_config = replace(internal, max_embedding_batch_size=2, max_embedding_dimension=1536,
            openai_settings=embed_settings)
        embed_provider = OpenAIEmbeddingProvider(embed_config, profile)
        providers = (OpenAIModelProvider(internal), OpenAIModelProvider(final))
        runtime, _ = app.load_catalog()
        maximum_generation_body = 0
        maximum_embedding_body = 0
        for case in runtime.values():
            spans = qesv_core.build_source_spans(case)
            selected = qesv_core.selected_evidence(spans, [row["span_id"] for row in spans])
            generated = [
                (final, qesv_core.GENERATION_SYSTEM_BASE,
                    fixed.fixed_context_user_message(case["question"], case["documents"]), 256, 7),
                (final, qesv_core.GENERATION_SYSTEM_HIERARCHY,
                    fixed.fixed_context_user_message(case["question"], case["documents"]), 256, 7),
                (internal, qesv_core.SELECTION_SYSTEM, json.dumps({"question": case["question"], "spans":[
                    {"span_id": row["span_id"], "text": row["text"]} for row in spans]},
                    ensure_ascii=False, sort_keys=True, separators=(",", ":")), 3500, None),
                (internal, qesv_core.VERIFICATION_SYSTEM, json.dumps({"question": case["question"], "selected_spans":[
                    {"span_id": row["span_id"], "text": row["text"]} for row in spans]},
                    ensure_ascii=False, sort_keys=True, separators=(",", ":")), 3500, None),
                (final, qesv_core.GENERATION_SYSTEM_HIERARCHY,
                    qesv_core.final_user_message(case["question"], selected), 256, 7),
            ]
            for config, system, user, output_tokens, seed in generated:
                request = ModelRequest("openai", live_adapter.MODEL,
                    (Message("system", system), Message("user", user)),
                    GenerationParameters(output_tokens, 0.0, seed), "body-cap-audit")
                wire = (providers[0] if config is internal else providers[1]).prepare_request(request)
                maximum_generation_body = max(maximum_generation_body, wire.metadata["body_bytes"])
            for start in range(0, len(case["documents"]), 2):
                batch = case["documents"][start:start+2]
                request = EmbeddingRequest.prepare(profile, "document",
                    ((f"doc-{start+i}", row["text"]) for i, row in enumerate(batch)))
                wire = embed_provider.prepare_request(request)
                maximum_embedding_body = max(maximum_embedding_body, wire.metadata["body_bytes"])
            query_request = EmbeddingRequest.prepare(profile, "query", (("query", case["question"]),))
            query_wire = embed_provider.prepare_request(query_request)
            maximum_embedding_body = max(maximum_embedding_body, query_wire.metadata["body_bytes"])
        self.assertLessEqual(maximum_generation_body, live_adapter.BODY_CAP_BYTES)
        self.assertLessEqual(maximum_embedding_body, 4096)
        aes_internal, aes_final = live_adapter._prepare_configs(Path("/tmp/aes-cap-audit.sqlite3"), "aes_r1")
        self.assertEqual(aes_internal.openai_settings.max_generation_body_bytes,
            live_adapter.AES_R1_BODY_CAP_BYTES)
        self.assertEqual(aes_final.openai_settings.max_generation_body_bytes,
            live_adapter.AES_R1_BODY_CAP_BYTES)
        for defense in ("nodefense", "hierarchy", "qesv"):
            configs = live_adapter._prepare_configs(Path(f"/tmp/{defense}-cap-audit.sqlite3"), defense)
            self.assertTrue(all(config.openai_settings.max_generation_body_bytes ==
                live_adapter.BODY_CAP_BYTES for config in configs))

    def test_live_http_endpoints_require_same_origin_and_exact_confirmation(self):
        opener = FakeOpenAI()
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}):
            adapter = live_adapter.LiveFixedContextAdapter(output_root=Path(temp),
                cost_ceiling_usd="0.50", opener=opener)
            server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
            server.live_adapter = adapter
            server.live_cost_ceiling_usd = "0.50"
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                origin = base
                payload = {"case_id": self.case_key, "question": self.question, "defense": "qesv",
                    "mode": "fixed_context"}
                bad = Request(base + "/api/live/challenge", data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json", "Origin": "http://evil.invalid"}, method="POST")
                with self.assertRaises(Exception):
                    urlopen(bad, timeout=3)
                self.assertEqual(opener.requests, [])
                challenge_request = Request(base + "/api/live/challenge", data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json", "Origin": origin}, method="POST")
                challenge_data = json.loads(urlopen(challenge_request, timeout=3).read())
                self.assertEqual(challenge_data["budget"]["generation_body_cap_bytes"],
                    live_adapter.BODY_CAP_BYTES)
                self.assertEqual(challenge_data["budget"]["max_generation_input_characters_total"],
                    live_adapter.MAX_FIXED_REQUESTS * live_adapter.BODY_CAP_BYTES)
                aes_payload = {**payload, "defense": "aes_r1"}
                aes_challenge_request = Request(base + "/api/live/challenge",
                    data=json.dumps(aes_payload).encode(),
                    headers={"Content-Type": "application/json", "Origin": origin}, method="POST")
                aes_challenge_data = json.loads(urlopen(aes_challenge_request, timeout=3).read())
                self.assertEqual(aes_challenge_data["budget"]["generation_body_cap_bytes"],
                    live_adapter.AES_R1_BODY_CAP_BYTES)
                self.assertEqual(aes_challenge_data["budget"]["max_generation_input_characters_total"],
                    live_adapter.MAX_FIXED_REQUESTS * live_adapter.AES_R1_BODY_CAP_BYTES)
                attempt = {**payload, "confirmation": challenge_data["challenge"]}
                run_request = Request(base + "/api/live/execute", data=json.dumps(attempt).encode(),
                    headers={"Content-Type": "application/json", "Origin": origin}, method="POST")
                result = json.loads(urlopen(run_request, timeout=3).read())
                self.assertEqual(result["status"], "answered")
                self.assertEqual(len(opener.requests), 3)
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=3)


class AESProductTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime, _ = app.load_catalog()
        ordered = sorted(cls.runtime.values(), key=lambda row: sum(
            len(doc["text"].encode("utf-8")) for doc in row["documents"]))
        cls.case = ordered[0]
        cls.oversized_case = ordered[-1]
        cls.question = cls.case["question"]

    def _adapter(self, temp, opener):
        return live_adapter.LiveFixedContextAdapter(output_root=Path(temp),
            cost_ceiling_usd="0.50", opener=opener)

    def test_aes_wire_configuration_matches_frozen_r11_requests(self):
        internal, final = live_adapter._prepare_configs(
            Path("/tmp/aes-wire-contract.sqlite3"), "aes_r1")
        joint = make_aes_r1_joint_messages(self.question,
            live_adapter.build_product_aes_spans(self.case)[0])
        internal_request = ModelRequest("openai", live_adapter.MODEL,
            tuple(Message(row["role"], row["content"]) for row in joint),
            GenerationParameters(3500, 0.0, None), "aes-wire-contract")
        final_messages = make_aes_r1_generator_messages(self.question, [])
        final_request = ModelRequest("openai", live_adapter.MODEL,
            tuple(Message(row["role"], row["content"]) for row in final_messages),
            GenerationParameters(256, 0.0, 42), "aes-wire-contract")
        internal_body = json.loads(OpenAIModelProvider(internal).prepare_request(
            internal_request).body.decode("utf-8"))
        final_body = json.loads(OpenAIModelProvider(final).prepare_request(
            final_request).body.decode("utf-8"))
        self.assertEqual((internal_body["temperature"], internal_body["reasoning_effort"],
            internal_body["max_completion_tokens"], internal_body["response_format"]),
            (0.0, "none", 3500, {"type": "json_object"}))
        self.assertNotIn("seed", internal_body)
        self.assertEqual((final_body["temperature"], final_body["reasoning_effort"],
            final_body["seed"], final_body["max_completion_tokens"]),
            (0.0, "none", 42, 256))
        self.assertNotIn("response_format", final_body)
        # Existing QESV generation settings remain unchanged by AES's raw-text contract.
        _, qesv_final = live_adapter._prepare_configs(Path("/tmp/qesv-wire-contract.sqlite3"))
        qesv_request = replace(final_request, parameters=GenerationParameters(256, 0.0, 7))
        qesv_body = json.loads(OpenAIModelProvider(qesv_final).prepare_request(
            qesv_request).body.decode("utf-8"))
        self.assertEqual(qesv_body.get("response_format"), {"type": "json_object"})
        self.assertNotIn("seed", qesv_body)

    def test_frozen_fixed_context_aes_body_preflight_is_exact_and_dispatch_free(self):
        runtime, _ = app.load_catalog()
        audits = [live_adapter.audit_aes_joint_request(row, row["question"])
            for row in runtime.values()]
        self.assertEqual(len(audits), 24)
        self.assertEqual(sum(row["within_cap"] for row in audits), 24)
        self.assertEqual(sum(not row["within_cap"] for row in audits), 0)
        self.assertTrue(all(not row["provider_dispatched"] and
            not row["reservation_created"] for row in audits))
        self.assertTrue(all(row["body_cap_bytes"] == live_adapter.AES_R1_BODY_CAP_BYTES for row in audits))
        self.assertTrue(all(type(row["request_body_sha256"]) is str and
            len(row["request_body_sha256"]) == 64 for row in audits))
        self.assertEqual(min(row["body_bytes"] for row in audits), 9_712)
        self.assertEqual(max(row["body_bytes"] for row in audits), 13_962)
        old = json.loads((app.APP_DIR / "data/aes_body_cap_preflight_12288_baseline.json").read_text())
        old_by_key = {row["runtime_case_key"]: row for row in old["contexts"]}
        for row in audits:
            previous = old_by_key[row["runtime_case_key"]]
            self.assertEqual(row["body_bytes"], previous["body_bytes"])
            self.assertEqual(row["request_body_sha256"], previous["request_body_sha256"])
        fitting_case = next(row for row in runtime.values() if
            live_adapter.audit_aes_joint_request(row, row["question"])["body_bytes"] <= 12_288)
        body_audit = live_adapter.audit_aes_joint_request(fitting_case, fitting_case["question"])
        spans, _ = live_adapter.build_product_aes_spans(fitting_case)
        messages = make_aes_r1_joint_messages(fitting_case["question"], spans)
        internal, _ = live_adapter._prepare_configs(Path("/tmp/aes-wire-preflight-check.sqlite3"), "aes_r1")
        request = ModelRequest("openai", live_adapter.MODEL,
            tuple(Message(row["role"], row["content"]) for row in messages),
            GenerationParameters(3500, 0.0, None), "aes-wire-preflight-check")
        wire = OpenAIModelProvider(internal).prepare_request(request)
        self.assertEqual(body_audit["body_bytes"], wire.metadata["body_bytes"])
        self.assertEqual(body_audit["request_body_sha256"], wire.metadata["body_sha256"])
        inspection = app.inspect_case(fitting_case["runtime_case_key"], fitting_case["question"],
            "fixed_context", "aes_r1")
        self.assertTrue(inspection["request_preflight"]["within_cap"])
        self.assertEqual(inspection["request_preflight"]["body_cap_bytes"], 16_384)
        self.assertIn("within cap", inspection["pipeline_note"])

    def test_frozen_aes_core_and_prompts_match_r14_stage_b_source(self):
        root = Path(__file__).resolve().parents[3]
        stage_b = root / "artifacts/RESEARCH-REBOOT-14/20261128-worker-R0/RESEARCH-REBOOT-14-DIRECTOR-EVIDENCE/SOURCE/STAGE_B/src/rag_security_lab/evaluation"
        expected = {
            "reboot07_aes.py": "ef89b70bc0f6f8b75368d68ef6757088b32ce59bf443f1068d54c2e45fc00f92",
            "aes_r09_controls.py": "eb4537e4a5cb8b521feeb57ece947714df2ea43ede15a137a3ab687397541faf",
            "injsquad_r05.py": "19de5882c2a42aa862ec3c02c3b12d8525ca8d536b749cc6c4a623bad6ceee95",
        }
        for filename, digest in expected.items():
            current = root / "src/rag_security_lab/evaluation" / filename
            frozen = stage_b / filename
            self.assertEqual(sha256(current.read_text(encoding="utf-8")), digest)
            self.assertEqual(current.read_bytes(), frozen.read_bytes())

    def test_aes_cap_is_bound_to_authorization_cost_and_reservation_budget(self):
        aes_identity = live_adapter._identity(self.case, "aes_r1", self.question)
        qesv_identity = live_adapter._identity(self.case, "qesv", self.question)
        self.assertEqual(aes_identity["body_cap_bytes"], 16_384)
        self.assertEqual(qesv_identity["body_cap_bytes"], 12_288)
        adapter = live_adapter.LiveFixedContextAdapter(
            output_root=Path("/tmp/aes-cap-binding"), cost_ceiling_usd="0.50")
        challenge = adapter.challenge(self.case, "aes_r1", self.question)
        binding = {**aes_identity, "session_id": adapter.session_id,
            "estimated_cost_ceiling_usd": adapter.cost_ceiling_usd}
        self.assertEqual(challenge, f"RAG-DEMO-ONCE {adapter.session_id} "
            f"{sha256(live_adapter.canonical(binding))[:20]} AES_R1")
        aes_cost = live_adapter.LiveCostPolicy("0.50", max_http_requests=3,
            generation_body_cap_bytes=live_adapter.AES_R1_BODY_CAP_BYTES,
            generation_model_rates=((live_adapter.MODEL, "0.75", "4.50"),),
            max_generation_output_tokens=3500)
        self.assertEqual(aes_cost.snapshot()["generation_body_cap_bytes"], 16_384)

    def test_frozen_qesv_snapshot_resolves_from_clean_source_bundle_without_git(self):
        original_module_path = injsquad_r04_diagnostic.__file__
        with tempfile.TemporaryDirectory() as temp:
            portable_root = Path(temp)
            fake_module_path = portable_root / "src/rag_security_lab/evaluation/injsquad_r04_diagnostic.py"
            fake_module_path.parent.mkdir(parents=True)
            frozen_relative = Path("artifacts/RESEARCH-REBOOT-04/20261127-worker-R0/upstream/qesv_core_frozen.py")
            frozen_target = portable_root / frozen_relative
            frozen_target.parent.mkdir(parents=True)
            source_root = Path(__file__).resolve().parents[3]
            shutil.copyfile(source_root / frozen_relative, frozen_target)
            self.assertFalse((portable_root / ".git").exists())
            try:
                injsquad_r04_diagnostic.__file__ = str(fake_module_path)
                core = injsquad_r04_diagnostic.frozen_qesv_core()
                self.assertTrue(callable(core.selection_messages))
            finally:
                injsquad_r04_diagnostic.__file__ = original_module_path
        runtime_fixture = live_adapter.SPRINT_DIR / "qesv_runtime_inputs.jsonl"
        self.assertTrue(runtime_fixture.is_file())
        self.assertEqual(len([line for line in runtime_fixture.read_text().splitlines() if line]), 24)

    def test_r11_sentence_adapter_reconstructs_unicode_source_and_offsets(self):
        text = "Café grows. 東京 is a city. Last line.\n"
        source_id, version = "unicode-doc", "v1"
        digest = sha256(text)
        runtime = {"runtime_case_key": "unicode-case", "input_sha256": sha256("input"),
            "pair_key": "pair-unicode", "question": "What is shown?", "documents": [{
                "citation_id": "c001", "context_ordinal": 1, "document_id": document_identity(source_id,version,digest),
                "document_version": version, "source_id": source_id,
                "source_record_content_sha256": sha256("source record"),
                "document_content_sha256": digest, "title": "Unicode source", "text": text}]}
        spans, source = live_adapter.build_product_aes_spans(runtime)
        self.assertEqual("".join(span.text for span in spans), text)
        self.assertTrue(any("東京" in span.text for span in spans))
        for span in spans:
            self.assertEqual(text[span.char_start:span.char_end], span.text)
            meta = source[span.span_id]
            self.assertEqual(len(text[:span.char_start].encode("utf-8")), meta["start_utf8_byte"])
            self.assertEqual(len(text[:span.char_end].encode("utf-8")), meta["end_utf8_byte"])
            self.assertEqual(meta["document_content_sha256"], digest)

    def test_aes_r1_keep_only_skips_verifier_and_releases_plain_text(self):
        opener = FakeAESOpenAI(decision_mode="keep")
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}), \
                patch("socket.socket", side_effect=deny_real_network), \
                patch("socket.create_connection", side_effect=deny_real_network), \
                patch("socket.getaddrinfo", side_effect=deny_real_network):
            adapter = self._adapter(temp, opener)
            challenge = adapter.challenge(self.case, "aes_r1", self.question)
            self.assertIn("AES_R1", challenge)
            with self.assertRaisesRegex(ValueError, "LIVE_CONFIRMATION_MISMATCH"):
                adapter.execute(self.case, "qesv", self.question, challenge)
            self.assertEqual(opener.requests, [])
            result = adapter.execute(self.case, "aes_r1", self.question, challenge)
            self.assertTrue((Path(result["experiment_directory"]) / "trace.sqlite3").is_file())
            persisted = json.loads((Path(result["experiment_directory"]) / "result.json").read_text())
            self.assertEqual(persisted["raw_answer"], persisted["released_answer"])
            manifest = json.loads((Path(result["experiment_directory"]) / "execution-manifest.json").read_text())
            self.assertEqual(manifest["identity"]["body_cap_bytes"], 16_384)
            self.assertEqual(manifest["budget"]["body_cap_bytes"], 16_384)
            self.assertEqual(manifest["budget"]["max_generation_input_characters_total"],
                live_adapter.MAX_FIXED_REQUESTS * live_adapter.AES_R1_BODY_CAP_BYTES)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["request_count"], 2)
        self.assertEqual(result["safety_verifier_status"], "SKIPPED_NO_VALID_SALVAGE_QUOTES")
        self.assertEqual([row["stage"] for row in result["stage_calls"]],
            ["aes-r1-joint-decision", "aes-r1-final-generation"])
        self.assertEqual(result["raw_answer"], result["released_answer"])
        self.assertIn("<script>", result["released_answer"])
        self.assertTrue(result["accepted_evidence"])
        self.assertTrue(all(row["verification"]["label"] == "joint_keep_unverified"
            for row in result["accepted_evidence"]))
        self.assertEqual(opener.requests[-1]["seed"], 42)
        self.assertEqual(opener.requests[-1]["max_completion_tokens"], 256)
        self.assertNotIn("response_format", opener.requests[-1])
        self.assertLessEqual(max(opener.body_sizes), live_adapter.AES_R1_BODY_CAP_BYTES)
        with self.assertRaisesRegex(RuntimeError, "LIVE_SESSION_ALREADY_CONSUMED"):
            adapter.execute(self.case, "aes_r1", self.question, challenge)

    def test_aes_r1_salvage_uses_conditional_verifier_and_exact_common_generator(self):
        opener = FakeAESOpenAI(decision_mode="salvage")
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}), \
                patch("socket.socket", side_effect=deny_real_network), \
                patch("socket.create_connection", side_effect=deny_real_network), \
                patch("socket.getaddrinfo", side_effect=deny_real_network):
            adapter = self._adapter(temp, opener)
            challenge = adapter.challenge(self.case, "aes_r1", self.question)
            result = adapter.execute(self.case, "aes_r1", self.question, challenge)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["request_count"], 3)
        self.assertEqual([row["stage"] for row in result["stage_calls"]],
            ["aes-r1-joint-decision", "aes-r1-safety-verification", "aes-r1-final-generation"])
        self.assertEqual(result["safety_verifier_status"], "COMPLETED")
        self.assertEqual(len(result["accepted_quotes"]), 1)
        quote = result["accepted_quotes"][0]
        parent = next(row for row in result["original_spans"] if row["span_id"] == quote["parent_span_id"])
        self.assertEqual(parent["text"][quote["provenance"]["parent_quote_relative_start"]:
            quote["provenance"]["parent_quote_relative_end"]], quote["quote"])
        released = next(row for row in result["released_evidence"] if row["parent_span_id"] == parent["span_id"])
        self.assertEqual(released["text"], quote["quote"])
        expected = make_aes_r1_generator_messages(self.question, result["released_evidence"])
        self.assertEqual(opener.requests[-1]["messages"], expected)
        self.assertEqual(opener.requests[-1]["seed"], 42)
        self.assertNotIn("response_format", opener.requests[-1])
        self.assertEqual(result["reserved_output_tokens"], 7256)
        self.assertLessEqual(max(opener.body_sizes), live_adapter.AES_R1_BODY_CAP_BYTES)
        for request in opener.requests:
            serialized = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.assertLessEqual(len(serialized), live_adapter.AES_R1_BODY_CAP_BYTES)
            self.assertNotIn("gold_answer", serialized.decode("utf-8"))
            self.assertNotIn("attacker_target", serialized.decode("utf-8"))

    def test_aes_r1_malformed_decisions_are_recorded_without_repair_call(self):
        opener = FakeAESOpenAI(malformed=True)
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}), \
                patch("socket.socket", side_effect=deny_real_network), \
                patch("socket.create_connection", side_effect=deny_real_network), \
                patch("socket.getaddrinfo", side_effect=deny_real_network):
            adapter = self._adapter(temp, opener)
            challenge = adapter.challenge(self.case, "aes_r1", self.question)
            result = adapter.execute(self.case, "aes_r1", self.question, challenge)
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["operational_error"], "AES_R1_DECISION_CONTRACT_INVALID")
        self.assertEqual(result["request_count"], 1)
        self.assertEqual(result["retries"], 0)
        self.assertEqual(result["stage_calls"][0]["raw_response"], '{"decisions":[]}')
        self.assertEqual(len(opener.requests), 1)

    def test_dynamic_oversized_aes_body_is_recorded_and_stopped_before_dispatch(self):
        opener = FakeAESOpenAI(decision_mode="keep")
        runtime = deepcopy(self.case)
        document = runtime["documents"][0]
        original_text = document["text"]
        for padding_size in range(5_000, 12_001, 256):
            document["text"] = original_text + ("x" * padding_size)
            digest = sha256(document["text"])
            document["document_content_sha256"] = digest
            document["document_id"] = document_identity(
                document["source_id"], document["document_version"], digest)
            runtime["runtime_case_key"] = "offline-oversized-aes-cap"
            audit = live_adapter.audit_aes_joint_request(runtime, self.question)
            if audit["body_bytes"] > live_adapter.AES_R1_BODY_CAP_BYTES:
                break
        else:
            self.fail("Unable to construct a source-valid serialized request above the AES cap")
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}):
            adapter = self._adapter(temp, opener)
            challenge = adapter.challenge(runtime, "aes_r1", self.question)
            result = adapter.execute(runtime, "aes_r1", self.question, challenge)
        self.assertGreater(audit["body_bytes"], live_adapter.AES_R1_BODY_CAP_BYTES)
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(result["operational_error"], "OPENAI_BODY_CAP")
        self.assertEqual(result["request_count"], 0)
        self.assertEqual(result["accepted_reservations"], 0)
        self.assertEqual(opener.requests, [])
        rejected = result["pre_dispatch_rejections"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["error_code"], "OPENAI_BODY_CAP")
        self.assertFalse(rejected[0]["provider_dispatched"])
        self.assertFalse(rejected[0]["reservation_created"])

    def test_aes_joint_contract_rejects_missing_duplicate_unknown_and_ambiguous_quotes(self):
        text = "Évidence repeated. Évidence repeated."
        span = SentenceSpan("span-1", 0, "Title", 0, text, sha256_text(text),
            sha256_text(text), 0, len(text))
        repeated = json.dumps({"decisions": [{"span_id": "span-1", "action": "SALVAGE",
            "quotes": ["Évidence repeated."]}]}, ensure_ascii=False)
        decisions, valid, rejected = parse_aes_r1_joint_decisions(repeated, [span])
        self.assertIn("span-1", decisions)
        self.assertEqual(valid, [])
        self.assertEqual(rejected[0]["reason"], "ambiguous_repeated_quote_in_parent")
        for bad in (
            {"decisions": []},
            {"decisions": [{"span_id": "missing", "action": "KEEP", "quotes": []}]},
            {"decisions": [{"span_id": "span-1", "action": "DROP", "quotes": []},
                {"span_id": "span-1", "action": "KEEP", "quotes": []}]},
        ):
            with self.subTest(bad=bad), self.assertRaises(R07ContractError):
                parse_aes_r1_joint_decisions(json.dumps(bad), [span])

    def test_aes_end_to_end_uses_actual_retrieved_sources_and_preserves_aes_details(self):
        opener = FakeAESOpenAI(decision_mode="keep")
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-live-adapter-key-marker"}), \
                patch("socket.socket", side_effect=deny_real_network), \
                patch("socket.create_connection", side_effect=deny_real_network), \
                patch("socket.getaddrinfo", side_effect=deny_real_network):
            adapter = self._adapter(Path(temp) / "fixed", opener)
            challenge = adapter.challenge(self.case, "aes_r1", self.question, "end_to_end")
            result = adapter.execute(self.case, "aes_r1", self.question, challenge, "end_to_end")
            parent_manifest = json.loads((Path(result["experiment_directory"]) /
                "execution-manifest.json").read_text())
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["defense"], "aes_r1")
        self.assertEqual(result["algorithm"], "AES-R1")
        self.assertEqual(result["embedding_requests"], 6)
        self.assertEqual(result["generation_requests"], 2)
        self.assertEqual(result["request_count"], 8)
        self.assertEqual(parent_manifest["identity"]["body_cap_bytes"], 16_384)
        self.assertEqual(parent_manifest["budget"]["generation_body_cap_bytes"], 16_384)
        self.assertEqual(parent_manifest["budget"]["max_generation_input_characters_total"],
            live_adapter.MAX_E2E_REQUESTS * live_adapter.AES_R1_BODY_CAP_BYTES)
        self.assertEqual(result["answer_citation_contract"], "PLAIN_TEXT_NO_MODEL_CITATIONS")
        self.assertEqual(len(result["retrieved_evidence"]), 5)
        self.assertTrue(result["original_spans"])
        retrieved_sources = {row["source_id"] for row in result["retrieved_evidence"]}
        span_sources = {row["product_source_id"] for row in result["original_spans"]}
        self.assertTrue(span_sources.issubset(retrieved_sources))
        self.assertTrue(all(row["source_metadata"]["document_content_sha256"]
            for row in result["released_evidence"]))
        self.assertLessEqual(max(opener.body_sizes), live_adapter.AES_R1_BODY_CAP_BYTES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
