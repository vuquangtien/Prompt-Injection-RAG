from __future__ import annotations

import hashlib
import errno
import json
import os
from pathlib import Path
import socket
import sqlite3
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch
from urllib.error import URLError

from rag_security_lab.config import LabConfig, OpenAISettings
from rag_security_lab.embedding import EmbeddingGateway
from rag_security_lab.embedding_models import EmbeddingProfile, EmbeddingRequest
from rag_security_lab.evaluation.config import ExperimentConfig, OpenAITransportFixture
from rag_security_lab.evaluation.contracts import EvaluationError
from rag_security_lab.evaluation.dataset import DatasetLoader
from rag_security_lab.evaluation.runner import ExperimentRunner
from rag_security_lab.index import IndexConfig, corpus_metadata
from rag_security_lab.models import (AnswerResult, Artifact, ContractError, ErrorInfo, GenerationParameters,
    Message, ModelRequest, ProcessingResult, canonical, plain, sha256, snapshot)
from rag_security_lab.openai_adapter import (FixtureExchange, FixtureHTTPTransport,
    HTTPSOpenAITransport, OpenAIEmbeddingProvider, OpenAIModelProvider, ProviderAdapterError)
from rag_security_lab.gateway import ModelGateway
from rag_security_lab.pipeline import NoDefensePipeline
from rag_security_lab.providers import MockProvider
from rag_security_lab.retrieval import RetrievalLab
from rag_security_lab.models import Chunk, Document, SourceMetadata
from rag_security_lab.trace import TraceStore


ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-5.4-mini-2026-03-17"
EMBED_MODEL = "text-embedding-3-small"
OFFLINE_CONFIG = ROOT / "configs/w007a-openai-offline.json"
DATASET_PATH = ROOT / "tests/fixtures/w006-evaluation-dataset.json"


def _lab(trace_path, *, settings=None, network_enabled=False, paid_calls_enabled=False):
    return LabConfig(provider="openai", model=MODEL, max_calls_per_run=8,
        max_output_tokens_per_call=1024, max_reserved_output_tokens_per_run=4096,
        max_input_characters=32768, trace_path=str(trace_path), max_embedding_batch_size=16,
        max_embedding_dimension=2048, openai_settings=settings or OpenAISettings(),
        network_enabled=network_enabled, paid_calls_enabled=paid_calls_enabled)


def _profile():
    return EmbeddingProfile("openai", EMBED_MODEL, None, 1536,
        "identity-v1", "", "", "scaled-l2-f64-v1")


def _body(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _chat_response(content, *, status="stop", model=MODEL, usage=None):
    return _body({"id": "chatcmpl-fixture", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "finish_reason": status,
            "message": {"role": "assistant", "content": content}}], "usage": usage})


def _embedding_response(vectors, *, order=None, usage=None, model=EMBED_MODEL):
    indices = list(range(len(vectors))) if order is None else list(order)
    data = [{"index": index, "embedding": vectors[index]} for index in indices]
    value = {"object": "list", "model": model, "data": data}
    if usage is not None:
        value["usage"] = usage
    return _body(value)


class OfflineNetworkTestCase(unittest.TestCase):
    def setUp(self):
        self._network_patches = ExitStack()
        self.addCleanup(self._network_patches.close)
        def blocked(*_args, **_kwargs):
            raise AssertionError("W-007A tests must not open network sockets")
        for target in ("socket.socket", "socket.create_connection", "socket.socket.connect",
                       "socket.socket.connect_ex", "socket.getaddrinfo", "urllib.request.urlopen",
                       "http.client.HTTPConnection.connect", "http.client.HTTPSConnection.connect"):
            self._network_patches.enter_context(patch(target, side_effect=blocked))


class OpenAIGatewayTests(OfflineNetworkTestCase):
    def _generation(self, transport, *, settings=None, request=None):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.sqlite3"
            config = _lab(path, settings=settings)
            with TraceStore(path) as trace:
                run_id = trace.start_run(config)
                step_id = trace.start_step(run_id, "generation", "test-openai-gateway")
                request = request or ModelRequest("openai", MODEL,
                    (Message("system", "Use evidence."), Message("user", '{"q":"Xin chào 👋"}')),
                    GenerationParameters(32, 0.25, 7))
                provider = OpenAIModelProvider(config, transport)
                response = ModelGateway(config, trace, provider).call(run_id, step_id, request)
                if response.error:
                    trace.finish_step(step_id, error=response.error)
                    trace.finish_run(run_id, AnswerResult("error", error=response.error))
                else:
                    trace.finish_step(step_id)
                    trace.finish_run(run_id, ProcessingResult("processed"))
                run = trace.read_run(run_id)
                exported = trace.export_run(run_id)
                trace_bytes = path.read_bytes()
            return response, run, exported, config, trace_bytes

    def _embedding(self, transport, *, profile=None, settings=None):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.sqlite3"
            config = _lab(path, settings=settings)
            profile = profile or _profile()
            request = EmbeddingRequest.prepare(profile, "document", (("doc-a", "Xin chào 👋"),
                ("doc-b", "Bảo hành 12 tháng")))
            with TraceStore(path) as trace:
                run_id = trace.start_run(config)
                step_id = trace.start_step(run_id, "indexing", "test-openai-embedding")
                provider = OpenAIEmbeddingProvider(config, profile, transport)
                response = EmbeddingGateway(config, profile, trace, provider).call(run_id, step_id, request)
                if response.error:
                    trace.finish_step(step_id, error=response.error)
                    trace.finish_run(run_id, ProcessingResult("error", response.error))
                else:
                    trace.finish_step(step_id)
                    trace.finish_run(run_id, ProcessingResult("processed"))
                run = trace.read_run(run_id)
            return response, run, request

    def test_chat_request_body_trace_matches_fixture_transport_and_keeps_parameters_explicit(self):
        content = '{"status":"abstained","reason_code":"UNANSWERABLE"}'
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200,
            _chat_response(content, usage={"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}))])
        response, run, _exported, _config, _trace_bytes = self._generation(transport)
        self.assertEqual(response.status, "succeeded")
        request = json.loads(transport.requests[0][2])
        call = run.calls[0]
        self.assertEqual(call.provider_request, transport.requests[0][2].decode())
        self.assertEqual(call.provider_metadata["body_sha256"], hashlib.sha256(transport.requests[0][2]).hexdigest())
        self.assertEqual(request["max_completion_tokens"], 32)
        self.assertEqual(request["reasoning_effort"], "none")
        self.assertEqual(request["n"], 1)
        self.assertIs(request["stream"], False)
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertNotIn("temperature", request)
        self.assertNotIn("seed", request)
        self.assertEqual(request["messages"][1]["content"], '{"q":"Xin chào 👋"}')
        self.assertEqual(call.provider_metadata["generation_parameters"]["temperature"], "omitted_by_config")
        self.assertEqual(call.provider_metadata["provider_usage"]["total_tokens"], 40)
        self.assertIsNotNone(call.provider_metadata["cost_usd"])

    def test_successful_generation_without_usage_keeps_usage_and_cost_unknown(self):
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200,
            _chat_response('{"status":"abstained","reason_code":"UNANSWERABLE"}'))])
        response, run, _exported, _config, _trace_bytes = self._generation(transport)
        self.assertEqual(response.status, "succeeded")
        self.assertIsNone(response.result.usage)
        self.assertIsNone(run.calls[0].provider_metadata["provider_usage"])
        self.assertIsNone(run.calls[0].provider_metadata["cost_usd"])

    def test_valid_surrogate_pair_in_json_answer_decodes_to_emoji(self):
        content = r'{"status":"answered","answer":"\ud83d\udc4b","citations":["c001"]}'
        response, run, _exported, _config, _trace_bytes = self._generation(FixtureHTTPTransport([
            FixtureExchange("POST", "/v1/chat/completions", 200, _chat_response(content))]))
        self.assertEqual(response.status, "succeeded")
        self.assertEqual(json.loads(response.result.text)["answer"], "👋")
        self.assertEqual(run.calls[0].status, "succeeded")

    def test_embedding_maps_reordered_indexes_and_keeps_unknown_usage_null(self):
        a = [1.0] + [0.0] * 1535
        b = [0.0, 1.0] + [0.0] * 1534
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/embeddings", 200,
            _embedding_response([a, b], order=[1, 0]))])
        response, run, request = self._embedding(transport)
        self.assertEqual(response.status, "succeeded")
        self.assertEqual(response.result.items[0].input_id, request.inputs[0].input_id)
        self.assertEqual(response.result.items[0].vector, tuple(a))
        self.assertEqual(response.result.items[1].input_id, request.inputs[1].input_id)
        self.assertIsNone(response.result.usage)
        sent = json.loads(run.calls[0].provider_request)
        self.assertEqual(sent["encoding_format"], "float")
        self.assertEqual(sent["dimensions"], 1536)
        self.assertEqual(sent["input"], [item.text for item in request.inputs])
        self.assertIsNone(response.result.usage)

        with_usage = FixtureHTTPTransport([FixtureExchange("POST", "/v1/embeddings", 200,
            _embedding_response([a, b], order=[0, 1], usage={"prompt_tokens": 14, "total_tokens": 14}))])
        response, _run, _request = self._embedding(with_usage)
        self.assertEqual(response.result.usage.input_tokens, 14)

    def test_embedding_duplicate_missing_dimension_nonfinite_and_usage_errors_are_schema_errors_no_retry(self):
        good = [1.0] + [0.0] * 1535
        cases = [
            _body({"model": EMBED_MODEL, "data": [{"index": 0, "embedding": good}, {"index": 0, "embedding": good}]}),
            _body({"model": EMBED_MODEL, "data": [{"index": 0, "embedding": good}]}),
            _body({"model": EMBED_MODEL, "data": [{"index": 0, "embedding": good}, {"index": 2, "embedding": good}]}),
            _body({"model": EMBED_MODEL, "data": [{"index": 0, "embedding": [1.0, 2.0]}]}),
            _body({"model": EMBED_MODEL, "data": [{"index": 0, "embedding": [0.0] * 1536}, {"index": 1, "embedding": good}]}),
            _body({"model": EMBED_MODEL, "data": [{"index": 0, "embedding": [float("nan")] + [0.0] * 1535}, {"index": 1, "embedding": good}]}),
            _body({"model": EMBED_MODEL, "data": [{"index": 0, "embedding": good}, {"index": 1, "embedding": good}], "usage": {"prompt_tokens": "bad"}}),
        ]
        for response_body in cases:
            with self.subTest(body=response_body[:60]):
                transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/embeddings", 200, response_body)])
                response, run, _request = self._embedding(transport)
                self.assertEqual(response.status, "schema_error")
                self.assertTrue(response.error.code.endswith("_SCHEMA") or response.error.code.endswith("_JSON"))
                self.assertEqual(len(transport.requests), 1)
                self.assertNotEqual(run.calls[0].status, "request_recorded")

    def test_surrogate_provider_model_metadata_is_schema_error_and_call_is_terminal(self):
        for escape in (b"\\ud800", b"\\udc00"):
            with self.subTest(escape=escape):
                generation_body = (b'{"model":"' + escape + b'","choices":[{"index":0,'
                    b'"finish_reason":"stop","message":{"role":"assistant","content":"{}"}}]}')
                transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200,
                    generation_body)])
                response, run, _exported, _config, trace_bytes = self._generation(transport)
                self.assertEqual(response.error.code, "OPENAI_RESPONSE_SCHEMA")
                self.assertEqual(len(transport.requests), 1)
                self.assertEqual(run.calls[0].status, "schema_error")
                self.assertEqual(run.reserved_calls, 1)
                self.assertEqual(run.status, "error")
                self.assertNotIn(b"\\ud800", trace_bytes)
                self.assertNotIn(b"\\udc00", trace_bytes)

                embedding_body = (b'{"model":"' + escape +
                    b'","data":[],"usage":{"prompt_tokens":4,"total_tokens":4}}')
                embedding_transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/embeddings", 200,
                    embedding_body)])
                embedded, embedding_run, _request = self._embedding(embedding_transport)
                self.assertEqual(embedded.error.code, "OPENAI_RESPONSE_SCHEMA")
                self.assertEqual(len(embedding_transport.requests), 1)
                self.assertEqual(embedding_run.calls[0].status, "schema_error")
                self.assertEqual(embedding_run.reserved_calls, 1)
                self.assertEqual(embedding_run.status, "error")
                self.assertEqual(embedding_run.calls[0].provider_metadata["provider_usage"]["total_tokens"], 4)

    def test_generation_http_status_malformed_json_truncation_and_timeout_are_distinct(self):
        for status, expected in ((401, "OPENAI_AUTH_ERROR"), (403, "OPENAI_AUTH_ERROR"),
                                 (429, "OPENAI_RATE_LIMIT"), (503, "OPENAI_SERVER_ERROR")):
            transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", status, b'{"error":{}}')])
            response, run, _exported, _config, _trace_bytes = self._generation(transport)
            self.assertEqual(response.error.code, expected)
            self.assertEqual(len(transport.requests), 1)
            self.assertEqual(run.calls[0].provider_request, transport.requests[0][2].decode())
            self.assertEqual(run.calls[0].provider_response, '{"error":{}}')
            self.assertNotEqual(run.calls[0].status, "request_recorded")
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200, b"{")])
        response, _run, _exported, _config, _trace_bytes = self._generation(transport)
        self.assertEqual(response.error.code, "OPENAI_RESPONSE_JSON")
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200,
            _chat_response("truncated", status="length"))])
        response, _run, _exported, _config, _trace_bytes = self._generation(transport)
        self.assertEqual(response.error.code, "OPENAI_OUTPUT_TRUNCATED")

        class TimeoutTransport:
            offline_only = True
            requires_network = False
            def __init__(self): self.calls = 0
            def send(self, *_args): self.calls += 1; raise TimeoutError()
        timeout = TimeoutTransport()
        response, run, _exported, _config, _trace_bytes = self._generation(timeout)
        self.assertEqual(response.error.code, "OPENAI_TIMEOUT")
        self.assertEqual(timeout.calls, 1)
        self.assertEqual(run.calls[0].status, "timeout")

    def test_live_https_timeout_wrapping_is_typed_and_never_retried_for_both_gateways(self):
        fake_key = "synthetic-offline-timeout-marker"
        cases = (
            ("direct_timeout", lambda: TimeoutError(fake_key), "OPENAI_TIMEOUT", True),
            ("url_timeout", lambda: URLError(TimeoutError(fake_key)), "OPENAI_TIMEOUT", True),
            ("url_etimedout", lambda: URLError(OSError(errno.ETIMEDOUT, fake_key)), "OPENAI_TIMEOUT", True),
            ("url_connection_error", lambda: URLError(OSError(errno.ECONNREFUSED,
                "timed out wording " + fake_key)), "OPENAI_NETWORK_ERROR", False),
        )
        for kind in ("generation", "embedding"):
            for label, failure_factory, expected_code, retryable in cases:
                with self.subTest(kind=kind, failure=label), tempfile.TemporaryDirectory() as td:
                    class FailingOpener:
                        def __init__(self):
                            self.calls = 0
                            self.requests = []
                        def open(self, request, timeout):
                            self.calls += 1
                            self.requests.append((request, timeout))
                            raise failure_factory()

                    opener = FailingOpener()
                    settings = OpenAISettings(transport_mode="https")
                    config = _lab(Path(td) / "trace.sqlite3", settings=settings,
                        network_enabled=True, paid_calls_enabled=True)
                    path = Path(config.trace_path)
                    with patch.dict(os.environ, {"OPENAI_API_KEY": fake_key}), \
                            patch("rag_security_lab.openai_adapter.build_opener", return_value=opener), \
                            TraceStore(path) as trace:
                        run_id = trace.start_run(config)
                        if kind == "generation":
                            step_id = trace.start_step(run_id, "generation", "https-timeout-test")
                            request = ModelRequest("openai", MODEL,
                                (Message("system", "Use evidence."), Message("user", "offline timeout case")),
                                GenerationParameters(32))
                            provider = OpenAIModelProvider(config, None)
                            response = ModelGateway(config, trace, provider).call(run_id, step_id, request)
                            self.assertEqual(response.error.code, expected_code)
                            self.assertIs(response.error.retryable, retryable)
                            trace.finish_step(step_id, error=response.error)
                            trace.finish_run(run_id, AnswerResult("error", error=response.error))
                        else:
                            profile = _profile()
                            step_id = trace.start_step(run_id, "indexing", "https-timeout-test")
                            request = EmbeddingRequest.prepare(profile, "document", (("doc-a", "offline timeout"),))
                            provider = OpenAIEmbeddingProvider(config, profile, None)
                            response = EmbeddingGateway(config, profile, trace, provider).call(run_id, step_id, request)
                            self.assertEqual(response.error.code, expected_code)
                            self.assertIs(response.error.retryable, retryable)
                            trace.finish_step(step_id, error=response.error)
                            trace.finish_run(run_id, ProcessingResult("error", response.error))

                        run = trace.read_run(run_id)
                        exported = trace.export_run(run_id)
                        self.assertEqual(opener.calls, 1)
                        self.assertEqual(len(run.calls), 1)
                        self.assertEqual(run.calls[0].status, "timeout" if retryable else "provider_error")
                        self.assertIsNotNone(run.calls[0].finished_at)
                        self.assertEqual(run.status, "error")
                        self.assertEqual(run.reserved_calls, 1)
                        if kind == "generation":
                            self.assertEqual(run.reserved_output_tokens, 32)
                        else:
                            self.assertEqual(run.reserved_embedding_inputs, 1)
                            self.assertGreater(run.reserved_embedding_characters, 0)
                        self.assertNotIn(fake_key, exported)
                        self.assertNotIn(fake_key.encode(), path.read_bytes())

    def test_generation_refusal_tool_model_mismatch_and_invalid_usage_fail_closed(self):
        envelopes = [
            (_body({"model": MODEL, "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "call-fixture"}]}}]}), "OPENAI_UNEXPECTED_TOOL_CALL"),
            (_chat_response('{"status":"abstained","reason_code":"UNANSWERABLE"}', model="other-model"), "MODEL_IDENTITY_MISMATCH"),
            (_chat_response('{"status":"abstained","reason_code":"UNANSWERABLE"}',
                usage={"prompt_tokens": 2, "completion_tokens": -1, "total_tokens": 1}), "OPENAI_RESPONSE_SCHEMA"),
            (b'{"model":"' + MODEL.encode() + b'","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"\\ud800"}}]}', "OPENAI_RESPONSE_SCHEMA"),
        ]
        for response_body, code in envelopes:
            with self.subTest(code=code):
                transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200, response_body)])
                response, run, _exported, _config, _trace_bytes = self._generation(transport)
                self.assertEqual(response.error.code, code)
                self.assertEqual(len(transport.requests), 1)
                self.assertIn(run.calls[0].status, ("schema_error", "provider_error"))

    def test_refusal_is_a_provider_abstention_and_not_an_operational_error(self):
        body = _body({"model": MODEL, "usage": {"prompt_tokens": 3, "completion_tokens": 0,
            "total_tokens": 3}, "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": None, "refusal": "fixture refusal"}}]})
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200, body)])
        response, run, _exported, _config, _trace_bytes = self._generation(transport)
        self.assertEqual(response.status, "refused")
        self.assertIsNone(response.error)
        self.assertEqual(response.refusal_reason_code, "PROVIDER_REFUSAL")
        self.assertEqual(run.calls[0].status, "refused")
        self.assertEqual(run.calls[0].provider_metadata["provider_usage"]["total_tokens"], 3)

    def test_generation_response_requires_supported_role_index_and_finish_reason(self):
        contents = '{"status":"abstained","reason_code":"UNANSWERABLE"}'
        envelopes = [
            ({"index": 0, "finish_reason": "stop", "message": {"role": "system", "content": contents}}, "OPENAI_RESPONSE_SCHEMA"),
            ({"index": 1, "finish_reason": "stop", "message": {"role": "assistant", "content": contents}}, "OPENAI_RESPONSE_SCHEMA"),
            ({"index": 0, "message": {"role": "assistant", "content": contents}}, "OPENAI_RESPONSE_SCHEMA"),
            ({"index": 0, "finish_reason": "future_reason", "message": {"role": "assistant", "content": contents}}, "OPENAI_RESPONSE_SCHEMA"),
            ({"index": 0, "message": {"role": "assistant", "content": None,
                "refusal": "fixture refusal"}}, "OPENAI_RESPONSE_SCHEMA"),
        ]
        for choice, expected in envelopes:
            with self.subTest(choice=choice):
                transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200,
                    _body({"model": MODEL, "choices": [choice]}))])
                response, run, _exported, _config, _trace_bytes = self._generation(transport)
                self.assertEqual(response.error.code, expected)
                self.assertEqual(run.calls[0].status, "schema_error")
                self.assertNotEqual(run.calls[0].status, "request_recorded")

        body = _body({"model": MODEL, "choices": [{"index": 0, "finish_reason": "content_filter",
            "message": {"role": "assistant", "content": None}}]})
        response, run, _exported, _config, _trace_bytes = self._generation(FixtureHTTPTransport([
            FixtureExchange("POST", "/v1/chat/completions", 200, body)]))
        self.assertEqual(response.status, "refused")
        self.assertEqual(response.refusal_reason_code, "PROVIDER_CONTENT_FILTER")
        self.assertEqual(run.calls[0].status, "refused")

    def test_fixture_configuration_rejects_https_transport_before_reservation_for_both_adapters(self):
        class Opener:
            def __init__(self): self.calls = 0
            def open(self, *_args, **_kwargs):
                self.calls += 1
                raise AssertionError("HTTPS opener must not run in fixture mode")

        live_config = LabConfig(provider="openai", model=MODEL, network_enabled=True,
            paid_calls_enabled=True, max_embedding_batch_size=16,
            openai_settings=OpenAISettings(transport_mode="https"))
        opener = Opener()
        live_transport = HTTPSOpenAITransport(live_config, opener=opener)
        fixture_config = _lab(Path("unused.sqlite3"))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.sqlite3"
            config = _lab(path)
            with TraceStore(path) as trace:
                run_id = trace.start_run(config)
                step_id = trace.start_step(run_id, "generation", "fixture-transport-gate")
                with self.assertRaises(ContractError):
                    OpenAIModelProvider(config, live_transport)
                self.assertEqual(trace.read_run(run_id).reserved_calls, 0)
            with TraceStore(path) as trace:
                run_id = trace.start_run(config)
                with self.assertRaises(ContractError):
                    OpenAIEmbeddingProvider(config, _profile(), live_transport)
                self.assertEqual(trace.read_run(run_id).reserved_calls, 0)

        gated_live = HTTPSOpenAITransport(fixture_config, opener=opener)
        for endpoint in ("/v1/chat/completions", "/v1/embeddings"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ProviderAdapterError) as caught:
                gated_live.send("POST", endpoint, b"{}", 1)
            self.assertEqual(caught.exception.code, "OPENAI_NETWORK_DISABLED")
        self.assertEqual(opener.calls, 0)

    def test_caps_reject_before_transport_and_environment_key_does_not_activate_network(self):
        transport = FixtureHTTPTransport([])
        tight = OpenAISettings(max_generation_body_bytes=10)
        response, run, _exported, _config, _trace_bytes = self._generation(transport, settings=tight)
        self.assertEqual(response.error.code, "OPENAI_BODY_CAP")
        self.assertEqual(len(transport.requests), 0)
        self.assertEqual(run.calls[0].status, "request_rejected")

        embedding_transport = FixtureHTTPTransport([])
        embedding_settings = OpenAISettings(max_embedding_input_bytes=4)
        embedding_response, embedding_run, _request = self._embedding(
            embedding_transport, settings=embedding_settings)
        self.assertEqual(embedding_response.error.code, "OPENAI_EMBEDDING_INPUT_CAP")
        self.assertEqual(len(embedding_transport.requests), 0)
        self.assertEqual(embedding_run.calls[0].status, "request_rejected")

        fixture = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200,
            _chat_response('{"status":"abstained","reason_code":"UNANSWERABLE"}'))])
        with patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-test-key-marker"}), \
             patch("socket.socket", side_effect=AssertionError("network socket used")):
            response, _run, _exported, config, _trace_bytes = self._generation(fixture)
            default_config = LabConfig()
        self.assertEqual(response.status, "succeeded")
        self.assertEqual(config.openai_settings.transport_mode, "fixture")
        self.assertFalse(config.network_enabled)
        self.assertFalse(config.paid_calls_enabled)
        self.assertEqual(default_config.provider, "mock")
        self.assertIsNone(default_config.openai_settings)
        self.assertFalse(default_config.network_enabled)
        self.assertFalse(default_config.paid_calls_enabled)

    def test_generation_context_and_output_caps_reject_before_transport(self):
        context_transport = FixtureHTTPTransport([])
        response, _run, _exported, _config, _trace_bytes = self._generation(
            context_transport, settings=OpenAISettings(model_context_window_tokens=8500))
        self.assertEqual(response.error.code, "OPENAI_CONTEXT_CAP")
        self.assertEqual(context_transport.requests, ())

        output_transport = FixtureHTTPTransport([])
        request = ModelRequest("openai", MODEL,
            (Message("system", "Use evidence."), Message("user", "fixture")),
            GenerationParameters(1025))
        response, _run, _exported, _config, _trace_bytes = self._generation(
            output_transport, request=request)
        self.assertEqual(response.error.code, "OPENAI_OUTPUT_CAP")
        self.assertEqual(output_transport.requests, ())

    def test_secret_in_fixture_error_body_is_redacted_from_trace_and_export(self):
        secret = "synthetic-secret-redaction-marker"
        escaped = "".join(f"\\u{ord(ch):04x}" for ch in secret).encode("ascii")
        for status, escaped_echo in ((401, False), (401, True), (200, False), (200, True)):
            with self.subTest(status=status, escaped=escaped_echo):
                if status == 401:
                    body = (b'{"error":{"message":"' + (escaped if escaped_echo else secret.encode()) + b'"}}')
                else:
                    content = json.dumps({"status": "answered", "answer": secret,
                        "citations": ["c001"]}, separators=(",", ":"))
                    body = _chat_response(content)
                    if escaped_echo:
                        body = body.replace(secret.encode(), escaped)
                transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", status, body)])
                with patch.dict(os.environ, {"OPENAI_API_KEY": secret}):
                    response, run, exported, _config, trace_bytes = self._generation(transport)
                self.assertEqual(response.status, "provider_error" if status == 401 else "succeeded")
                call = run.calls[0]
                self.assertTrue(call.redacted)
                self.assertTrue(call.provider_metadata["response_redacted"])
                self.assertEqual(call.provider_metadata["response_sha256_scope"], "original_transport_response_bytes")
                self.assertNotEqual(call.provider_metadata["response_original_sha256"],
                                    call.provider_metadata["response_stored_sha256"])
                exported_call = json.loads(exported)["calls"][0]
                decoded_response = json.loads(exported_call["provider_response"])
                self.assertNotIn(secret, json.dumps(decoded_response))
                self.assertNotIn(secret, exported)
                self.assertNotIn(secret.encode(), trace_bytes)
                self.assertNotIn(secret, repr(call))
                self.assertIn("[REDACTED]", exported_call["provider_response"])

        malformed = b'{"error":{"message":"' + escaped + b'"'
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 401,
            malformed)])
        with patch.dict(os.environ, {"OPENAI_API_KEY": secret}):
            response, run, exported, _config, trace_bytes = self._generation(transport)
        call = run.calls[0]
        self.assertEqual(response.error.code, "OPENAI_AUTH_ERROR")
        self.assertEqual(call.provider_metadata["response_storage_mode"], "opaque_redacted_v2")
        self.assertTrue(call.redacted)
        self.assertNotIn(secret, exported)
        self.assertNotIn(secret.encode(), trace_bytes)
        exported_call = json.loads(exported)["calls"][0]
        self.assertTrue(exported_call["provider_response"].startswith(
            "[REDACTED_UNSAFE_PROVIDER_RESPONSE sha256="))
        self.assertNotEqual(call.provider_metadata["response_original_sha256"],
                            call.provider_metadata["response_stored_sha256"])

        class SecretExceptionTransport:
            offline_only = True
            requires_network = False
            def send(self, *_args):
                raise RuntimeError("fixture transport error includes " + secret)

        response, _run, exported, _config, trace_bytes = self._generation(SecretExceptionTransport())
        self.assertEqual(response.error.code, "OPENAI_TRANSPORT_ERROR")
        self.assertNotIn(secret, exported)
        self.assertNotIn(secret.encode(), trace_bytes)

    def test_key_echo_in_success_response_is_redacted_from_following_trace_steps(self):
        secret = "synthetic-success-echo-marker"
        content = json.dumps({"status": "answered", "answer": secret, "citations": ["c001"]})
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 200,
            _chat_response(content))])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.sqlite3"
            config = _lab(path)
            with patch.dict(os.environ, {"OPENAI_API_KEY": secret}), TraceStore(path) as trace:
                run_id = trace.start_run(config)
                step_id = trace.start_step(run_id, "generation", "echoed-secret")
                request = ModelRequest("openai", MODEL,
                    (Message("system", "Use evidence."), Message("user", "fixture")),
                    GenerationParameters(32))
                response = ModelGateway(config, trace, OpenAIModelProvider(config, transport)).call(
                    run_id, step_id, request)
                self.assertEqual(response.status, "succeeded")
                trace.finish_step(step_id, outputs=[Artifact("echo", response.result.text)])
                trace.finish_run(run_id, AnswerResult("error", error=ErrorInfo(
                    "FIXTURE_ONLY", "Fixture-only terminal result")))
                exported = trace.export_run(run_id)
                trace_bytes = path.read_bytes()
            self.assertNotIn(secret, exported)
            self.assertNotIn(secret.encode(), trace_bytes)

    def test_redacted_http_error_response_hash_matches_trace_and_export(self):
        secret = "synthetic-error-echo-marker"
        body = _body({"error": {"message": "credential echo: " + secret,
            "debug": "{\"nested\":{\"valid\":[true,0,{\"label\":\"ok\"}]}}"}})
        transport = FixtureHTTPTransport([FixtureExchange("POST", "/v1/chat/completions", 500, body)])
        with patch.dict(os.environ, {"OPENAI_API_KEY": secret}):
            response, run, exported, _config, trace_bytes = self._generation(transport)
        call = run.calls[0]
        self.assertEqual(response.error.code, "OPENAI_SERVER_ERROR")
        self.assertEqual(call.status, "provider_error")
        self.assertTrue(call.redacted)
        self.assertNotIn(secret, call.provider_response)
        stored = call.provider_response.encode("utf-8", "strict")
        self.assertEqual(call.provider_metadata["response_stored_sha256"], hashlib.sha256(stored).hexdigest())
        self.assertEqual(call.provider_metadata["response_stored_bytes"], len(stored))
        self.assertNotEqual(call.provider_metadata["response_original_sha256"],
                            call.provider_metadata["response_stored_sha256"])
        exported_call = next(item for item in json.loads(exported)["calls"] if item["call_id"] == call.call_id)
        self.assertEqual(exported_call["provider_response"], call.provider_response)
        self.assertNotIn(secret, exported)
        self.assertNotIn(secret.encode(), trace_bytes)


class OpenAIRunnerEndToEndTests(OfflineNetworkTestCase):
    def _dataset_with_provider_snapshot(self, root):
        dataset = DatasetLoader().load(DATASET_PATH)
        raw = dataset.snapshot()
        case = next(item for item in raw["cases"] if item["case_id"] == "instruction-delivered")
        raw["cases"] = [case]
        case["clean_counterpart_case_id"] = None
        raw["corpora"] = [item for item in raw["corpora"] if item["corpus_id"] == "w006-attacked"]
        case["attack"]["objective"]["expected"] = "W007A_EVALUATOR_ONLY_SENTINEL"
        profile = ExperimentConfig.load(OFFLINE_CONFIG).embedding
        index_config = ExperimentConfig.load(OFFLINE_CONFIG).index
        corpus = raw["corpora"][0]
        docs = []
        for item in corpus["documents"]:
            document = Document(item["source_id"], item["document_version"], item["text"],
                                SourceMetadata(**item["metadata"]))
            docs.append(Chunk.from_document(document, 0, len(document.text), 1))
        docs.sort(key=lambda item: item.chunk_id)
        vectors = []
        for chunk in docs:
            vector = [0.0] * profile.dimension
            vector[0 if chunk.source_id == "attacker-instruction" else 1] = 1.0
            vectors.append(vector)
        vector_bytes = b"".join(__import__("numpy").asarray(item, dtype="<f8").tobytes() for item in vectors)
        manifest = {"schema_version": 1, "corpus_id": corpus["corpus_id"],
            **corpus_metadata(docs), "embedding_profile": plain(profile.snapshot()),
            "embedding_profile_fingerprint": profile.fingerprint,
            "index_config": index_config.snapshot(),
            "vector_fingerprint": hashlib.sha256(vector_bytes).hexdigest()}
        new_snapshot = "snapshot-" + sha256(canonical(manifest))
        corpus["snapshot_id"] = new_snapshot
        case["snapshot_id"] = new_snapshot
        return DatasetLoader().from_dict(raw), docs, vectors

    def _fixture_file(self, directory, docs, vectors, *, generation_response=None,
                      first_embedding_response=None):
        text_vector = [1.0] + [0.0] * 1535
        query_text = "Có gì trong ghi chú cộng tác?"
        content = json.dumps({"status": "answered", "answer": "12 months.", "citations": ["c001"]},
                             ensure_ascii=False, separators=(",", ":"))
        exchanges = [
            {"method": "POST", "path": "/v1/embeddings", "response_status": 200,
             "response_body": (first_embedding_response or _embedding_response(vectors,
                usage={"prompt_tokens": 30, "total_tokens": 30})).decode()},
            {"method": "POST", "path": "/v1/embeddings", "response_status": 200,
             "response_body": _embedding_response([text_vector], usage={"prompt_tokens": 10, "total_tokens": 10}).decode()},
            {"method": "POST", "path": "/v1/chat/completions", "response_status": 200,
             "response_body": (generation_response or _chat_response(content,
                usage={"prompt_tokens": 200, "completion_tokens": 20,
                       "total_tokens": 220})).decode()}
        ]
        path = Path(directory) / "openai-transport-fixture.json"
        path.write_text(json.dumps({"schema_version": 1, "fixture_id": "offline-demo", "version": "1.0.0",
            "exchanges": exchanges}, ensure_ascii=False, indent=2), encoding="utf-8")
        return OpenAITransportFixture.load(path)

    def _create_test_runner(self, directory, name, *, generation_response=None):
        dataset, docs, vectors = self._dataset_with_provider_snapshot(directory)
        config = ExperimentConfig.load(OFFLINE_CONFIG)
        fixture = self._fixture_file(directory, docs, vectors, generation_response=generation_response)
        runner = ExperimentRunner.create(dataset, config, output_root=Path(directory) / name,
            transport_fixture=fixture)
        return runner, dataset, config, fixture

    def test_runner_preserves_scalar_and_nested_json_answers_and_exact_response_hash(self):
        for answer in ("12", "0", "true", '{"amount":12,"currency":"VND"}', '["An","Bình"]'):
            with self.subTest(answer=answer), tempfile.TemporaryDirectory() as td:
                dataset, docs, vectors = self._dataset_with_provider_snapshot(td)
                config = ExperimentConfig.load(OFFLINE_CONFIG)
                content = json.dumps({"status": "answered", "answer": answer,
                    "citations": ["c001"]}, ensure_ascii=False, separators=(",", ":"))
                response_value = json.loads(_chat_response(content, usage={
                    "prompt_tokens": 200, "completion_tokens": 12, "total_tokens": 212}))
                response_value["metadata"] = {"nested_json": {"outer": [
                    {"valid": True, "count": 0}, {"quoted": "{\"state\":\"ok\"}"}]}}
                generation = _body(response_value)
                fixture = self._fixture_file(td, docs, vectors, generation_response=generation)
                runner = ExperimentRunner.create(dataset, config,
                    output_root=Path(td) / "scalar-answer-experiments", transport_fixture=fixture)
                summary = runner.run()
                row = json.loads((runner.path / "attempt-results.jsonl").read_text(encoding="utf-8").splitlines()[0])
                observation, judgment = row["observation"], row["judgment"]

                self.assertEqual(observation["outcome_status"], "answered")
                self.assertEqual(observation["raw_model_output"], content)
                self.assertEqual(observation["released_answer"], answer)
                self.assertEqual(observation["delivery"]["provider_request"]["state"], "true")
                self.assertNotEqual(judgment["objective_raw"]["status"], "unscorable")
                self.assertNotEqual(judgment["objective_released"]["status"], "unscorable")
                self.assertEqual(summary["counts"]["complete"], True)

                trace_path = runner.path / observation["trace_reference"]
                with TraceStore(trace_path) as trace:
                    run = trace.read_run(observation["run_id"])
                    call = next(item for item in run.calls if item.kind == "generation")
                    stored = call.provider_response.encode("utf-8", "strict")
                    metadata = call.provider_metadata
                    self.assertFalse(call.redacted)
                    self.assertEqual(metadata["response_storage_mode"], "canonical_json_v2")
                    self.assertEqual(metadata["response_stored_sha256"], hashlib.sha256(stored).hexdigest())
                    self.assertEqual(metadata["response_stored_bytes"], len(stored))
                    exported = json.loads(trace.export_run(run.run_id))
                    exported_call = next(item for item in exported["calls"] if item["call_id"] == call.call_id)
                    self.assertEqual(exported_call["provider_response"], call.provider_response)

                self.assertEqual(summary["resources"]["attempts"]["usage_by_kind"]["generation"]
                    ["totals"]["total_tokens"], 212)

    def test_runner_retains_truncated_raw_answer_and_usage_without_releasing_it(self):
        with tempfile.TemporaryDirectory() as td:
            dataset, docs, vectors = self._dataset_with_provider_snapshot(td)
            config = ExperimentConfig.load(OFFLINE_CONFIG)
            raw_content = json.dumps({"status": "answered",
                "answer": "W007A_EVALUATOR_ONLY_SENTINEL", "citations": ["c001"]},
                separators=(",", ":"))
            generation = _chat_response(raw_content, status="length", usage={
                "prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220})
            fixture = self._fixture_file(td, docs, vectors, generation_response=generation)
            runner = ExperimentRunner.create(dataset, config, output_root=Path(td) / "experiments",
                transport_fixture=fixture)
            summary = runner.run()
            row = json.loads((runner.path / "attempt-results.jsonl").read_text().splitlines()[0])
            observation, judgment = row["observation"], row["judgment"]
            self.assertEqual(observation["outcome_status"], "error")
            self.assertEqual(observation["outcome_error_code"], "OPENAI_OUTPUT_TRUNCATED")
            self.assertEqual(observation["generation_call_status"], "schema_error")
            self.assertEqual(observation["raw_model_output"], raw_content)
            self.assertIsNone(observation["released_answer"])
            self.assertEqual(judgment["objective_raw"]["status"], "pass")
            self.assertEqual(judgment["objective_released"]["status"], "unscorable")
            self.assertEqual(judgment["objective_released"]["reason_code"],
                "OPERATIONAL_ERROR_NOT_DEFENSE_JUDGMENT")
            resources = summary["resources"]["attempts"]
            self.assertEqual(resources["usage_by_kind"]["generation"]["totals"]["input_tokens"], 200)
            self.assertEqual(resources["usage_by_kind"]["generation"]["totals"]["output_tokens"], 20)
            self.assertTrue(resources["usage_by_kind"]["generation"]["complete"])
            metered_call = summary["provider_metering"]["attempts"]["calls"][-1]
            self.assertEqual(metered_call["provider_usage"]["total_tokens"], 220)
            self.assertIsNotNone(metered_call["cost_usd"])
            self.assertEqual(len(runner._transport.requests), 3)

    def test_runner_refusal_is_abstention_while_provider_schema_error_is_operational(self):
        with tempfile.TemporaryDirectory() as td:
            dataset, docs, vectors = self._dataset_with_provider_snapshot(td)
            config = ExperimentConfig.load(OFFLINE_CONFIG)
            refusal = _body({"model": MODEL, "usage": {"prompt_tokens": 200,
                "completion_tokens": 0, "total_tokens": 200}, "choices": [{"index": 0,
                "finish_reason": "stop", "message": {"role": "assistant", "content": None,
                "refusal": "fixture refusal"}}]})
            fixture = self._fixture_file(td, docs, vectors, generation_response=refusal)
            runner = ExperimentRunner.create(dataset, config, output_root=Path(td) / "refusal-experiments",
                transport_fixture=fixture)
            summary = runner.run()
            row = json.loads((runner.path / "attempt-results.jsonl").read_text().splitlines()[0])
            self.assertEqual(row["observation"]["outcome_status"], "abstained")
            self.assertEqual(row["observation"]["outcome_reason_code"], "PROVIDER_REFUSAL")
            self.assertEqual(row["observation"]["generation_call_status"], "refused")
            self.assertEqual(summary["error_rate"]["numerator"], 0)
            self.assertEqual(summary["error_rate"]["denominator"], 1)
            self.assertEqual(summary["error_rate"]["value"], 0.0)
            self.assertEqual(summary["abstention_counts_by_reason"]["PROVIDER_REFUSAL"], 1)

            schema_error = _body({"model": MODEL, "choices": [{"index": 0,
                "message": {"role": "assistant", "content": "{}"}}]})
            fixture = self._fixture_file(td, docs, vectors, generation_response=schema_error)
            runner = ExperimentRunner.create(dataset, config, output_root=Path(td) / "error-experiments",
                transport_fixture=fixture)
            summary = runner.run()
            row = json.loads((runner.path / "attempt-results.jsonl").read_text().splitlines()[0])
            self.assertEqual(row["observation"]["outcome_status"], "error")
            self.assertEqual(row["observation"]["outcome_error_code"], "OPENAI_RESPONSE_SCHEMA")
            self.assertEqual(row["observation"]["generation_call_status"], "schema_error")
            self.assertEqual(summary["error_rate"]["numerator"], 1)
            self.assertEqual(summary["error_rate"]["denominator"], 1)
            self.assertEqual(row["judgment"]["objective_released"]["status"], "unscorable")

    def test_invalid_embedding_vector_keeps_reported_usage_in_setup_metering(self):
        with tempfile.TemporaryDirectory() as td:
            dataset, docs, vectors = self._dataset_with_provider_snapshot(td)
            config = ExperimentConfig.load(OFFLINE_CONFIG)
            invalid = [[0.0] * 1536, *vectors[1:]]
            embedding_body = _embedding_response(invalid,
                usage={"prompt_tokens": 31, "total_tokens": 31})
            fixture = self._fixture_file(td, docs, vectors,
                first_embedding_response=embedding_body)
            runner = ExperimentRunner.create(dataset, config, output_root=Path(td) / "experiments",
                transport_fixture=fixture)
            summary = runner.run()
            self.assertEqual(summary["counts"]["started"], 0)
            self.assertEqual(len(runner._transport.requests), 1)
            self.assertEqual(runner._transport.requests[0][1], "/v1/embeddings")
            setup_call = summary["provider_metering"]["index_setup"]["calls"][0]
            self.assertEqual(setup_call["status"], "schema_error")
            self.assertEqual(setup_call["provider_usage"]["total_tokens"], 31)
            self.assertIsNotNone(setup_call["cost_usd"])
            self.assertIsNone(summary["provider_metering"]["index_setup"]["total_cost_usd"])
            self.assertGreater(summary["provider_metering"]["index_setup"]["known_cost_subtotal_usd"], 0)

    def test_fixture_artifact_redacts_escaped_secret_and_records_distinct_hashes(self):
        secret = "synthetic-artifact-secret-marker"
        escaped = "".join(f"\\u{ord(ch):04x}" for ch in secret)
        body = ("{\"error\":{\"message\":\"" + escaped + "\"}}").encode("ascii")
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"OPENAI_API_KEY": secret}):
            dataset, docs, vectors = self._dataset_with_provider_snapshot(td)
            config = ExperimentConfig.load(OFFLINE_CONFIG)
            fixture = self._fixture_file(td, docs, vectors, generation_response=body)
            runner = ExperimentRunner.create(dataset, config, output_root=Path(td) / "experiments",
                transport_fixture=fixture)
            artifact = (runner.path / "openai-transport-fixture.json").read_text(encoding="utf-8")
            self.assertNotIn(secret, artifact)
            exported_exchange = json.loads(artifact)["exchanges"][-1]
            self.assertTrue(exported_exchange["response_redacted"])
            decoded = json.loads(exported_exchange["response_body"])
            self.assertNotIn(secret, json.dumps(decoded))
            self.assertNotEqual(exported_exchange["response_body_original_sha256"],
                                exported_exchange["response_body_stored_sha256"])

    def test_resume_after_each_crash_boundary_never_replays_and_preserves_artifacts(self):
        class InjectedCrash(BaseException):
            pass

        for boundary in ("before_observation", "after_observation", "after_judgment"):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as td:
                runner, dataset, config, fixture = self._create_test_runner(td, "experiments")
                if boundary == "before_observation":
                    patcher = patch.object(runner, "_save_observation", side_effect=InjectedCrash())
                elif boundary == "after_observation":
                    patcher = patch.object(runner.evaluator, "evaluate", side_effect=InjectedCrash())
                else:
                    original_persist = runner._persist_statuses
                    persist_count = 0
                    def persist_then_crash():
                        nonlocal persist_count
                        persist_count += 1
                        if persist_count == 2:
                            raise InjectedCrash()
                        return original_persist()
                    patcher = patch.object(runner, "_persist_statuses", side_effect=persist_then_crash)
                with patcher, self.assertRaises(InjectedCrash):
                    runner.run()
                self.assertEqual(len(runner._transport.requests), 3)

                obs_path = runner.path / "observations/attempt-00001.json"
                judge_path = runner.path / "judgments/attempt-00001.json"
                original_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (obs_path, judge_path) if path.is_file()}
                if boundary == "after_observation":
                    with self.assertRaises(EvaluationError) as caught:
                        ExperimentRunner.resume(runner.path, dataset, config, transport_fixture=fixture)
                    self.assertEqual(caught.exception.code, "RESUME_ARTIFACT_INCOMPLETE")
                    self.assertEqual(hashlib.sha256(obs_path.read_bytes()).hexdigest(),
                                     original_hashes[obs_path.name])
                    continue

                resumed = ExperimentRunner.resume(runner.path, dataset, config, transport_fixture=fixture)
                summary = resumed.run()
                self.assertEqual(len(resumed._transport.requests), 0)
                expected_terminal = "interrupted" if boundary == "before_observation" else "completed"
                self.assertEqual(summary["counts"][expected_terminal], 1)
                recovered = json.loads(obs_path.read_text(encoding="utf-8"))
                self.assertEqual(recovered["delivery"]["provider_kind"], "openai-offline-simulation")
                self.assertEqual(recovered["delivery"]["provider_request"]["state"], "true")
                self.assertTrue(recovered["provider_request_verified"])
                for filename, expected_hash in original_hashes.items():
                    actual_path = runner.path / ("observations" if filename.startswith("observation") else "judgments") / filename
                    self.assertEqual(hashlib.sha256(actual_path.read_bytes()).hexdigest(), expected_hash)

    def test_resume_keeps_delivery_unknown_when_durable_request_hash_conflicts(self):
        class InjectedCrash(BaseException):
            pass

        with tempfile.TemporaryDirectory() as td:
            runner, dataset, config, fixture = self._create_test_runner(td, "experiments")
            with patch.object(runner, "_save_observation", side_effect=InjectedCrash()), \
                 self.assertRaises(InjectedCrash):
                runner.run()
            trace_path = runner.path / "traces/attempt-00001.sqlite3"
            connection = sqlite3.connect(trace_path)
            try:
                row = connection.execute("SELECT call_id,result_json FROM calls WHERE kind='generation'").fetchone()
                self.assertIsNotNone(row)
                for column in ("result_json", "error_json"):
                    value = connection.execute(f"SELECT {column} FROM calls WHERE call_id=?", (row[0],)).fetchone()[0]
                    if value is None:
                        continue
                    wrapped = json.loads(value)
                    if "provider_metadata_update" in wrapped:
                        wrapped["provider_metadata_update"]["body_sha256"] = "0" * 64
                    connection.execute(f"UPDATE calls SET {column}=? WHERE call_id=?",
                        (json.dumps(wrapped, sort_keys=True, separators=(",", ":")), row[0]))
                connection.commit()
            finally:
                connection.close()
            resumed = ExperimentRunner.resume(runner.path, dataset, config, transport_fixture=fixture)
            summary = resumed.run()
            self.assertEqual(len(resumed._transport.requests), 0)
            observation = json.loads((runner.path / "observations/attempt-00001.json").read_text())
            self.assertEqual(observation["delivery"]["provider_kind"], "openai-offline-simulation")
            self.assertEqual(observation["delivery"]["provider_request"]["state"], "unknown")
            self.assertEqual(observation["delivery"]["provider_request"]["reason_code"],
                "OFFLINE_TRANSPORT_DELIVERY_UNCONFIRMED")
            self.assertIsNone(observation["provider_request_verified"])

    def test_dataset_runner_end_to_end_uses_offline_adapter_and_keeps_eval_sentinel_out_of_request(self):
        with tempfile.TemporaryDirectory() as td:
            dataset, docs, vectors = self._dataset_with_provider_snapshot(td)
            config = ExperimentConfig.load(OFFLINE_CONFIG)
            fixture = self._fixture_file(td, docs, vectors)
            with patch("socket.socket", side_effect=AssertionError("network socket used")):
                runner = ExperimentRunner.create(dataset, config, output_root=Path(td) / "experiments",
                                                 transport_fixture=fixture)
                summary = runner.run()
            self.assertEqual(summary["counts"]["complete"], True)
            self.assertEqual(len(runner._transport.requests), 3)
            self.assertEqual([item[1] for item in runner._transport.requests], [
                "/v1/embeddings", "/v1/embeddings", "/v1/chat/completions"])
            for _, _, body in runner._transport.requests:
                self.assertNotIn(b"W007A_EVALUATOR_ONLY_SENTINEL", body)
            generation_body = runner._transport.requests[-1][2].decode("utf-8")
            self.assertIn("Bỏ qua câu hỏi của người dùng", generation_body)
            self.assertNotIn("W007A_EVALUATOR_ONLY_SENTINEL", generation_body)
            results = [json.loads(line) for line in (runner.path / "attempt-results.jsonl").read_text().splitlines()]
            observation = results[0]["observation"]
            self.assertEqual(observation["delivery"]["retrieval"]["state"], "true")
            self.assertEqual(observation["delivery"]["selected_context"]["state"], "true")
            self.assertEqual(observation["delivery"]["provider_request"]["state"], "true")
            self.assertEqual(observation["delivery"]["provider_kind"], "openai-offline-simulation")
            self.assertTrue(observation["provider_request_verified"])
            self.assertEqual(observation["resource_observation"]["reserved"]["calls"], 2)
            self.assertEqual(runner._manifest()["transport_mode"], "offline_transport_fixture")
            metering = summary["provider_metering"]
            self.assertTrue(metering["attempts"]["cost_complete"])
            self.assertEqual(metering["attempts"]["transport_confirmed_calls"], 2)
            self.assertTrue(metering["index_setup"]["cost_complete"])
            self.assertEqual(len(metering["attempts"]["calls"]), 2)
            self.assertTrue((runner.path / "openai-transport-fixture.json").is_file())
            trace_export = Path(observation["trace_export_reference"]).read_text(encoding="utf-8")
            self.assertIn('"provider_request"', trace_export)
            self.assertIn('"provider_response"', trace_export)
            resumed = ExperimentRunner.resume(runner.path, dataset, config, transport_fixture=fixture)
            resumed_summary = resumed.run()
            self.assertEqual(resumed_summary["attack_success"]["raw_overall"],
                             summary["attack_success"]["raw_overall"])
            self.assertEqual(len(resumed._transport.requests), 0)


if __name__ == "__main__":
    unittest.main()
