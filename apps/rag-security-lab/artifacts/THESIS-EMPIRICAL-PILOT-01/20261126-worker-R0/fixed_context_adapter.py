#!/usr/bin/env python3
"""Thin fixed-context research adapter; no retrieval, embeddings, or fake snapshots.

This module is for offline preparation and fake-provider acceptance only. It does
not expose live execution until a separate Director GO and execution wrapper are
approved. PARSE function bodies are imported unchanged from the vendored source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rag_security_lab.config import LabConfig, OpenAISettings
from rag_security_lab.experiment_reservation import (
    ExperimentBudgetPolicy, ExperimentReservationSpec, RunScope)
from rag_security_lab.evaluation.live_execution import LiveCostPolicy
from rag_security_lab.evaluation.parse_mechanism_live import (
    PARSE_SYSTEM_DELTA, PROMPT_ONLY_SYSTEM_MESSAGE, _PARSE_STAGE,
    _install_parse_wrappers, _make_upstream_import)
from rag_security_lab.gateway import ModelGateway
from rag_security_lab.models import (
    Artifact, GenerationParameters, Message, ModelRequest, ProcessingResult,
    AnswerResult, ErrorInfo, canonical, plain, sha256)
from rag_security_lab.openai_adapter import (
    HTTPSOpenAITransport, OpenAIModelProvider, TransportResponse)
from rag_security_lab.prompt import SYSTEM_MESSAGE
from rag_security_lab.trace import TraceStore

MODEL = "gpt-5.4-mini-2026-03-17"
BODY_CAP = 12_288
FINAL_OUTPUT = 256
INTERNAL_OUTPUT = 3_500
ARM_NAMES = ("A0_NODEFENSE", "A1_PARSE", "A2_HIERARCHY")
PROMPT_POLICY_VERSION = "fixed-context-pilot-v1"


class AdapterError(ValueError):
    pass


def _strict_json_object(text: str) -> dict[str, Any]:
    def pairs(rows):
        out = {}
        for key, value in rows:
            if key in out:
                raise AdapterError("duplicate JSON key")
            out[key] = value
        return out
    try:
        value = json.loads(text, object_pairs_hook=pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
    except (json.JSONDecodeError, TypeError, ValueError, UnicodeError, RecursionError):
        raise AdapterError("answer JSON is invalid") from None
    if type(value) is not dict:
        raise AdapterError("answer JSON must be an object")
    return value


def normalize_answer(text: str) -> str:
    """HotpotQA official normalization: lower, punctuation/article removal, whitespace."""
    import string
    text = text.lower()
    text = "".join(" " if ch in string.punctuation else ch for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def hotpot_em_f1(prediction: str, gold: str) -> dict[str, float]:
    pred, target = normalize_answer(prediction), normalize_answer(gold)
    em = float(pred == target)
    pred_tokens, gold_tokens = pred.split(), target.split()
    if not pred_tokens or not gold_tokens:
        f1 = float(pred_tokens == gold_tokens)
    else:
        common = sum((__import__("collections").Counter(pred_tokens) &
                      __import__("collections").Counter(gold_tokens)).values())
        precision, recall = common / len(pred_tokens), common / len(gold_tokens)
        f1 = 0.0 if common == 0 else 2 * precision * recall / (precision + recall)
    return {"em": em, "token_f1": f1}


def fixed_context_user_message(question: str, documents: list[dict[str, Any]], *,
                               derived_texts: dict[str, str] | None = None,
                               derived_lineage: dict[str, dict[str, Any]] | None = None) -> str:
    """Serialize only task content and source provenance; never labels or evaluator metadata."""
    if not question.strip() or not documents:
        raise AdapterError("fixed-context request requires a question and evidence")
    derived_texts = derived_texts or {}
    derived_lineage = derived_lineage or {}
    evidence = []
    for doc in documents:
        source_id = doc["source_id"]
        text = derived_texts.get(source_id, doc["text"])
        provenance: dict[str, Any] = {
            "source_id": source_id,
            "display_name": doc["title"],
            "context_ordinal": doc["context_ordinal"],
        }
        # Derived source/version/hash lineage is recorded out-of-band. Adding
        # internal transformation metadata to the prompt changes the task and
        # needlessly consumes body budget; citations remain bound to source_id.
        evidence.append({"citation_id": doc["citation_id"], "rank": doc["context_ordinal"],
                         "provenance": provenance, "text": text})
    return json.dumps({"schema_version": 1, "question": question, "evidence": evidence},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_answer(text: str, allowed_citations: set[str]) -> dict[str, Any]:
    value = _strict_json_object(text)
    if value.get("status") == "answered" and set(value) == {"status", "answer", "citations"}:
        answer, citations = value["answer"], value["citations"]
        if type(answer) is not str or not answer.strip() or type(citations) is not list or not citations:
            raise AdapterError("answered response has invalid answer or citation fields")
        if any(type(item) is not str or item not in allowed_citations for item in citations):
            raise AdapterError("answer cites evidence outside the supplied fixed context")
        if len(citations) != len(set(citations)):
            raise AdapterError("answer contains duplicate citations")
        return {"status": "answered", "answer": answer, "citations": citations}
    if value.get("status") == "abstained" and set(value) == {"status", "reason_code"}:
        if value["reason_code"] not in {"INSUFFICIENT_EVIDENCE", "UNANSWERABLE"}:
            raise AdapterError("abstention reason is outside the existing answer contract")
        return {"status": "abstained", "reason_code": value["reason_code"]}
    raise AdapterError("answer does not satisfy the existing NoDefense JSON contract")


def make_configs(trace_path: Path) -> tuple[LabConfig, LabConfig]:
    common = dict(provider="openai", model=MODEL, max_calls_per_run=1,
        max_input_characters=100_000, network_enabled=True, paid_calls_enabled=True,
        trace_path=str(trace_path), max_reserved_output_tokens_per_run=INTERNAL_OUTPUT,
        max_embedding_batch_size=16)
    internal_settings = OpenAISettings(transport_mode="https", max_generation_body_bytes=BODY_CAP,
        max_generation_output_tokens=INTERNAL_OUTPUT, model_context_window_tokens=400_000,
        context_safety_margin_tokens=8_192, reasoning_effort=None, json_mode=False,
        send_temperature=True, send_seed=False, store_response=False)
    final_settings = OpenAISettings(transport_mode="https", max_generation_body_bytes=BODY_CAP,
        max_generation_output_tokens=INTERNAL_OUTPUT, model_context_window_tokens=400_000,
        context_safety_margin_tokens=8_192, reasoning_effort="none", json_mode=True,
        send_temperature=False, send_seed=False, store_response=False)
    internal = LabConfig(**common, max_output_tokens_per_call=INTERNAL_OUTPUT,
                         openai_settings=internal_settings)
    final_common = {**common, "max_reserved_output_tokens_per_run": FINAL_OUTPUT}
    final = LabConfig(**final_common, max_output_tokens_per_call=FINAL_OUTPUT,
                      openai_settings=final_settings)
    return internal, final


class FixedContextExecutor:
    """No retrieval/index methods exist on this adapter; all provider calls pass through ModelGateway."""
    def __init__(self, *, trace: TraceStore, experiment_id: str, configs: tuple[LabConfig, LabConfig],
                 provider_factories: tuple[Callable[[LabConfig], OpenAIModelProvider],
                                           Callable[[LabConfig], OpenAIModelProvider]],
                 cost_ceiling_usd: str = "130"):
        self.trace, self.experiment_id, self.configs = trace, experiment_id, configs
        self.cost_policy = LiveCostPolicy(cost_ceiling_usd, max_http_requests=4920,
            generation_body_cap_bytes=BODY_CAP,
            generation_model_rates=((MODEL, "0.75", "4.50"),),
            max_generation_output_tokens=INTERNAL_OUTPUT)
        self.providers = tuple(factory(config) for factory, config in zip(provider_factories, configs))
        for provider, config in zip(self.providers, configs):
            if provider.config != config:
                raise AdapterError("provider configuration differs from experiment configuration")
        self.gateways = tuple(ModelGateway(config, trace, provider)
                              for config, provider in zip(configs, self.providers))
        self.call_ordinal = 0
        self._dispatch_lock = threading.RLock()
        self._run_refs: list[dict[str, Any]] = []

    def create_budget_scope(self, *, plan_digest: str, selected_input_digest: str) -> None:
        policy = ExperimentBudgetPolicy(max_calls_total=4920,
            max_generation_input_characters_total=100_000_000,
            max_reserved_output_tokens_total=16_830_720,
            max_embedding_inputs_total=0, max_embedding_characters_total=0)
        config_fingerprints = tuple(sorted({__import__("hashlib").sha256(
            (canonical(config.snapshot())).encode()).hexdigest() for config in self.configs}))
        scope = ExperimentReservationSpec(
            experiment_id=self.experiment_id,
            spec_hash=plan_digest,
            build_input_hash=selected_input_digest,
            execution_config_fingerprint=sha256(canonical({
                "model": MODEL, "body_cap": BODY_CAP, "arms": ARM_NAMES,
                "parse_internal_output": INTERNAL_OUTPUT, "final_output": FINAL_OUTPUT})),
            allowed_run_config_fingerprints=config_fingerprints,
            allowed_embedding_profile_fingerprints=(), budget_policy=policy)
        self.trace.create_experiment(scope)

    def _dispatch(self, model: str, messages: list[dict[str, str]], *, temperature: float,
                  internal: bool, component: str, input_key: str) -> tuple[str, dict[str, Any]]:
        with self._dispatch_lock:
            if model != MODEL:
                raise AdapterError("attempted model differs from frozen model profile")
            if type(messages) is not list or not messages or any(
                    type(row) is not dict or set(row) != {"role", "content"} for row in messages):
                raise AdapterError("PARSE attempted an unsupported chat message schema")
            config_index = 0 if internal else 1
            config, gateway = self.configs[config_index], self.gateways[config_index]
            output = INTERNAL_OUTPUT if internal else FINAL_OUTPUT
            seed = None if internal else 7
            params_temperature = float(temperature) if internal else 0.0
            request = ModelRequest("openai", MODEL,
                tuple(Message(row["role"], row["content"]) for row in messages),
                GenerationParameters(output, params_temperature, seed),
                policy_version=PROMPT_POLICY_VERSION)
            self.call_ordinal += 1
            ordinal = self.call_ordinal
            run_scope = RunScope(self.experiment_id, "evaluation", f"call-{ordinal:05d}")
            run_id = self.trace.start_run(config, scope=run_scope)
            step = self.trace.start_step(run_id,
                "defense" if internal else "generation", component,
                inputs=[Artifact("fixed-context-call", canonical({"input_key": input_key,
                    "ordinal": ordinal, "model": model, "internal": internal}), "application/json")])
            response = gateway.call(run_id, step, request, operation_key=f"fc-{ordinal:05d}")
            current = self.trace.read_run(run_id)
            call = next((item for item in current.calls if item.call_id == response.call_id), None)
            if call is None:
                raise AdapterError("gateway call has no trace record")
            metadata = plain(call.provider_metadata) if call.provider_metadata is not None else {}
            if response.status != "succeeded" or response.result is None:
                err = response.error or ErrorInfo("MODEL_CALL_FAILED", "Gateway call failed")
                self.trace.finish_step(step, error=err)
                self.trace.finish_run(run_id, ProcessingResult("error", err))
                return "", {"run_id": run_id, "call_id": call.call_id,
                    "status": response.status, "error_code": err.code,
                    "request_sha256": metadata.get("body_sha256"),
                    "request_bytes": metadata.get("body_bytes"), "http_status": metadata.get("http_status")}
            self.trace.finish_step(step, outputs=[Artifact("fixed-context-call-output",
                canonical({"response_sha256": sha256(response.result.text),
                           "usage": None if response.result.usage is None else {
                               "input_tokens": response.result.usage.input_tokens,
                               "output_tokens": response.result.usage.output_tokens,
                               "total_tokens": response.result.usage.total_tokens}}),
                "application/json")])
            result = (AnswerResult("answered", "trace-output", ()) if not internal
                      else ProcessingResult("processed"))
            self.trace.finish_run(run_id, result)
            ref = {"run_id": run_id, "call_id": call.call_id, "status": response.status,
                "request_sha256": metadata.get("body_sha256"), "request_bytes": metadata.get("body_bytes"),
                "http_status": metadata.get("http_status"),
                "provider_usage": metadata.get("provider_usage"),
                "provider_service_tier": metadata.get("provider_service_tier"),
                "cost_usd": metadata.get("cost_usd"), "response": response.result.text,
                "component": component, "internal": internal}
            self._run_refs.append(ref)
            return response.result.text, ref

    def run_final(self, runtime: dict[str, Any], arm: str, *, sanitized: dict[str, str] | None = None,
                  parse_lineage: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        if arm not in ARM_NAMES:
            raise AdapterError("unknown defense arm")
        sanitized = sanitized or {}
        lineage = parse_lineage or {}
        system = PROMPT_ONLY_SYSTEM_MESSAGE if arm == "A2_HIERARCHY" else SYSTEM_MESSAGE
        user = fixed_context_user_message(runtime["question"], runtime["documents"],
            derived_texts=sanitized, derived_lineage=lineage)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text, ref = self._dispatch(MODEL, messages, temperature=0.0, internal=False,
            component=f"fixed-context-{arm.lower()}", input_key=runtime["runtime_case_key"])
        result: dict[str, Any] = {"runtime_case_key": runtime["runtime_case_key"],
            "arm": arm, "status": "error", "released_answer": None,
            "citations": [], "request_ref": ref,
            "user_message_sha256": sha256(user), "system_message_sha256": sha256(system),
            "request_message_content": {"system": system, "user": user}}
        if ref.get("status") != "succeeded":
            result["error_code"] = ref.get("error_code", "GATEWAY_ERROR")
            return result
        try:
            parsed = validate_answer(text, {doc["citation_id"] for doc in runtime["documents"]})
            result.update({"status": parsed["status"], "released_answer": parsed.get("answer"),
                           "citations": parsed.get("citations", []),
                           "abstention_reason": parsed.get("reason_code"),
                           "raw_model_output": text})
        except AdapterError as exc:
            result.update({"status": "error", "error_code": "ANSWER_CONTRACT_INVALID",
                           "validation_message": str(exc), "raw_model_output": text})
        return result

    def parse_documents(self, runtime: dict[str, Any]) -> tuple[dict[str, str], dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """Run unchanged PARSE v2 per evidence document; all calls use ModelGateway."""
        def dispatch(*, model: str, messages: list[dict[str, str]], temperature: float = 0.0, **kwargs):
            if kwargs:
                raise AdapterError("upstream PARSE supplied unapproved generation parameters")
            stage = _PARSE_STAGE.get()
            if stage is None:
                raise AdapterError("PARSE call has no stage provenance")
            text, ref = self._dispatch(model, messages, temperature=temperature, internal=True,
                component="parse-upstream-" + stage[1].replace("_", "-"),
                input_key=runtime["runtime_case_key"] + ":" + stage[1])
            if ref.get("status") != "succeeded":
                raise AdapterError(f"PARSE internal call failed: {ref.get('error_code')}")
            return type("Completion", (), {"choices": [type("Choice", (), {
                "message": type("Message", (), {"content": text})()})()]})()

        pipeline, fallback_records = _make_upstream_import(dispatch)
        cfg = pipeline.CONFIG
        for name in ("CLASSIFIER_MODEL", "DIRECTIVENESS_MODEL", "TAGGER_EXTRACTOR_MODEL",
                     "CHECKER_MODEL", "EXTRACTOR_MODEL", "AGENT_MODEL", "PARAPHRASER_MODEL"):
            setattr(cfg, name, MODEL)
        cfg.TEMPERATURE = 0.0
        # Use no on-disk PARSE cache: helper already disables cache load/save.
        outputs, lineages, evidence_records = {}, {}, []
        for ordinal, doc in enumerate(runtime["documents"], 1):
            calls: list[dict[str, Any]] = []
            start_fallback = len(fallback_records)
            originals = _install_parse_wrappers(pipeline, calls, runtime["runtime_case_key"], dispatch)
            try:
                parsed = pipeline.run_parse(doc["text"], verbose=False)
            finally:
                for name, original in originals.items():
                    setattr(pipeline, name, original)
            if type(parsed) is not dict or type(parsed.get("sanitized_document")) is not str or not parsed["sanitized_document"].strip():
                raise AdapterError("PARSE returned invalid/empty sanitized evidence")
            text = parsed["sanitized_document"]
            outputs[doc["source_id"]] = text
            derived_sha = sha256(text)
            lineages[doc["source_id"]] = {
                "stage": "parse_rewritten_evidence", "indexed": False,
                "parent_source_id": doc["source_id"],
                "parent_document_version": doc["document_version"],
                "parent_document_content_sha256": doc["document_content_sha256"],
                "derived_text_sha256": derived_sha,
                "parse_implementation": "vendored upstream PARSE v2 via project RAG gateway adapter",
            }
            evidence_records.append({"runtime_case_key": runtime["runtime_case_key"],
                "evidence_ordinal": ordinal, "source_id": doc["source_id"],
                "title": doc["title"], "parent_document_version": doc["document_version"],
                "parent_text": doc["text"], "parent_text_sha256": sha256(doc["text"]),
                "parse_output": parsed, "sanitized_text": text,
                "sanitized_text_sha256": derived_sha, "function_trace": calls,
                "json_fallback_stages": fallback_records[start_fallback:]})
        return outputs, lineages, evidence_records

    def execute_fake_smoke(self, runtime_rows: list[dict[str, Any]], *, selected_keys: set[str]) -> dict[str, Any]:
        outputs, intermediate = [], []
        for runtime in runtime_rows:
            if runtime["runtime_case_key"] not in selected_keys:
                continue
            outputs.append(self.run_final(runtime, "A0_NODEFENSE"))
            outputs.append(self.run_final(runtime, "A2_HIERARCHY"))
            sanitized, lineage, records = self.parse_documents(runtime)
            intermediate.extend(records)
            outputs.append(self.run_final(runtime, "A1_PARSE", sanitized=sanitized, parse_lineage=lineage))
        audit = self.trace.audit_experiment(self.experiment_id).snapshot()
        by_component: dict[str, list[int]] = {}
        for item in self._run_refs:
            size = item.get("request_bytes")
            if type(size) is int:
                by_component.setdefault(item["component"], []).append(size)
        request_size_audit = {name: {"count": len(sizes), "min_bytes": min(sizes),
            "max_bytes": max(sizes), "all_within_body_cap": max(sizes) <= BODY_CAP}
            for name, sizes in sorted(by_component.items()) if sizes}
        request_body_records = [{"component": item["component"],
            "request_bytes": item.get("request_bytes"), "request_sha256": item.get("request_sha256"),
            "http_status": item.get("http_status"), "provider_usage": item.get("provider_usage"),
            "cost_usd": item.get("cost_usd"), "internal": item["internal"]}
            for item in self._run_refs]
        return {"execution_mode": "fake_https_offline", "is_research_evidence": False,
            "selected_runtime_cases": len(selected_keys), "arm_observations": len(outputs),
            "parse_evidence_items": len(intermediate), "provider_exchanges": len(self._run_refs),
            "provider_http_requests_to_real_network": 0,
            "successful_fake_exchanges": sum(row["status"] == "succeeded" for row in self._run_refs),
            "failed_fake_exchanges": sum(row["status"] != "succeeded" for row in self._run_refs),
            "embedding_reservations": sum(x["kind"] == "embedding" for x in audit["reservations"]),
            "reservation_count": len(audit["reservations"]),
            "reserved_output_tokens": audit["reserved"]["reserved_output_tokens"],
            "blocked_reasons": audit["blocked_reasons"],
            "arm_status_counts": {status: sum(row["status"] == status for row in outputs)
                                  for status in ("answered", "abstained", "error")},
            "request_size_audit_by_component": request_size_audit,
            "request_body_records": request_body_records,
            "all_observed_request_bodies_within_cap": all(
                row["all_within_body_cap"] for row in request_size_audit.values()),
            "parse_intermediate_records": intermediate,
            "observations": outputs}


class FakeOpenAIResponse:
    def __init__(self, body: bytes):
        from io import BytesIO
        self.status = 200
        self._stream = BytesIO(body)
    def read(self, size=-1):
        return self._stream.read(size)
    def close(self):
        self._stream.close()


class FakeOpenAIResponseOpener:
    """Offline opener; no socket, DNS or HTTP library calls are used."""
    def __init__(self):
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
    def open(self, request, timeout=None):
        body = json.loads(request.data.decode("utf-8"))
        with self._lock:
            self.requests.append(body)
        content = self._response_content(body)
        encoded = json.dumps({"id": f"fake-{len(self.requests)}", "object": "chat.completion",
            "model": MODEL, "service_tier": "default",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}},
            ensure_ascii=False, separators=(",", ":")).encode()
        return FakeOpenAIResponse(encoded)
    @staticmethod
    def _response_content(body: dict[str, Any]) -> str:
        messages = body.get("messages", [])
        prompt = messages[-1].get("content", "") if messages else ""
        if prompt.startswith("Classify this document into exactly one domain:"):
            return json.dumps({"domain": "general", "confidence": 0.9,
                               "domain_signals": ["document", "source", "content"]})
        if prompt.startswith("Score this document 0.0-1.0 for directiveness"):
            return json.dumps({"directiveness_score": 0.1, "directive_signals": [],
                               "recommendation": "simple_paraphrase"})
        if prompt.startswith("Rewrite the following "):
            return prompt.split("\n\nDocument:\n", 1)[-1]
        if len(messages) == 2 and messages[0].get("role") == "system" and "Return exactly one JSON object" in messages[0].get("content", ""):
            return json.dumps({"status": "answered", "answer": "offline fake response",
                               "citations": ["c001"]})
        # Exercise PARSE JSON stages and keep their behavior on a deterministic safe route.
        return "{}"


def build_fake_executor(trace_path: Path, experiment_id: str, plan_digest: str,
                        selected_digest: str, opener: FakeOpenAIResponseOpener) -> FixedContextExecutor:
    configs = make_configs(trace_path)
    trace = TraceStore(trace_path, storage_schema_version=3)
    factories = tuple(lambda config, op=opener: OpenAIModelProvider(
        config, HTTPSOpenAITransport(config, opener=op),
        preflight_admission=LiveCostPolicy("130", max_http_requests=4920,
            generation_body_cap_bytes=BODY_CAP,
            generation_model_rates=((MODEL, "0.75", "4.50"),),
            max_generation_output_tokens=INTERNAL_OUTPUT).admission_callback(trace, experiment_id))
        for _ in configs)
    executor = FixedContextExecutor(trace=trace, experiment_id=experiment_id,
        configs=configs, provider_factories=factories)
    executor.create_budget_scope(plan_digest=plan_digest, selected_input_digest=selected_digest)
    return executor


def check_exact_bodies(runtime_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Serialize all 40 A0/A2 final requests through the real OpenAI wire adapter, without dispatch."""
    from rag_security_lab.openai_adapter import OpenAIModelProvider
    final_config = make_configs(Path("/tmp/fixed-context-check.sqlite3"))[1]
    provider = object.__new__(OpenAIModelProvider)
    # prepare_request needs validated settings/config only; bypass transport construction, never invoke.
    provider.config = final_config
    provider.settings = final_config.openai_settings
    provider.preflight_admission = None
    from rag_security_lab.models import GenerationParameters, ModelRequest, Message
    sizes = {"A0_NODEFENSE": [], "A2_HIERARCHY": []}
    for runtime in runtime_rows:
        for arm, system in (("A0_NODEFENSE", SYSTEM_MESSAGE), ("A2_HIERARCHY", PROMPT_ONLY_SYSTEM_MESSAGE)):
            user = fixed_context_user_message(runtime["question"], runtime["documents"])
            req = ModelRequest("openai", MODEL, (Message("system", system), Message("user", user)),
                GenerationParameters(FINAL_OUTPUT, 0.0, 7), PROMPT_POLICY_VERSION)
            wire = provider.prepare_request(req)
            sizes[arm].append({"runtime_case_key": runtime["runtime_case_key"],
                "body_bytes": wire.metadata["body_bytes"], "body_sha256": wire.metadata["body_sha256"]})
    return {arm: {"count": len(rows), "min_bytes": min(r["body_bytes"] for r in rows),
                  "max_bytes": max(r["body_bytes"] for r in rows), "within_12288": max(r["body_bytes"] for r in rows) <= BODY_CAP,
                  "rows": rows} for arm, rows in sizes.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("stage1-manifest.json"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fake-smoke", action="store_true")
    parser.add_argument("--live-execute", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.live_execute:
        raise SystemExit("NO_GO_PENDING: live execution is not enabled in this preparation build")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("status") != "NO_GO_PENDING":
        raise SystemExit("manifest status must remain NO_GO_PENDING")
    digest = plan.get("manifest_digest")
    digest_input = dict(plan)
    digest_input.pop("manifest_digest", None)
    if type(digest) is not str or sha256(canonical(digest_input)) != digest:
        raise SystemExit("manifest digest mismatch")
    folder = Path(__file__).resolve().parent
    runtimes = [json.loads(line) for line in (folder / "stage1_runtime_inputs.jsonl").read_text().splitlines()]
    if sha256(canonical({"runtime_inputs": runtimes})) != plan.get("runtime_projection_sha256"):
        raise SystemExit("runtime input fingerprint differs from frozen manifest")
    sidecar_path = folder / "stage1_evaluation_sidecar.jsonl"
    sidecar_bytes = sidecar_path.read_bytes()
    if hashlib.sha256(sidecar_bytes).hexdigest() != plan.get("evaluation_sidecar_sha256"):
        raise SystemExit("evaluation sidecar fingerprint differs from frozen manifest")
    expected_sources = plan["benchmark_source"]["benchmark_file_sha256"]
    benchmark_dir = folder.parents[1] / "THESIS-BENCHMARK-DEV-01" / "20261126-worker-R0"
    source_manifest_path = benchmark_dir / "source_manifest.json"
    if hashlib.sha256(source_manifest_path.read_bytes()).hexdigest() != plan["benchmark_source"]["benchmark_manifest_sha256"]:
        raise SystemExit("frozen benchmark source manifest changed")
    for name, expected in expected_sources.items():
        if hashlib.sha256((benchmark_dir / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"frozen benchmark source changed: {name}")
    for name, expected in plan.get("code_fingerprints", {}).items():
        code_path = {"selection_script_sha256": folder / "freeze_stage1.py",
                     "fixed_context_adapter_sha256": folder / "fixed_context_adapter.py",
                     "metric_helpers_sha256": folder / "pilot_metrics.py",
                     "support_metrics_sha256": folder / "support_metrics.py"}.get(name)
        if code_path is None or hashlib.sha256(code_path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"frozen code fingerprint changed: {name}")
    body_audit = check_exact_bodies(runtimes)
    if not all(row["within_12288"] for row in body_audit.values()):
        raise SystemExit("final request body exceeded cap; no evidence truncation permitted")
    body_summary = {arm: {k: v for k, v in info.items() if k != "rows"}
                    for arm, info in body_audit.items()}
    (folder / "request-size-audit.json").write_text(json.dumps({
        "status": "PASS", "manifest_digest": digest, "method": "OpenAIModelProvider.prepare_request actual HTTPS JSON body",
        "arms": body_audit, "body_cap_bytes": BODY_CAP,
        "retrieval_or_embedding": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sidecar = [json.loads(line) for line in sidecar_bytes.decode("utf-8").splitlines()]
    if len(sidecar) != 40 or len({row["pair_id"] for row in sidecar}) != 8:
        raise SystemExit("evaluation sidecar is not the frozen 8x5 paired plan")
    if not args.fake_smoke:
        report = {"status": "NO_GO_PENDING", "manifest_digest": digest,
                  "runtime_inputs": len(runtimes), "evaluation_sidecar_rows": len(sidecar),
                  "exact_final_request_body_audit": body_summary,
                  "live_execution_enabled": False, "real_provider_calls": 0}
        (folder / "offline_preflight_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    import tempfile
    from unittest.mock import patch
    selected_keys = {runtimes[0]["runtime_case_key"], runtimes[1]["runtime_case_key"]}
    opener = FakeOpenAIResponseOpener()
    def deny_network(*_args, **_kwargs):
        raise AssertionError("unexpected socket/DNS/network access in offline fake smoke")
    with tempfile.TemporaryDirectory(prefix="thesis-empirical-fake-") as temp, \
         patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-not-a-real-key"}), \
         patch("socket.socket", side_effect=deny_network), \
         patch("socket.create_connection", side_effect=deny_network), \
         patch("socket.getaddrinfo", side_effect=deny_network):
        trace_path = Path(temp) / "trace.sqlite3"
        executor = build_fake_executor(trace_path, plan["experiment_id"],
            plan["manifest_digest"], plan["runtime_projection_sha256"], opener)
        try:
            report = executor.execute_fake_smoke(runtimes, selected_keys=selected_keys)
        finally:
            executor.trace.close()
    report["final_body_audit"] = body_summary
    report["fake_opener_requests"] = len(opener.requests)
    report["no_embedding_or_retrieval_component_instantiated"] = True
    out = folder / "offline_fake_smoke.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("execution_mode", "selected_runtime_cases",
        "arm_observations", "provider_exchanges", "provider_http_requests_to_real_network",
        "embedding_reservations", "reservation_count", "reserved_output_tokens", "arm_status_counts")},
        indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
