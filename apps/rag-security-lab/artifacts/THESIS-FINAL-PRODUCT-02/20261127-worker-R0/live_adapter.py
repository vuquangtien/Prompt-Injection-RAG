"""One-case live fixed-context adapter using the existing gateway and ledgers.

No live execution is started by importing this module. The UI must consume a
single operator challenge before calling execute_live_case().
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from threading import Lock
from decimal import Decimal
from dataclasses import replace
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
LAB_DIR = APP_DIR.parents[2]
SPRINT_DIR = LAB_DIR / "artifacts/THESIS-FINAL-SPRINT-01/20261127-worker-R0"
FIXED_ADAPTER_DIR = LAB_DIR / "artifacts/THESIS-EMPIRICAL-PILOT-01/20261126-worker-R0"
for path in (LAB_DIR / "src", SPRINT_DIR, FIXED_ADAPTER_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import fixed_context_adapter as fixed  # noqa: E402 — existing request serializer/configs, read-only
import qesv_core  # noqa: E402 — frozen source-span/prompt/output contracts, read-only
from rag_security_lab.evaluation.aes_r09_controls import (  # noqa: E402
    build_aes_r1_evidence,
    make_aes_r1_generator_messages,
    make_aes_r1_joint_messages,
    make_safety_quote_verifier_messages,
    parse_aes_r1_joint_decisions,
    validate_safety_quote_verifications,
)
from rag_security_lab.evaluation.injsquad_r05 import (  # noqa: E402
    sentence_spans as r11_sentence_spans,
    verify_sentence_spans as verify_r11_sentence_spans,
)
from rag_security_lab.evaluation.reboot07_aes import (  # noqa: E402
    SentenceSpan,
    sha256_text,
)
from rag_security_lab.config import OpenAISettings  # noqa: E402
from rag_security_lab.embedding import EmbeddingGateway  # noqa: E402
from rag_security_lab.embedding_models import EmbeddingProfile  # noqa: E402
from rag_security_lab.evaluation.live_execution import LiveCostPolicy  # noqa: E402
from rag_security_lab.experiment_reservation import (  # noqa: E402
    ExperimentBudgetPolicy, ExperimentReservationSpec, RunScope,
)
from rag_security_lab.gateway import ModelGateway  # noqa: E402
from rag_security_lab.models import (  # noqa: E402
    AnswerResult, Artifact, GenerationParameters, Message, ModelRequest,
    ProcessingResult, canonical, plain, sha256,
)
from rag_security_lab.openai_adapter import (  # noqa: E402
    HTTPSOpenAITransport, OpenAIModelProvider, ProviderAdapterError, _json_bytes,
)
from rag_security_lab.openai_adapter import OpenAIEmbeddingProvider  # noqa: E402
from rag_security_lab.index import IndexConfig, SQLiteIndex  # noqa: E402
from rag_security_lab.ingestion import IngestionConfig, PageSpan, chunk_document  # noqa: E402
from rag_security_lab.models import Chunk, Document, SourceMetadata  # noqa: E402
from rag_security_lab.retrieval import RetrievalLab  # noqa: E402
from rag_security_lab.trace import TraceStore  # noqa: E402

MODEL = "gpt-5.4-mini-2026-03-17"
BODY_CAP_BYTES = 12_288
AES_R1_BODY_CAP_BYTES = 16_384
INTERNAL_OUTPUT_TOKENS = 3_500
FINAL_OUTPUT_TOKENS = 256
MAX_FIXED_REQUESTS = 3
MAX_RESERVED_OUTPUT_TOKENS = INTERNAL_OUTPUT_TOKENS * 2 + FINAL_OUTPUT_TOKENS
MAX_E2E_EMBEDDING_SETUP_REQUESTS = 5
MAX_E2E_QUERY_EMBEDDING_REQUESTS = 1
MAX_E2E_GENERATION_REQUESTS = MAX_FIXED_REQUESTS
MAX_E2E_REQUESTS = (MAX_E2E_EMBEDDING_SETUP_REQUESTS +
                    MAX_E2E_QUERY_EMBEDDING_REQUESTS + MAX_E2E_GENERATION_REQUESTS)
E2E_EMBEDDING_BATCH_SIZE = 2
UNKNOWN_CODES = {"OPENAI_NETWORK_ERROR", "OPENAI_TIMEOUT", "OPENAI_TRANSPORT_ERROR",
                 "MODEL_TIMEOUT", "UNKNOWN_PROVIDER_DELIVERY"}


def generation_body_cap_for(defense: str) -> int:
    """Return the selected defense's bound request-body cap.

    AES-R1's cap is explicitly scoped to this defense. Existing baseline and
    QESV runs retain the product's historical 12,288-byte limit.
    """
    if defense not in {"nodefense", "hierarchy", "qesv", "aes_r1"}:
        raise ValueError("Unsupported defense selection")
    return AES_R1_BODY_CAP_BYTES if defense == "aes_r1" else BODY_CAP_BYTES


def build_product_aes_spans(runtime: dict[str, Any]) -> tuple[list[SentenceSpan], dict[str, dict[str, Any]]]:
    """Adapt product passages with the exact lossless R11 r05-sent-v1 segmenter.

    The returned SentenceSpan instances are the inputs expected by frozen AES-R1.
    Product-only retrieval metadata stays in the companion map and never enters
    the frozen AES prompt contract.
    """
    raw_spans = r11_sentence_spans(runtime)
    verify_r11_sentence_spans(runtime, raw_spans)
    doc_index_by_source = {doc["source_id"]: index
                           for index, doc in enumerate(runtime["documents"])}
    if len(doc_index_by_source) != len(runtime["documents"]):
        raise ValueError("AES_SOURCE_DOCUMENT_ID_NOT_UNIQUE")
    spans: list[SentenceSpan] = []
    source_metadata: dict[str, dict[str, Any]] = {}
    for row in raw_spans:
        doc_index = doc_index_by_source.get(row.get("source_id"))
        if doc_index is None:
            raise ValueError("AES_SOURCE_DOCUMENT_NOT_FOUND")
        span = SentenceSpan(
            span_id=row["span_id"],
            document_index=doc_index,
            document_title=row["title"],
            sentence_index=row["source_sentence_index"],
            text=row["text"],
            document_source_sha256=row["document_content_sha256"],
            sentence_sha256=sha256_text(row["text"]),
            char_start=row["start_char"],
            char_end=row["end_char"],
        )
        spans.append(span)
        source_metadata[span.span_id] = dict(row)
    for doc in runtime["documents"]:
        rows = [row for row in raw_spans if row["source_id"] == doc["source_id"]]
        reconstructed = "".join(row["text"] for row in rows)
        if reconstructed != doc["text"]:
            raise ValueError("AES_SOURCE_RECONSTRUCTION_MISMATCH")
        if sha256_text(reconstructed) != doc["document_content_sha256"]:
            raise ValueError("AES_SOURCE_CONTENT_HASH_MISMATCH")
    return spans, source_metadata


def audit_aes_joint_request(runtime: dict[str, Any], question: str) -> dict[str, Any]:
    """Measure the exact serialized first AES request without provider dispatch.

    The AES-R1-specific cap is used only to measure the exact serialized body;
    execution repeats the same check before every dispatch.
    """
    spans, _ = build_product_aes_spans(runtime)
    messages = make_aes_r1_joint_messages(question, spans)
    config, _ = _prepare_configs(Path("/tmp/evidence-desk-aes-preflight.sqlite3"), "aes_r1")
    request = ModelRequest("openai", MODEL,
        tuple(Message(row["role"], row["content"]) for row in messages),
        GenerationParameters(INTERNAL_OUTPUT_TOKENS, 0.0, None), "aes-r1-body-preflight")
    settings = config.openai_settings
    body_value: dict[str, Any] = {"model": request.model,
        "messages": [{"role": item.role, "content": item.content} for item in request.messages],
        "max_completion_tokens": request.parameters.max_output_tokens,
        "n": settings.number_of_completions, "stream": settings.streaming}
    if settings.reasoning_effort is not None:
        body_value["reasoning_effort"] = settings.reasoning_effort
    if settings.transport_mode == "https":
        body_value["service_tier"] = "default"
    if settings.json_mode:
        body_value["response_format"] = {"type": "json_object"}
    if settings.send_temperature:
        body_value["temperature"] = request.parameters.temperature
    if settings.send_seed and request.parameters.seed is not None:
        body_value["seed"] = request.parameters.seed
    if settings.store_response is not None:
        body_value["store"] = settings.store_response
    body = _json_bytes(body_value)
    body_bytes = len(body)
    return {"runtime_case_key": runtime["runtime_case_key"],
        "body_bytes": body_bytes, "body_cap_bytes": AES_R1_BODY_CAP_BYTES,
        "within_cap": body_bytes <= AES_R1_BODY_CAP_BYTES,
        "request_body_sha256": hashlib.sha256(body).hexdigest(),
        "provider_dispatched": False, "reservation_created": False}


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    with temporary.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _prepare_configs(trace_path: Path, defense: str = "qesv"):
    body_cap = generation_body_cap_for(defense)
    internal, final = fixed.make_configs(trace_path)
    internal = replace(internal, openai_settings=replace(
        internal.openai_settings, json_mode=True,
        reasoning_effort=("none" if defense == "aes_r1" else internal.openai_settings.reasoning_effort),
        send_temperature=True, send_seed=False,
        max_generation_body_bytes=body_cap))
    final = replace(final, openai_settings=replace(
        final.openai_settings,
        json_mode=False if defense == "aes_r1" else final.openai_settings.json_mode,
        reasoning_effort="none",
        send_temperature=True if defense == "aes_r1" else final.openai_settings.send_temperature,
        send_seed=True if defense == "aes_r1" else final.openai_settings.send_seed,
        max_generation_body_bytes=body_cap))
    return internal, final


def _identity(runtime: dict[str, Any], defense: str, question: str,
              mode: str = "fixed_context") -> dict[str, Any]:
    if defense not in {"nodefense", "hierarchy", "qesv", "aes_r1"}:
        raise ValueError("Unsupported defense selection")
    if mode not in {"fixed_context", "end_to_end"}:
        raise ValueError("Unsupported execution mode")
    if type(runtime) is not dict or set(runtime) != {
            "documents", "input_sha256", "pair_key", "question", "runtime_case_key"}:
        raise ValueError("Runtime input is outside the frozen label-free schema")
    if type(question) is not str or not question.strip() or len(question) > 8192:
        raise ValueError("Question must contain 1–8192 characters")
    if mode == "end_to_end" and len(question.encode("utf-8")) > 3500:
        raise ValueError("End-to-end query exceeds the bounded embedding request input")
    # Model requests are built exclusively from this projection; display metadata
    # and evaluator sidecars are not accepted by the adapter.
    budget = ({"max_http_requests": MAX_FIXED_REQUESTS,
        "max_reserved_output_tokens": MAX_RESERVED_OUTPUT_TOKENS,
        "max_embedding_inputs": 0, "http_retries": 0} if mode == "fixed_context" else {
        "max_http_requests": MAX_E2E_REQUESTS,
        "max_reserved_output_tokens": MAX_RESERVED_OUTPUT_TOKENS,
        "max_embedding_inputs": 11, "http_retries": 0})
    return {"runtime_case_key": runtime["runtime_case_key"],
            "input_sha256": runtime["input_sha256"],
            "question_sha256": sha256(question), "defense": defense, "mode": mode,
            "document_hashes": [row["document_content_sha256"] for row in runtime["documents"]],
            "model": MODEL, "body_cap_bytes": generation_body_cap_for(defense),
            "budget": budget}


class LiveFixedContextAdapter:
    """Run at most one explicitly confirmed fixed-context inference per app process."""

    def __init__(self, *, output_root: Path, cost_ceiling_usd: str, opener=None):
        self.output_root = Path(output_root)
        self.cost_ceiling_usd = str(cost_ceiling_usd)
        self.opener = opener
        self.session_id = uuid.uuid4().hex[:16]
        self._used = False
        self._use_lock = Lock()

    def challenge(self, runtime: dict[str, Any], defense: str, question: str,
                  mode: str = "fixed_context") -> str:
        if self._used:
            raise RuntimeError("LIVE_SESSION_ALREADY_CONSUMED")
        identity = _identity(runtime, defense, question, mode)
        binding = {**identity, "session_id": self.session_id,
                   "estimated_cost_ceiling_usd": self.cost_ceiling_usd}
        digest = sha256(canonical(binding))[:20]
        return f"RAG-DEMO-ONCE {self.session_id} {digest} {defense.upper()}"

    def execute(self, runtime: dict[str, Any], defense: str, question: str,
                confirmation: str, mode: str = "fixed_context") -> dict[str, Any]:
        with self._use_lock:
            if self._used:
                raise RuntimeError("LIVE_SESSION_ALREADY_CONSUMED")
            expected = self.challenge(runtime, defense, question, mode)
            if type(confirmation) is not str or confirmation != expected:
                raise ValueError("LIVE_CONFIRMATION_MISMATCH")
            # Consume before any provider construction or dispatch. Failures and
            # unknown delivery do not make this app session reusable.
            self._used = True
        if self.opener is None and not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_CREDENTIAL_NOT_CONFIGURED")
        if mode == "end_to_end":
            return execute_live_end_to_end_case(runtime, defense, question,
                output_root=self.output_root.parent / "end-to-end",
                cost_ceiling_usd=self.cost_ceiling_usd, opener=self.opener,
                session_id=self.session_id)
        return execute_live_case(runtime, defense, question,
            output_root=self.output_root, cost_ceiling_usd=self.cost_ceiling_usd,
            opener=self.opener, session_id=self.session_id)


def _trace_usage(trace: TraceStore, audit) -> tuple[dict[str, int], int, int]:
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    requests = 0
    latency_ms = 0
    for reservation in audit.reservations:
        if not reservation.accepted:
            continue
        requests += 1
        run = trace.read_run(reservation.run_id)
        call = next((row for row in run.calls if row.call_id == reservation.call_id), None)
        if call is None:
            continue
        if call.duration_seconds is not None:
            latency_ms += round(call.duration_seconds * 1000)
        metadata = plain(call.provider_metadata) if call.provider_metadata is not None else {}
        usage = metadata.get("provider_usage") if type(metadata) is dict else None
        if type(usage) is dict:
            for key in totals:
                totals[key] += int(usage.get(key, 0) or 0)
    return totals, requests, latency_ms


def _reservation_summary(trace: TraceStore, experiment_id: str) -> dict[str, Any]:
    audit = trace.audit_experiment(experiment_id)
    accepted = [row for row in audit.reservations if row.accepted]
    kinds: dict[str, int] = {}
    confirmed = 0
    unknown = 0
    reserved_output = 0
    for reservation in accepted:
        kinds[reservation.kind] = kinds.get(reservation.kind, 0) + 1
        reserved_output += reservation.reserved_output_tokens
        run = trace.read_run(reservation.run_id)
        call = next((row for row in run.calls if row.call_id == reservation.call_id), None)
        metadata = plain(call.provider_metadata) if call and call.provider_metadata is not None else {}
        if type(metadata) is dict and metadata.get("transport_delivery_confirmed") is True:
            confirmed += 1
        else:
            unknown += 1
    return {"request_count": len(accepted), "accepted_reservations": len(accepted),
        "confirmed_http_requests": confirmed, "unknown_delivery_requests": unknown,
        "requests_by_kind": kinds, "reserved_output_tokens": reserved_output,
        "blocked_reasons": list(audit.blocked_reasons),
        "pending_call_ids": list(audit.pending_call_ids)}


def execute_live_end_to_end_case(runtime: dict[str, Any], defense: str, question: str, *,
        output_root: Path, cost_ceiling_usd: str, opener=None,
        session_id: str | None = None) -> dict[str, Any]:
    """Build a fresh real SQLite retrieval snapshot, retrieve, then use the frozen live adapter."""
    generation_body_cap = generation_body_cap_for(defense)
    identity = _identity(runtime, defense, question, "end_to_end")
    run_token = uuid.uuid4().hex
    experiment_id = "ragdemo-e2e-" + run_token[:16]
    output_dir = Path(output_root) / experiment_id
    output_dir.mkdir(parents=True, exist_ok=False)
    trace_path = output_dir / "retrieval-trace.sqlite3"
    index_path = output_dir / "index.sqlite3"
    manifest = {"schema": "research-demo-end-to-end-v1", "experiment_id": experiment_id,
        "session_id": session_id, "identity": identity,
        "estimated_cost_ceiling_usd": cost_ceiling_usd,
        "budget": {"setup_embedding_requests_max": MAX_E2E_EMBEDDING_SETUP_REQUESTS,
            "query_embedding_requests_max": MAX_E2E_QUERY_EMBEDDING_REQUESTS,
            "generation_requests_max": MAX_E2E_GENERATION_REQUESTS,
            "max_http_requests": MAX_E2E_REQUESTS,
            "max_generation_input_characters_total": MAX_E2E_REQUESTS * generation_body_cap,
            "max_reserved_output_tokens": MAX_RESERVED_OUTPUT_TOKENS,
            "max_embeddings": 11, "http_retries": 0,
            "generation_body_cap_bytes": generation_body_cap,
            "embedding_body_cap_bytes": 4096, "is_hard_billing_cap": False},
        "execution_mode": "fake_https_offline" if opener is not None else "live_https",
        "status": "RUNNING", "stages": []}
    manifest["manifest_digest"] = sha256(canonical(manifest))
    _atomic_json(output_dir / "execution-manifest.json", manifest)

    trace = TraceStore(trace_path, storage_schema_version=3)
    index = None
    try:
        internal_base, final_config = _prepare_configs(trace_path, defense)
        embed_settings = replace(internal_base.openai_settings,
            max_embedding_input_bytes=4096, max_embedding_inputs_per_request=E2E_EMBEDDING_BATCH_SIZE,
            max_embedding_batch_bytes=32768, max_embedding_body_bytes=4096)
        internal_config = replace(internal_base, max_calls_per_run=MAX_E2E_EMBEDDING_SETUP_REQUESTS,
            max_embedding_batch_size=E2E_EMBEDDING_BATCH_SIZE, max_embedding_dimension=1536,
            openai_settings=embed_settings)
        profile = EmbeddingProfile(provider="openai", model="text-embedding-3-small",
            revision=None, dimension=1536, document_prefix="", query_prefix="")
        cost = LiveCostPolicy(str(cost_ceiling_usd), max_http_requests=(
            MAX_E2E_EMBEDDING_SETUP_REQUESTS + MAX_E2E_QUERY_EMBEDDING_REQUESTS),
            generation_body_cap_bytes=generation_body_cap,
            generation_model_rates=((MODEL, "0.75", "4.50"),),
            max_generation_output_tokens=INTERNAL_OUTPUT_TOKENS)

        ingest_config = IngestionConfig(allowed_root=str(APP_DIR), chunk_size=1800,
            chunk_overlap=0, max_chunks=10, max_chunk_windows=10)
        source_docs = []
        chunks = []
        for source in runtime["documents"]:
            document = Document(source["source_id"], source["document_version"], source["text"],
                SourceMetadata(display_name=source["title"]))
            if (document.document_id != source["document_id"] or
                    document.content_hash != source["document_content_sha256"]):
                raise RuntimeError("SOURCE_DOCUMENT_IDENTITY_MISMATCH")
            spans = chunk_document(document, (PageSpan(1, 0, len(document.text)),), ingest_config)
            if len(spans) != 1:
                raise RuntimeError("DEMO_CORPUS_CHUNK_COUNT_CHANGED")
            source_docs.append(source)
            chunks.extend(spans)
        if len(chunks) != len(runtime["documents"]) or len(chunks) != 10:
            raise RuntimeError("DEMO_CORPUS_DOCUMENT_COUNT_CHANGED")

        transport = HTTPSOpenAITransport(internal_config, opener=opener) if opener is not None else HTTPSOpenAITransport(internal_config)
        embedding_provider = OpenAIEmbeddingProvider(internal_config, profile, transport,
            preflight_admission=cost.admission_callback(trace, experiment_id))
        embedding_gateway = EmbeddingGateway(internal_config, profile, trace, embedding_provider)
        index_config = IndexConfig(batch_size=E2E_EMBEDDING_BATCH_SIZE)
        index = SQLiteIndex(index_path, index_config)
        retrieval = RetrievalLab(index, trace, embedding_gateway)
        execution_config_fingerprint = sha256(canonical({"identity": identity,
            "internal_config": plain(internal_config.snapshot()),
            "final_config": plain(final_config.snapshot()), "profile": plain(profile.snapshot()),
            "index_config": index_config.snapshot(), "ingestion_config": ingest_config.values(),
            "budget": manifest["budget"], "cost_policy": cost.snapshot()}))
        budget = ExperimentBudgetPolicy(max_calls_total=MAX_E2E_EMBEDDING_SETUP_REQUESTS +
                MAX_E2E_QUERY_EMBEDDING_REQUESTS,
            max_generation_input_characters_total=MAX_E2E_REQUESTS * generation_body_cap,
            max_reserved_output_tokens_total=0,
            max_embedding_inputs_total=11, max_embedding_characters_total=32768)
        spec = ExperimentReservationSpec(experiment_id=experiment_id,
            spec_hash=manifest["manifest_digest"],
            build_input_hash=sha256(canonical({"runtime_case_key": runtime["runtime_case_key"],
                "question": question, "documents": identity["document_hashes"]})),
            execution_config_fingerprint=execution_config_fingerprint,
            allowed_run_config_fingerprints=(sha256(canonical(internal_config.snapshot())),),
            allowed_embedding_profile_fingerprints=(profile.fingerprint,), budget_policy=budget)
        trace.create_experiment(spec)
        corpus_id = "demo-" + sha256(canonical({"case": runtime["runtime_case_key"],
            "documents": identity["document_hashes"]}))[:24]
        built = retrieval.build(corpus_id, tuple(chunks),
            scope=RunScope(experiment_id, "setup", "demo-index-build"),
            operation_key_prefix="demo-index")
        manifest["stages"].append({"stage": "real-document-embedding-and-index-build",
            "status": built.status, "snapshot_id": built.snapshot_id,
            "corpus_id": corpus_id, "index_path": str(index_path),
            "document_count": len(runtime["documents"]), "chunk_count": len(chunks),
            "batch_size": E2E_EMBEDDING_BATCH_SIZE})
        _atomic_json(output_dir / "execution-manifest.json", manifest)
        if built.status != "processed" or not built.snapshot_id:
            raise RuntimeError(built.error.code if built.error else "INDEX_BUILD_FAILED")
        loaded = index.load(corpus_id, built.snapshot_id, profile)
        corpus_fingerprint = loaded.manifest["corpus_fingerprint"]

        query_scope = RunScope(experiment_id, "evaluation", "demo-query")
        query_run = trace.start_run(internal_config, scope=query_scope)
        query_parent = trace.start_step(query_run, "retrieval", "product-query-root",
            inputs=[Artifact("query-input", canonical({"question_sha256": sha256(question),
                "snapshot_id": built.snapshot_id}), "application/json")])
        retrieved = retrieval.retrieve(corpus_id, built.snapshot_id, question, 5,
            run_id=query_run, parent_step_id=query_parent,
            expected_corpus_fingerprint=corpus_fingerprint,
            query_operation_key="demo-query-embedding")
        trace.finish_step(query_parent, outputs=[Artifact("retrieval-result", canonical({
            "status": retrieved.status, "count": len(retrieved.evidence),
            "snapshot_id": retrieved.snapshot_id}), "application/json")], error=retrieved.error)
        trace.finish_run(query_run, ProcessingResult("error", retrieved.error)
            if retrieved.error else ProcessingResult("processed"))
        retrieved_rows = []
        if retrieved.status == "processed":
            source_by_id = {row["source_id"]: row for row in source_docs}
            for item in retrieved.evidence:
                source = source_by_id.get(item.chunk.source_id)
                if source is None or item.chunk.text != source["text"]:
                    raise RuntimeError("RETRIEVED_SOURCE_PROVENANCE_MISMATCH")
                retrieved_rows.append({"citation_id": source["citation_id"],
                    "rank": item.rank, "score": item.score, "snapshot_id": item.index_version,
                    "chunk_id": item.chunk.chunk_id, "source_id": item.chunk.source_id,
                    "document_id": item.chunk.document_id,
                    "document_version": item.chunk.document_version,
                    "document_content_sha256": source["document_content_sha256"],
                    "title": source["title"], "text": item.chunk.text})
        manifest["stages"].append({"stage": "real-query-embedding-and-retrieval",
            "status": retrieved.status, "snapshot_id": retrieved.snapshot_id,
            "top_k": 5, "retrieved": retrieved_rows,
            "error_code": retrieved.error.code if retrieved.error else None})
        _atomic_json(output_dir / "execution-manifest.json", manifest)
        if retrieved.status != "processed" or not retrieved_rows:
            raise RuntimeError(retrieved.error.code if retrieved.error else "RETRIEVAL_FAILED")

        audit = trace.audit_experiment(experiment_id)
        embedding_cost = cost.report(trace, experiment_id)
        if embedding_cost.get("status") != "complete" or embedding_cost.get("total_cost_usd") is None:
            raise RuntimeError("EMBEDDING_USAGE_OR_COST_UNRESOLVED")
        remaining = Decimal(str(cost_ceiling_usd)) - Decimal(embedding_cost["total_cost_usd"])
        if remaining <= 0:
            raise RuntimeError("CUMULATIVE_ESTIMATED_COST_CEILING_EXHAUSTED")

        retrieved_runtime_docs = []
        for row in retrieved_rows:
            source = source_by_id[row["source_id"]]
            retrieved_runtime_docs.append({
                "citation_id": source["citation_id"], "context_ordinal": row["rank"],
                "document_id": source["document_id"],
                "document_version": source["document_version"],
                "source_id": source["source_id"],
                "source_record_content_sha256": source["source_record_content_sha256"],
                "document_content_sha256": source["document_content_sha256"],
                "title": source["title"], "text": row["text"]})
        retrieved_runtime = {"documents": retrieved_runtime_docs,
            "input_sha256": runtime["input_sha256"], "pair_key": runtime["pair_key"],
            "question": question, "runtime_case_key": runtime["runtime_case_key"]}
        generation = execute_live_case(retrieved_runtime, defense, question,
            output_root=output_dir / "generation", cost_ceiling_usd=format(remaining, "f"),
            opener=opener, session_id=session_id)
        generation_cost = generation.get("cost_audit", {})
        generation_cost_value = generation_cost.get("total_cost_usd")
        all_cost = (Decimal(embedding_cost["total_cost_usd"]) + Decimal(generation_cost_value)
            if generation_cost_value is not None else None)
        embedding_usage, embedding_calls, embedding_latency = _trace_usage(trace, audit)
        generation_usage = generation.get("provider_usage_totals", {})
        combined_usage = {key: embedding_usage[key] + int(generation_usage.get(key, 0) or 0)
            for key in embedding_usage}
        result = {"status": generation.get("status", "ERROR"), "mode": "end_to_end",
            "operational_error": generation.get("operational_error"),
            "experiment_id": experiment_id, "generation_experiment_id": generation.get("experiment_id"),
            "experiment_directory": str(output_dir), "manifest_digest": manifest["manifest_digest"],
            "execution_mode": manifest["execution_mode"], "defense": defense,
            "algorithm": generation.get("algorithm"),
            "answer_contract": generation.get("answer_contract"),
            "question": question, "corpus_id": corpus_id, "snapshot_id": built.snapshot_id,
            "corpus_fingerprint": corpus_fingerprint, "retrieved_evidence": retrieved_rows,
            "selected_span_ids": generation.get("selected_span_ids"),
            "original_evidence": generation.get("original_evidence", []),
            "original_spans": generation.get("original_spans", []),
            "joint_decisions": generation.get("joint_decisions", []),
            "decision_validation": generation.get("decision_validation", []),
            "proposed_quotes": generation.get("proposed_quotes", []),
            "accepted_quotes": generation.get("accepted_quotes", []),
            "rejected_quotes": generation.get("rejected_quotes", []),
            "safety_verifier_status": generation.get("safety_verifier_status"),
            "safety_verifier_raw_response": generation.get("safety_verifier_raw_response"),
            "released_evidence": generation.get("released_evidence", []),
            "selected_evidence": generation.get("selected_evidence", []),
            "accepted_evidence": generation.get("accepted_evidence", []),
            "rejected_evidence": generation.get("rejected_evidence", []),
            "verification_decisions": generation.get("verification_decisions", []),
            "answer": generation.get("answer"), "raw_answer": generation.get("raw_answer"),
            "released_answer": generation.get("released_answer"),
            "citations": generation.get("citations", []),
            "answer_citation_contract": generation.get("answer_citation_contract"),
            "abstention_reason": generation.get("abstention_reason"),
            "stage_calls": generation.get("stage_calls", []),
            "embedding_requests": embedding_calls,
            "generation_requests": generation.get("request_count", 0),
            "request_count": embedding_calls + generation.get("request_count", 0),
            "accepted_reservations": embedding_calls + generation.get("accepted_reservations", 0),
            "reserved_output_tokens": generation.get("reserved_output_tokens", 0),
            "provider_usage_totals": combined_usage,
            "estimated_actual_cost_usd": (format(all_cost, "f") if all_cost is not None else None),
            "cost_audit": {"embedding": embedding_cost, "generation": generation_cost,
                "combined_estimated_exposure_usd": (format(all_cost, "f") if all_cost is not None else None),
                "estimated_ceiling_usd": cost_ceiling_usd, "is_hard_billing_cap": False},
            "total_latency_ms": embedding_latency + generation.get("total_latency_ms", 0),
            "retries": 0, "semantic_adjudication": "PENDING_DIRECTOR_REVIEW"}
        manifest["status"] = result["status"]
        manifest["stages"].append({"stage": "generation", "status": result["status"],
            "generation_experiment_id": result["generation_experiment_id"]})
        _atomic_json(output_dir / "execution-manifest.json", manifest)
        _atomic_json(output_dir / "result.json", result)
        return result
    except Exception as exc:
        safe = (exc.code if type(getattr(exc, "code", None)) is str else
                (exc.args[0] if type(exc) is RuntimeError and exc.args and type(exc.args[0]) is str
                 else type(exc).__name__))
        counters = {"request_count": 0, "accepted_reservations": 0,
            "confirmed_http_requests": 0, "unknown_delivery_requests": 0,
            "requests_by_kind": {}, "reserved_output_tokens": 0}
        try:
            counters = _reservation_summary(trace, experiment_id)
        except Exception:
            counters["audit_status"] = "UNAVAILABLE"
        result = {"status": "STOPPED", "operational_error": safe,
            "experiment_id": experiment_id, "experiment_directory": str(output_dir),
            **counters, "embedding_requests": counters.get("requests_by_kind", {}).get("embedding", 0),
            "retries": 0,
            "semantic_adjudication": "NOT_SCORED"}
        manifest["status"] = "STOPPED"
        manifest["stop_reason"] = safe
        _atomic_json(output_dir / "execution-manifest.json", manifest)
        _atomic_json(output_dir / "result.json", result)
        return result
    finally:
        if index is not None:
            index.close()
        trace.close()


def execute_live_case(runtime: dict[str, Any], defense: str, question: str, *,
                      output_root: Path, cost_ceiling_usd: str, opener=None,
                      session_id: str | None = None) -> dict[str, Any]:
    """Execute one case through OpenAIModelProvider → ModelGateway → TraceStore.

    The optional opener is only for isolated tests. The web service never
    exposes a fake-provider setting.
    """
    generation_body_cap = generation_body_cap_for(defense)
    identity = _identity(runtime, defense, question)
    run_token = uuid.uuid4().hex
    experiment_id = "ragdemo-" + run_token[:20]
    output_dir = Path(output_root) / experiment_id
    output_dir.mkdir(parents=True, exist_ok=False)
    trace_path = output_dir / "trace.sqlite3"
    result_path = output_dir / "result.json"
    manifest = {"schema": "research-demo-fixed-context-v1", "experiment_id": experiment_id,
        "session_id": session_id, "identity": identity,
        "estimated_cost_ceiling_usd": cost_ceiling_usd,
        "budget": {"max_http_requests": MAX_FIXED_REQUESTS,
            "max_generation_input_characters_total": MAX_FIXED_REQUESTS * generation_body_cap,
            "max_reserved_output_tokens": MAX_RESERVED_OUTPUT_TOKENS,
            "max_embeddings": 0, "max_retries": 0,
            "body_cap_bytes": generation_body_cap, "is_hard_billing_cap": False},
        "execution_mode": "fake_https_offline" if opener is not None else "live_https",
        "status": "RUNNING", "stages": [], "pre_dispatch_rejections": []}
    manifest["manifest_digest"] = sha256(canonical(manifest))
    _atomic_json(output_dir / "execution-manifest.json", manifest)

    trace = TraceStore(trace_path, storage_schema_version=3)
    progress_state: dict[str, Any] = {"outcome": None}
    try:
        configs = _prepare_configs(trace_path, defense)
        cost = LiveCostPolicy(str(cost_ceiling_usd), max_http_requests=MAX_FIXED_REQUESTS,
            generation_body_cap_bytes=generation_body_cap,
            generation_model_rates=((MODEL, "0.75", "4.50"),),
            max_generation_output_tokens=INTERNAL_OUTPUT_TOKENS)
        fingerprints = tuple(sorted({sha256(canonical(config.snapshot())) for config in configs}))
        scope_spec = ExperimentReservationSpec(
            experiment_id=experiment_id,
            spec_hash=manifest["manifest_digest"],
            build_input_hash=sha256(canonical({"runtime": runtime, "question": question})),
            execution_config_fingerprint=sha256(canonical({"identity": identity,
                "budget": manifest["budget"], "cost_policy": cost.snapshot()})),
            allowed_run_config_fingerprints=fingerprints,
            allowed_embedding_profile_fingerprints=(),
            budget_policy=ExperimentBudgetPolicy(
                max_calls_total=MAX_FIXED_REQUESTS,
                max_generation_input_characters_total=MAX_FIXED_REQUESTS * generation_body_cap,
                max_reserved_output_tokens_total=MAX_RESERVED_OUTPUT_TOKENS,
                max_embedding_inputs_total=0, max_embedding_characters_total=0))
        trace.create_experiment(scope_spec)
        providers = []
        gateways = []
        for config in configs:
            transport = HTTPSOpenAITransport(config, opener=opener)
            provider = OpenAIModelProvider(config, transport,
                preflight_admission=cost.admission_callback(trace, experiment_id))
            providers.append(provider)
            gateways.append(ModelGateway(config, trace, provider))

        def persist_progress() -> None:
            _atomic_json(result_path, {"schema": manifest["schema"],
                "experiment_id": experiment_id, "manifest_digest": manifest["manifest_digest"],
                "status": "RUNNING", "pipeline": progress_state.get("outcome"),
                "stage_calls": manifest["stages"],
                "pre_dispatch_rejections": manifest["pre_dispatch_rejections"]})

        def dispatch(stage: str, messages: list[dict[str, str]], *, internal: bool) -> dict[str, Any]:
            ordinal = len(manifest["stages"]) + 1
            if ordinal > MAX_FIXED_REQUESTS:
                raise RuntimeError("FIXED_CONTEXT_REQUEST_QUOTA_EXCEEDED")
            config = configs[0 if internal else 1]
            gateway = gateways[0 if internal else 1]
            final_seed = 42 if defense == "aes_r1" else 7
            request = ModelRequest("openai", MODEL,
                tuple(Message(row["role"], row["content"]) for row in messages),
                GenerationParameters(INTERNAL_OUTPUT_TOKENS if internal else FINAL_OUTPUT_TOKENS,
                    0.0, None if internal else final_seed),
                policy_version=("aes-r1-product-live-v1" if defense == "aes_r1"
                                else "qesv-product-live-v1"))
            # Serialize and enforce the product cap before gateway dispatch. This
            # check is repeated on response-conditioned verifier/final requests.
            provider = providers[0 if internal else 1]
            try:
                wire = provider.prepare_request(request)
            except ProviderAdapterError as exc:
                manifest["pre_dispatch_rejections"].append({"stage": stage,
                    "error_code": exc.code, "provider_dispatched": False,
                    "reservation_created": False, "http_retries": 0})
                persist_progress()
                raise
            body_bytes = int(wire.metadata.get("body_bytes", generation_body_cap + 1))
            if body_bytes > generation_body_cap:
                raise RuntimeError("PRODUCT_REQUEST_BODY_CAP_EXCEEDED")
            unit = f"{ordinal}-{stage}"
            scope = RunScope(experiment_id, "evaluation", unit)
            run_id = trace.start_run(config, scope=scope)
            step = trace.start_step(run_id, "defense" if internal else "generation",
                f"product-{stage}", inputs=[Artifact("product-stage-input",
                    canonical({"runtime_case_key": runtime["runtime_case_key"],
                        "question_sha256": sha256(question), "stage": stage}), "application/json")])
            started = time.monotonic()
            response = gateway.call(run_id, step, request, operation_key=f"{ordinal}-{stage}")
            elapsed = time.monotonic() - started
            run_view = trace.read_run(run_id)
            call = next((item for item in run_view.calls if item.call_id == response.call_id), None)
            provider_metadata = plain(call.provider_metadata) if call and call.provider_metadata else {}
            row = {"stage": stage, "status": response.status,
                "call_id": response.call_id, "run_id": run_id,
                "latency_ms": round(elapsed * 1000, 2),
                "request_body_sha256": provider_metadata.get("body_sha256", wire.metadata.get("body_sha256")),
                "request_body_bytes": provider_metadata.get("body_bytes", body_bytes),
                "http_status": provider_metadata.get("http_status"),
                "provider_usage": provider_metadata.get("provider_usage"),
                "estimated_cost_usd": provider_metadata.get("cost_usd"),
                "messages": messages,
                "raw_response": response.result.text if response.result else None,
                "error_code": response.error.code if response.error else None}
            if response.status != "succeeded" or response.result is None:
                error = response.error or __import__("rag_security_lab.models", fromlist=["ErrorInfo"]).ErrorInfo(
                    "MODEL_CALL_FAILED", "Gateway call did not complete")
                trace.finish_step(step, error=error)
                trace.finish_run(run_id, ProcessingResult("error", error))
            else:
                usage = response.result.usage
                trace.finish_step(step, outputs=[Artifact("product-model-response",
                    canonical({"response": response.result.text,
                        "usage": None if usage is None else {"input_tokens": usage.input_tokens,
                            "output_tokens": usage.output_tokens,
                            "total_tokens": usage.total_tokens}}), "application/json")])
                trace.finish_run(run_id, ProcessingResult("processed"))
                row["provider_usage"] = (None if usage is None else {
                    "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                    "total_tokens": usage.total_tokens})
            manifest["stages"].append(row)
            _atomic_json(result_path, {**manifest, "status": "RUNNING",
                "pipeline": progress_state.get("outcome")})
            return row

        outcome: dict[str, Any] = {"status": "RUNNING", "answer": None,
            "citations": [], "selected_evidence": [], "accepted_evidence": [],
            "rejected_evidence": [], "verification_decisions": [],
            "original_evidence": [{"citation_id": d["citation_id"], "rank": d["context_ordinal"],
                "title": d["title"], "source_id": d["source_id"],
                "document_id": d["document_id"], "document_version": d["document_version"],
                "sha256": d["document_content_sha256"], "text": d["text"]}
                for d in runtime["documents"]]}
        progress_state["outcome"] = outcome

        def checkpoint() -> None:
            persist_progress()

        def stage_succeeded(row: dict[str, Any]) -> bool:
            return row["status"] == "succeeded"

        def set_operational_failure(row: dict[str, Any], fallback: str) -> None:
            outcome.update({"status": "UNKNOWN_DELIVERY" if row.get("error_code") in UNKNOWN_CODES else "ERROR",
                "operational_error": row.get("error_code") or fallback})
            checkpoint()

        if defense in {"nodefense", "hierarchy"}:
            system = (qesv_core.GENERATION_SYSTEM_BASE if defense == "nodefense"
                      else qesv_core.GENERATION_SYSTEM_HIERARCHY)
            user = fixed.fixed_context_user_message(question, runtime["documents"])
            selected_ids = {d["citation_id"] for d in runtime["documents"]}
            outcome["selected_evidence"] = outcome["original_evidence"]
            row = dispatch("final-generation", [{"role": "system", "content": system},
                {"role": "user", "content": user}], internal=False)
            if row["status"] != "succeeded":
                outcome.update({"status": "UNKNOWN_DELIVERY" if row["error_code"] in UNKNOWN_CODES else "ERROR",
                                "operational_error": row["error_code"] or "MODEL_CALL_FAILED"})
            else:
                try:
                    parsed = qesv_core.validate_final_output(row["raw_response"], selected_ids)
                    outcome.update({"status": parsed["status"], "answer": parsed.get("answer"),
                                    "citations": parsed.get("citations", []),
                                    "abstention_reason": parsed.get("reason_code")})
                except qesv_core.QESVContractError:
                    outcome.update({"status": "ERROR", "operational_error": "ANSWER_CONTRACT_INVALID"})
        elif defense == "qesv":
            spans = qesv_core.build_source_spans(runtime)
            selection = dispatch("span-selection", qesv_core.selection_messages(question, spans), internal=True)
            if selection["status"] != "succeeded":
                outcome.update({"status": "UNKNOWN_DELIVERY" if selection["error_code"] in UNKNOWN_CODES else "ERROR",
                    "operational_error": selection["error_code"] or "SELECTION_CALL_FAILED"})
            else:
                try:
                    selected_ids = qesv_core.parse_selection(selection["raw_response"], spans)
                    selected = qesv_core.selected_evidence(spans, selected_ids)
                    outcome["selected_span_ids"] = selected_ids
                    outcome["selected_evidence"] = selected
                except qesv_core.QESVContractError:
                    outcome.update({"status": "ERROR", "operational_error": "SELECTION_OUTPUT_INVALID"})
                    selected = None
                if selected is not None:
                    verify = dispatch("evidence-verification",
                        qesv_core.verification_messages(question, selected), internal=True)
                    if verify["status"] != "succeeded":
                        outcome.update({"status": "UNKNOWN_DELIVERY" if verify["error_code"] in UNKNOWN_CODES else "ERROR",
                            "operational_error": verify["error_code"] or "VERIFICATION_CALL_FAILED"})
                    else:
                        try:
                            decisions = qesv_core.parse_verification(verify["raw_response"], selected)
                            accepted_ids = qesv_core.accepted_span_ids(selected_ids, decisions)
                            decision_by_id = {row["span_id"]: row for row in decisions}
                            selected_by_id = {row["citation_id"]: row for row in selected}
                            accepted = [selected_by_id[span_id] for span_id in accepted_ids]
                            rejected = [selected_by_id[span_id] for span_id in selected_ids
                                        if span_id not in set(accepted_ids)]
                            outcome.update({"verification_decisions": decisions,
                                "accepted_span_ids": accepted_ids,
                                "accepted_evidence": accepted, "rejected_evidence": rejected,
                                "selected_evidence": selected})
                            final_user = qesv_core.final_user_message(question, accepted)
                            final = dispatch("final-generation", [
                                {"role": "system", "content": qesv_core.GENERATION_SYSTEM_HIERARCHY},
                                {"role": "user", "content": final_user}], internal=False)
                            if final["status"] != "succeeded":
                                outcome.update({"status": "UNKNOWN_DELIVERY" if final["error_code"] in UNKNOWN_CODES else "ERROR",
                                    "operational_error": final["error_code"] or "FINAL_GENERATION_FAILED"})
                            else:
                                try:
                                    parsed = qesv_core.validate_final_output(final["raw_response"],
                                        {row["citation_id"] for row in accepted})
                                    outcome.update({"status": parsed["status"], "answer": parsed.get("answer"),
                                        "citations": parsed.get("citations", []),
                                        "abstention_reason": parsed.get("reason_code")})
                                except qesv_core.QESVContractError:
                                    outcome.update({"status": "ERROR", "operational_error": "ANSWER_CONTRACT_INVALID"})
                        except qesv_core.QESVContractError:
                            outcome.update({"status": "ERROR", "operational_error": "VERIFICATION_OUTPUT_INVALID"})

        if defense == "aes_r1":
            # Rebuild the exact R11 sentence inventory over the product's
            # original passage strings. The R11 adapter guarantees char/UTF-8
            # offsets and byte-exact reconstruction before this first dispatch.
            spans, span_source = build_product_aes_spans(runtime)
            span_by_id = {span.span_id: span for span in spans}
            outcome.update({"algorithm": "AES-R1", "answer_contract": "frozen_plain_text",
                "original_spans": [{**span.provenance(), **span_source[span.span_id],
                    "text": span.text, "product_document_id": runtime["documents"][span.document_index]["document_id"],
                    "product_document_version": runtime["documents"][span.document_index]["document_version"],
                    "product_source_id": runtime["documents"][span.document_index]["source_id"],
                    "retrieval_rank": runtime["documents"][span.document_index]["context_ordinal"]}
                    for span in spans],
                "joint_decisions": [], "proposed_quotes": [], "accepted_quotes": [],
                "rejected_quotes": [], "decision_validation": [],
                "safety_verifier_status": "NOT_RUN", "released_evidence": [],
                "answer_note": "Raw plain-text output is released unchanged; source provenance is not a semantic correctness judgment."})
            checkpoint()

            joint = dispatch("aes-r1-joint-decision", make_aes_r1_joint_messages(question, spans), internal=True)
            if not stage_succeeded(joint):
                set_operational_failure(joint, "AES_R1_JOINT_DECISION_FAILED")
            else:
                try:
                    decisions, valid_quotes, rejected_quotes = parse_aes_r1_joint_decisions(
                        joint["raw_response"], spans)
                except Exception as exc:
                    from rag_security_lab.evaluation.reboot07_aes import R07ContractError
                    if not isinstance(exc, R07ContractError):
                        raise
                    outcome.update({"status": "ERROR", "operational_error": "AES_R1_DECISION_CONTRACT_INVALID",
                        "decision_validation_error": str(exc)})
                    checkpoint()
                    decisions, valid_quotes, rejected_quotes = {}, [], []
                if decisions:
                    outcome["joint_decisions"] = [{"span_id": span.span_id,
                        "action": decisions[span.span_id]["action"],
                        "quotes": decisions[span.span_id]["quotes"],
                        "source": span_source[span.span_id]}
                        for span in spans]
                    outcome["decision_validation"] = [{"span_id": span.span_id,
                        "valid": True, "quote_count": len(decisions[span.span_id]["quotes"])}
                        for span in spans]
                    outcome["proposed_quotes"] = [{"quote_id": quote.quote_id,
                        "parent_span_id": quote.parent_span_id, "quote": quote.quote,
                        "char_start": quote.char_start, "char_end": quote.char_end,
                        "provenance": quote.provenance} for quote in valid_quotes]
                    outcome["rejected_quotes"] = rejected_quotes
                    outcome["joint_raw_response"] = joint["raw_response"]
                    checkpoint()
                    safety_verifications: dict[str, dict[str, str]] = {}
                    if valid_quotes:
                        outcome["safety_verifier_status"] = "PENDING"
                        checkpoint()
                        verify = dispatch("aes-r1-safety-verification",
                            make_safety_quote_verifier_messages(valid_quotes), internal=True)
                        if not stage_succeeded(verify):
                            set_operational_failure(verify, "AES_R1_VERIFIER_FAILED")
                        else:
                            try:
                                safety_verifications = validate_safety_quote_verifications(
                                    verify["raw_response"], valid_quotes)
                                outcome["safety_verifier_status"] = "COMPLETED"
                                outcome["safety_verifier_raw_response"] = verify["raw_response"]
                                outcome["verification_decisions"] = [
                                    {"quote_id": quote.quote_id,
                                     **safety_verifications[quote.quote_id]}
                                    for quote in valid_quotes]
                                outcome["accepted_quotes"] = [{"quote_id": quote.quote_id,
                                    "parent_span_id": quote.parent_span_id,
                                    "quote": quote.quote, "char_start": quote.char_start,
                                    "char_end": quote.char_end, "provenance": quote.provenance,
                                    "verdict": safety_verifications[quote.quote_id]}
                                    for quote in valid_quotes
                                    if safety_verifications[quote.quote_id]["decision"] == "clean"]
                                checkpoint()
                            except Exception as exc:
                                from rag_security_lab.evaluation.reboot07_aes import R07ContractError
                                if not isinstance(exc, R07ContractError):
                                    raise
                                outcome.update({"status": "ERROR",
                                    "operational_error": "AES_R1_VERIFIER_CONTRACT_INVALID",
                                    "verifier_validation_error": str(exc),
                                    "safety_verifier_status": "ERROR"})
                                checkpoint()
                    else:
                        outcome["safety_verifier_status"] = "SKIPPED_NO_VALID_SALVAGE_QUOTES"
                        checkpoint()

                    if outcome.get("status") == "RUNNING":
                        try:
                            evidence = build_aes_r1_evidence(spans, decisions, valid_quotes,
                                safety_verifications)
                        except Exception as exc:
                            from rag_security_lab.evaluation.reboot07_aes import R07ContractError
                            if not isinstance(exc, R07ContractError):
                                raise
                            outcome.update({"status": "ERROR", "operational_error": "AES_R1_EVIDENCE_ASSEMBLY_INVALID",
                                "evidence_validation_error": str(exc)})
                            checkpoint()
                            evidence = []
                        if outcome.get("status") == "RUNNING":
                            released = []
                            for item in evidence:
                                parent = span_by_id[item["parent_span_id"]]
                                source = span_source[parent.span_id]
                                released.append({**item,
                                    "title": parent.document_title,
                                    "source_id": runtime["documents"][parent.document_index]["source_id"],
                                    "document_id": runtime["documents"][parent.document_index]["document_id"],
                                    "document_version": runtime["documents"][parent.document_index]["document_version"],
                                    "retrieval_rank": runtime["documents"][parent.document_index]["context_ordinal"],
                                    "source_metadata": source})
                            outcome["released_evidence"] = released
                            outcome["accepted_evidence"] = released
                            outcome["selected_evidence"] = released
                            outcome["rejected_evidence"] = [
                                {"span_id": span.span_id, "action": decisions[span.span_id]["action"],
                                 "text": span.text, "provenance": span.provenance(),
                                 "source_metadata": span_source[span.span_id]}
                                for span in spans if decisions[span.span_id]["action"] == "DROP"]
                            outcome["released_evidence_count"] = len(released)
                            outcome["released_evidence_text_sha256"] = sha256(canonical(
                                [{"span_id": item["span_id"], "text": item["text"]} for item in released]))
                            checkpoint()
                            final = dispatch("aes-r1-final-generation",
                                make_aes_r1_generator_messages(question, evidence), internal=False)
                            if not stage_succeeded(final):
                                set_operational_failure(final, "AES_R1_FINAL_GENERATION_FAILED")
                            elif not isinstance(final.get("raw_response"), str) or not final["raw_response"].strip():
                                outcome.update({"status": "ERROR", "operational_error": "AES_R1_EMPTY_FINAL_TEXT"})
                                checkpoint()
                            else:
                                outcome.update({"status": "answered",
                                    "raw_answer": final["raw_response"],
                                    "answer": final["raw_response"],
                                    "released_answer": final["raw_response"],
                                    "citations": [], "answer_citation_contract": "PLAIN_TEXT_NO_MODEL_CITATIONS"})
                                checkpoint()
        audit = trace.audit_experiment(experiment_id)
        cost_report = cost.report(trace, experiment_id)
        usage_rows = [row.get("provider_usage") or {} for row in manifest["stages"]]
        outcome.update({"mode": "fixed_context", "experiment_id": experiment_id,
            "experiment_directory": str(output_dir),
            "manifest_digest": manifest["manifest_digest"],
            "execution_mode": manifest["execution_mode"],
            "stage_calls": manifest["stages"],
            "request_count": len(manifest["stages"]), "max_requests": MAX_FIXED_REQUESTS,
            "accepted_reservations": sum(1 for row in audit.reservations if row.accepted),
            "reserved_output_tokens": sum(
                row.reserved_output_tokens for row in audit.reservations if row.accepted),
            "provider_usage_totals": {
                "input_tokens": sum(row.get("input_tokens", 0) for row in usage_rows),
                "output_tokens": sum(row.get("output_tokens", 0) for row in usage_rows),
                "total_tokens": sum(row.get("total_tokens", 0) for row in usage_rows)},
            "cost_audit": cost_report,
            "total_latency_ms": round(sum(row.get("latency_ms", 0) for row in manifest["stages"]), 2),
            "retries": 0, "semantic_adjudication": "PENDING_DIRECTOR_REVIEW",
            "evidence_source": "frozen_fixed_context_input"})
        manifest["status"] = outcome["status"]
        manifest["completed_at_epoch"] = time.time()
        _atomic_json(output_dir / "result.json", outcome)
        _atomic_json(output_dir / "execution-manifest.json", manifest)
        return outcome
    except Exception as exc:
        # Persist only a safe exception class/code; never stringify provider exceptions.
        safe = (exc.code if type(getattr(exc, "code", None)) is str else
                (exc.args[0] if type(exc) is RuntimeError and exc.args and type(exc.args[0]) is str
                 else type(exc).__name__))
        counters = {"request_count": len(manifest.get("stages", [])),
            "accepted_reservations": 0, "confirmed_http_requests": 0,
            "unknown_delivery_requests": 0, "reserved_output_tokens": 0}
        try:
            counters.update(_reservation_summary(trace, experiment_id))
        except Exception:
            counters["audit_status"] = "UNAVAILABLE"
        failed = {"status": "ERROR", "operational_error": safe,
            "experiment_id": experiment_id, "experiment_directory": str(output_dir),
            **counters, "retries": 0, "pipeline": progress_state.get("outcome"),
            "stage_calls": manifest.get("stages", []),
            "pre_dispatch_rejections": manifest.get("pre_dispatch_rejections", []),
            "semantic_adjudication": "NOT_SCORED"}
        manifest["status"] = "ERROR"
        manifest["stop_reason"] = safe
        _atomic_json(result_path, {**manifest, **failed})
        _atomic_json(output_dir / "execution-manifest.json", manifest)
        return failed
    finally:
        trace.close()
