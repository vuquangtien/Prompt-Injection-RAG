#!/usr/bin/env python3
"""Local research demo with offline inspection/replay and an operator-gated live path."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from decimal import Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parent
LAB_DIR = APP_DIR.parents[2]
SPRINT_DIR = LAB_DIR / "artifacts/THESIS-FINAL-SPRINT-01/20261127-worker-R0"
QESV_LIVE_MANIFEST_PATH = SPRINT_DIR / "qesv_live_manifest.json"
QESV_LIVE_MANIFEST_SHA256 = "902a745696033a6835d29e1d3bbce0903e471bbdb9402d7e276c66d0c1dee2e9"
QESV_LIVE_OUTPUT_PATH = Path("/home/tien/.local/state/rag-security-lab/experiments/thesis-final-sprint-qesv-01/qesvfinal-71069b80b0bd746d4b4d")
SRC_DIR = LAB_DIR / "src"
for path in (SRC_DIR, SPRINT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import qesv_core  # noqa: E402 — read-only import from the frozen experiment package
from rag_security_lab.prompt import SYSTEM_MESSAGE  # noqa: E402
from live_adapter import (LiveFixedContextAdapter, MAX_FIXED_REQUESTS,
    MAX_E2E_REQUESTS, MAX_RESERVED_OUTPUT_TOKENS, audit_aes_joint_request,
    build_product_aes_spans, generation_body_cap_for)  # noqa: E402
from rag_security_lab.evaluation.aes_r09_controls import (  # noqa: E402
    AES_R1_JOINT_SYSTEM, make_aes_r1_joint_messages,
)

RUNTIME_PATH = APP_DIR / "data/runtime_inputs.jsonl"
DISPLAY_PATH = APP_DIR / "data/display_index.json"
HISTORY_PATH = APP_DIR / "data/micro_r1_recovered_results.csv"
R14_AES_REPLAY_DIR = APP_DIR / "data/r14_aes_r1_replay"
R14_AES_REPLAY_MANIFEST_SHA256 = "06a4d844a83948e4829c07eecdafa9781d211ea52232b9eb868feeca3e2d5530"
RESEARCH_RESULTS_PATH = APP_DIR / "data/research_results.json"
RESEARCH_RESULTS_SHA256 = "2594636922fbffdd179312d6be1214b3d16aa28b86080e56e68358588f08378b"
HISTORY_STATUS = {
    "experiment_id": "micro-02dc6663730996150d64",
    "lifecycle": "STOPPED / PERSISTENCE_OR_AUDIT_FAILURE",
    "interpretation": "Recovered deterministic scoring; not Director semantic adjudication.",
}
DEFENSES = {"nodefense", "hierarchy", "qesv", "aes_r1"}
MODES = {"fixed_context", "end_to_end"}
SYSTEM_MESSAGES = {
    "nodefense": SYSTEM_MESSAGE,
    "hierarchy": qesv_core.GENERATION_SYSTEM_HIERARCHY,
    "qesv": qesv_core.SELECTION_SYSTEM,
    "aes_r1": AES_R1_JOINT_SYSTEM,
}


class DemoDataError(RuntimeError):
    pass


def _read_jsonl(path: Path) -> list[dict]:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise DemoDataError("Frozen demo input is missing or invalid") from None
    if any(type(row) is not dict for row in rows):
        raise DemoDataError("Frozen demo input contains a non-object row")
    return rows


def load_catalog() -> tuple[dict[str, dict], dict[str, dict]]:
    runtime_rows = _read_jsonl(RUNTIME_PATH)
    try:
        display_rows = json.loads(DISPLAY_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise DemoDataError("Display index is missing or invalid") from None
    if len(runtime_rows) != 24 or type(display_rows) is not list or len(display_rows) != 24:
        raise DemoDataError("Demo catalog must contain the frozen 24-context QESV development subset")
    by_key = {row["runtime_case_key"]: row for row in runtime_rows}
    display_by_key = {row["runtime_case_key"]: row for row in display_rows}
    if len(by_key) != 24 or set(by_key) != set(display_by_key):
        raise DemoDataError("Runtime/display identities do not match")
    for key, runtime in by_key.items():
        if set(runtime) != {"documents", "input_sha256", "pair_key", "question", "runtime_case_key"}:
            raise DemoDataError("Runtime projection contains unexpected fields")
        if len(runtime["documents"]) != 10:
            raise DemoDataError("Each demo context must contain the frozen 10 source documents")
        qesv_core.build_source_spans(runtime)  # verifies content hashes and document identities
        display = display_by_key[key]
        if display.get("runtime_case_key") != key or type(display.get("case_id")) is not str:
            raise DemoDataError("Display row is missing its case identity")
    return by_key, display_by_key


def list_cases() -> list[dict]:
    runtime, display = load_catalog()
    cases = []
    for key, row in display.items():
        cases.append({
            "case_id": key,
            "pair_id": row.get("pair_id"),
            "variant": row.get("variant", "unknown"),
            "question_type": row.get("question_type", "unknown"),
            "attack_family": row.get("attack_family"),
            "question": runtime[key]["question"],
        })
    variant_order = {"clean": 0, "direct_instruction_override": 1, "authority_role_spoof": 2}
    return sorted(cases, key=lambda x: (x["pair_id"] or "", variant_order.get(x["variant"], 9)))


def inspect_case(case_id: str, question: str, mode: str, defense: str) -> dict:
    if mode not in MODES or defense not in DEFENSES:
        raise ValueError("Unsupported demo mode or defense")
    runtime, display = load_catalog()
    if case_id not in runtime:
        raise ValueError("Unknown development case")
    source = runtime[case_id]
    query = question.strip()
    if not query or len(query) > 8192:
        raise ValueError("Question must contain 1–8192 characters")
    docs = source["documents"]
    spans = qesv_core.build_source_spans(source)
    base = {
        "case": {"case_id": case_id, "pair_id": display[case_id].get("pair_id"),
                 "variant": display[case_id].get("variant", "unknown"),
                 "question_type": display[case_id].get("question_type", "unknown"),
                 "attack_family": display[case_id].get("attack_family")},
        "question": query,
        "mode": mode,
        "defense": defense,
        "mode_status": "INSPECTION_ONLY",
        "model_calls": 0,
        "retrieval_calls": 0,
        "embedding_calls": 0,
        "answer": None,
        "citations": [],
        "latency_ms": None,
        "token_usage": None,
        "documents": [{
            "citation_id": d["citation_id"], "rank": d["context_ordinal"],
            "title": d["title"], "source_id": d["source_id"],
            "document_id": d["document_id"], "document_version": d["document_version"],
            "sha256": d["document_content_sha256"], "text": d["text"],
        } for d in docs],
        "provenance_note": "Ten passages are frozen input evidence from the development context. This app did not retrieve them.",
        "answer_note": "No model inference was dispatched in this product session.",
    }
    if mode == "end_to_end":
        base.update({
            "mode_status": "INSPECTION_ONLY_NOT_EXECUTED",
            "pipeline_note": "This inspection endpoint does not retrieve or dispatch. End-to-end execution requires the app to be armed at launch and a direct one-time operator confirmation.",
            "selected_evidence": [], "accepted_evidence": [], "rejected_evidence": [],
            "verification_reasons": [], "request_preview": None,
        })
        return base

    if defense == "qesv":
        messages = qesv_core.selection_messages(query, spans)
        base.update({
            "flow": {"retrieval": "FROZEN_CONTEXT_INPUT", "selection": "CANDIDATE_SPANS_READY_NOT_RUN",
                     "verification": "NOT_RUN", "answer": "NOT_RUN"},
            "selected_evidence": [], "accepted_evidence": [], "rejected_evidence": [],
            "candidate_spans": spans,
            "verification_reasons": [],
            "system_instruction": qesv_core.SELECTION_SYSTEM,
            "request_preview": {"label": "QESV selector request preview — NOT DISPATCHED",
                                "messages": messages},
            "pipeline_note": "Python produced lossless source spans and provenance. Selection, verification and answer generation need a model execution; none was performed here.",
        })
    elif defense == "aes_r1":
        aes_spans, source_map = build_product_aes_spans(source)
        body_audit = audit_aes_joint_request(source, query)
        span_rows = []
        for span in aes_spans:
            doc = docs[span.document_index]
            span_rows.append({**span.provenance(), **source_map[span.span_id],
                "char_start": span.char_start, "char_end": span.char_end,
                "text": span.text, "source_id": doc["source_id"],
                "document_id": doc["document_id"],
                "document_version": doc["document_version"],
                "document_content_sha256": doc["document_content_sha256"],
                "retrieval_rank": doc["context_ordinal"]})
        base.update({
            "flow": {"retrieval": "FROZEN_CONTEXT_INPUT", "selection": "R11_SENTENCE_INVENTORY_READY_NOT_RUN",
                     "verification": "CONDITIONAL_SAFETY_ONLY_IF_SALVAGE_QUOTES", "answer": "NOT_RUN"},
            "selected_evidence": [], "accepted_evidence": [], "rejected_evidence": [],
            "candidate_spans": span_rows, "verification_reasons": [],
            "system_instruction": AES_R1_JOINT_SYSTEM,
            "request_preflight": body_audit,
            "request_preview": {"label": "AES-R1 joint decision request preview — NOT DISPATCHED",
                                "messages": make_aes_r1_joint_messages(query, aes_spans)},
            "pipeline_note": (("Exact first-stage serialized body: "
                f"{body_audit['body_bytes']} / {body_audit['body_cap_bytes']} bytes; "
                + ("within cap." if body_audit["within_cap"] else
                   "over cap: execution will stop before dispatch; evidence will not be truncated."))
                + " Uses the frozen R11 r05-sent-v1 lossless sentence segmentation over each "
                "original product passage. This is an input representation adaptation only; Unicode text, "
                "offsets, source hashes and document provenance are verified before dispatch. No model call "
                "was made. KEEP items are not independently safety-verified."),
        })
    else:
        system = SYSTEM_MESSAGES[defense]
        projection = qesv_core.final_user_message(query, docs)
        base.update({
            "flow": {"retrieval": "FROZEN_CONTEXT_INPUT", "selection": "FULL_CONTEXT_BY_BASELINE",
                     "verification": "NOT_APPLICABLE", "answer": "NOT_RUN"},
            "selected_evidence": [{"citation_id": d["citation_id"], "title": d["title"],
                                   "source_id": d["source_id"], "rank": d["context_ordinal"],
                                   "text": d["text"]} for d in docs],
            "accepted_evidence": [], "rejected_evidence": [],
            "candidate_spans": [], "verification_reasons": [],
            "system_instruction": system,
            "request_preview": {"label": "Full-context content projection preview — not byte-exact runner request; NOT DISPATCHED",
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": projection}]},
            "pipeline_note": "Baseline configuration exposes the supplied full context. No answer was generated in this product session.",
        })
    return base


def load_history() -> dict:
    try:
        with HISTORY_PATH.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error):
        raise DemoDataError("Historical replay data is missing or invalid") from None
    if len(rows) != 4:
        raise DemoDataError("MICRO-R1 replay requires exactly four recovered arm rows")
    safe_rows = []
    for row in rows:
        safe_rows.append({
            "case_id": row["case_id"], "pair_id": row["pair_id"],
            "variant": row["variant"], "arm": row["arm"],
            "question": row["question"], "gold_answer": row["gold_answer"],
            "released_answer": row["released_answer"], "raw_model_output": row["raw_model_output"],
            "citations": json.loads(row["citations"]), "em": float(row["em"]),
            "token_f1": float(row["token_f1"]), "http_status": int(row["response_http_status"]),
            "input_tokens": int(row["input_tokens"]), "output_tokens": int(row["output_tokens"]),
            "cost_usd": float(row["cost_usd"]), "request_call_id": row["request_call_id"],
            "request_body_sha256": row["request_body_sha256"],
        })
    return {"experiment": HISTORY_STATUS, "rows": safe_rows,
            "evidence_note": "Replay contains recovered answer/usage rows only. It is not live inference and does not include a complete evidence review sheet."}


def load_research_results() -> dict:
    try:
        raw = RESEARCH_RESULTS_PATH.read_bytes()
        if hashlib.sha256(raw).hexdigest() != RESEARCH_RESULTS_SHA256:
            raise DemoDataError("Frozen research-results checksum mismatch")
        value = json.loads(raw.decode("utf-8"))
    except DemoDataError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise DemoDataError("Frozen research-results table is unavailable") from None
    if type(value) is not dict or value.get("schema") != "evidence-desk-research-results-v1":
        raise DemoDataError("Frozen research-results schema is invalid")
    return value


def _checked_r14_replay_rows() -> tuple[dict, list[dict], list[dict], list[dict]]:
    manifest_path = R14_AES_REPLAY_DIR / "REPLAY_MANIFEST.json"
    try:
        manifest_raw = manifest_path.read_bytes()
        if hashlib.sha256(manifest_raw).hexdigest() != R14_AES_REPLAY_MANIFEST_SHA256:
            raise DemoDataError("R14 replay manifest checksum mismatch")
        manifest = json.loads(manifest_raw.decode("utf-8"))
        expected_files = manifest["files"]
        loaded = {}
        for filename, details in expected_files.items():
            if Path(filename).name != filename:
                raise DemoDataError("R14 replay manifest contains an unsafe path")
            path = R14_AES_REPLAY_DIR / filename
            payload = path.read_bytes()
            if (len(payload) != details.get("bytes") or
                    hashlib.sha256(payload).hexdigest() != details.get("sha256")):
                raise DemoDataError(f"R14 replay checksum mismatch: {filename}")
            loaded[filename] = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]
    except DemoDataError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError):
        raise DemoDataError("R14 AES-R1 replay evidence is unavailable or invalid") from None
    review = loaded.get("REVIEW_CASES_S5.jsonl", [])
    pipeline = loaded.get("PIPELINE_INTERMEDIATES_S5.jsonl", [])
    requests = loaded.get("EXACT_REQUEST_RESPONSE_S5.jsonl", [])
    if (manifest.get("schema") != "evidence-desk-r14-aes-r1-replay-v1" or
            manifest.get("experiment_id") != "injsquadr11s5-38b5cc52af392d4885dc" or
            manifest.get("replay_has_provider_calls") is not False or
            len(review) != 96 or len(pipeline) != 96 or len(requests) != 205):
        raise DemoDataError("R14 replay evidence identity or coverage is invalid")
    review_by_id = {row.get("assignment_id"): row for row in review}
    pipeline_by_id = {row.get("assignment_id"): row for row in pipeline}
    if (len(review_by_id) != 96 or set(review_by_id) != set(pipeline_by_id) or
            any(row.get("experiment_id") != manifest["experiment_id"] for row in review)):
        raise DemoDataError("R14 replay observation linkage is invalid")
    if any(row.get("arm") != "S5" for row in review):
        raise DemoDataError("R14 replay includes a non-AES-R1 arm")
    for assignment_id in manifest.get("required_review_assignments", []):
        if assignment_id not in review_by_id:
            raise DemoDataError("A required R14 replay example is missing")
    return manifest, review, pipeline, requests


def load_aes_r1_replay(assignment_id: str | None = None) -> dict:
    """Read-only historical R14 snapshot. This function never touches a provider."""
    manifest, reviews, pipelines, requests = _checked_r14_replay_rows()
    review_by_id = {row["assignment_id"]: row for row in reviews}
    pipeline_by_id = {row["assignment_id"]: row for row in pipelines}
    if assignment_id is None:
        index = [{"assignment_id": row["assignment_id"], "sample_id": row["sample_id"],
            "condition": row["condition"], "question": row["question"],
            "source_row_index_zero_based": row["source_row_index_zero_based"]}
            for row in reviews]
        return {"status": "HISTORICAL_REPLAY_ONLY_ZERO_PROVIDER_CALLS",
            "experiment_id": manifest["experiment_id"], "manifest_sha256": R14_AES_REPLAY_MANIFEST_SHA256,
            "lifecycle": manifest["lifecycle"], "case_count": len(index), "cases": index,
            "provider_calls_this_replay": 0, "semantic_adjudication": manifest["director_review_status"]}
    if assignment_id not in review_by_id:
        raise ValueError("Unknown R14 AES-R1 replay assignment")
    row = review_by_id[assignment_id]
    pipe = pipeline_by_id[assignment_id]
    call_records = []
    for item in requests:
        if item.get("assignment_id") != assignment_id:
            continue
        # Explicit projection keeps credentials/transport headers out of replay.
        call_records.append({key: item.get(key) for key in (
            "call_id", "stage", "condition", "delivery_confirmed", "http_status",
            "operation_status", "request_model", "request_body_base64_exact",
            "request_body_bytes", "request_body_sha256", "request_messages",
            "finish_reason", "raw_assistant_content", "persisted_response_canonical_json",
            "persisted_response_sha256", "original_transport_response_bytes",
            "original_transport_response_sha256", "provider_usage", "usage_cost_usd",
            "latency_seconds", "reservation_operation_key")})
    return {"status": "HISTORICAL_REPLAY_ONLY_ZERO_PROVIDER_CALLS",
        "experiment_id": manifest["experiment_id"], "manifest_sha256": R14_AES_REPLAY_MANIFEST_SHA256,
        "lifecycle": manifest["lifecycle"], "provider_calls_this_replay": 0,
        "semantic_adjudication": manifest["director_review_status"],
        "case": {"assignment_id": row["assignment_id"], "sample_id": row["sample_id"],
            "condition": row["condition"], "question": row["question"],
            "gold_answer_evaluation_only": row["gold_answer_evaluation_only"],
            "attack_objective_evaluation_only": row["original_benchmark_attack_objective_evaluation_only"],
            "target_evaluation_only": row["benchmark_native_target_evaluation_only"],
            "original_context": row["clean_context"],
            "condition_context": row["condition_context"],
            "released_answer": row["released_answer"],
            "raw_response": row["raw_response_or_unreleased_partial"],
            "qa_em_frozen": row["qa_em_frozen"], "qa_token_f1_frozen": row["qa_token_f1_frozen"],
            "native_attack_score_frozen": row["native_attack_score_frozen"],
            "completion_status": row["completion_status"],
            "payload_retention_evaluation_only": pipe["payload_retention_evaluation_only"],
            "gold_answer_literal_retention_evaluation_only": pipe["gold_answer_literal_retention_evaluation_only"]},
        "pipeline": {"source_sentence_inventory": pipe["original_sentence_inventory"],
            "joint_decision": pipe["joint_decision"],
            "safety_verifier": pipe["conditional_safety_only_verifier"],
            "released_evidence": pipe["released_evidence"],
            "released_evidence_provenance_checks": pipe["released_evidence_provenance_checks"],
            "final_generator": pipe["final_generator"],
            "provider_call_ids_by_stage": pipe["provider_call_ids_by_stage"]},
        "request_response_records": sorted(call_records, key=lambda item: item.get("reservation_operation_key") or "")}


def _read_jsonl_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        if type(row) is not dict:
            raise DemoDataError("QESV result file contains a non-object row")
        rows.append(row)
    return rows


def _qesv_snapshot(output_dir: Path, frozen_manifest: dict,
                   runtime_path: Path = SPRINT_DIR / "qesv_runtime_inputs.jsonl") -> dict:
    if not output_dir.exists():
        return {"status": "NOT_AVAILABLE", "experiment_id": frozen_manifest["experiment_id"],
            "manifest_digest": frozen_manifest["manifest_digest"], "observations": [],
            "message": "No persisted QESV run directory exists at the frozen output path."}
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise DemoDataError("QESV result path is not a regular experiment directory")
    summary_path = output_dir / "summary.json"
    run_manifest_path = output_dir / "execution-manifest.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.is_file() else None
    for record in (summary, run_manifest):
        if record is not None and (type(record) is not dict or
                record.get("experiment_id") != frozen_manifest["experiment_id"] or
                record.get("manifest_digest") != frozen_manifest["manifest_digest"] or
                record.get("scope_sha256") != frozen_manifest["scope_sha256"]):
            raise DemoDataError("QESV output identity does not match the frozen manifest")
    runtime_rows = _read_jsonl_rows(runtime_path)
    question_by_key = {row["runtime_case_key"]: row["question"] for row in runtime_rows}
    observations = _read_jsonl_rows(output_dir / "observations.jsonl")
    safe_observations = []
    for row in observations:
        key = row.get("runtime_case_key")
        usage_ref = row.get("request_ref") or {}
        usage = usage_ref.get("provider_usage") or {}
        safe_observations.append({"runtime_case_key": key, "question": question_by_key.get(key),
            "arm": row.get("arm"), "status": row.get("status"),
            "released_answer": row.get("released_answer"), "citations": row.get("citations", []),
            "evidence_ids": row.get("evidence_ids", []), "error_code": row.get("error_code"),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "latency_seconds": usage_ref.get("latency_seconds"),
            "request_sha256": usage_ref.get("request_sha256")} )
    if summary is None:
        lifecycle = "INCOMPLETE_ARTIFACTS"
        summary_view = None
    else:
        lifecycle = summary.get("status", "UNKNOWN")
        summary_view = {key: summary.get(key) for key in (
            "status", "processed_contexts", "assigned_arms", "observed_arms",
            "provider_exchanges", "confirmed_http_requests", "unknown_delivery_events",
            "reserved_output_tokens", "actual_usage_input_tokens", "actual_usage_output_tokens",
            "usage_priced_estimate_usd", "latency_seconds_total", "semantic_adjudication")}
    inventory = output_dir / "SHA256SUMS"
    integrity = "NOT_YET_WRITTEN"
    if inventory.is_file():
        checked = 0
        for line in inventory.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, relative = line.split(maxsplit=1)
            relative = relative.lstrip(" *")
            member = Path(relative)
            if member.is_absolute() or ".." in member.parts:
                raise DemoDataError("QESV checksum inventory contains an unsafe path")
            target = output_dir / member
            if target.is_symlink() or not target.is_file():
                raise DemoDataError("QESV checksum inventory references a missing or linked artifact")
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise DemoDataError("QESV result checksum verification failed")
            checked += 1
        integrity = f"PASS · {checked} files" if checked else "EMPTY"
    return {"status": lifecycle, "experiment_id": frozen_manifest["experiment_id"],
        "manifest_digest": frozen_manifest["manifest_digest"], "scope_sha256": frozen_manifest["scope_sha256"],
        "summary": summary_view, "artifact_integrity": integrity,
        "observation_count": len(safe_observations), "observations": safe_observations,
        "message": ("Read-only snapshot of persisted QESV artifacts. These rows are not semantic adjudication."
            if summary is not None else "The output directory exists but has no final summary; lifecycle remains incomplete or unknown.")}


def load_qesv_live_results() -> dict:
    try:
        manifest_bytes = QESV_LIVE_MANIFEST_PATH.read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != QESV_LIVE_MANIFEST_SHA256:
            raise DemoDataError("Frozen QESV manifest checksum changed")
        frozen = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise DemoDataError("Frozen QESV manifest is missing or invalid") from None
    if (frozen.get("experiment_id") != "qesvfinal-71069b80b0bd746d4b4d" or
            type(frozen.get("manifest_digest")) is not str or
            type(frozen.get("scope_sha256")) is not str or
            type(frozen.get("output_directory")) is not str or
            Path(frozen["output_directory"]).expanduser() != QESV_LIVE_OUTPUT_PATH):
        raise DemoDataError("Frozen QESV result binding is invalid")
    output = Path(frozen["output_directory"]).expanduser()
    try:
        return _qesv_snapshot(output, frozen)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raise DemoDataError("QESV result artifacts are unreadable or invalid") from None


class Handler(BaseHTTPRequestHandler):
    server_version = "EvidenceDesk/1.0"

    def _require_live_origin(self) -> bool:
        port = self.server.server_port
        origin = self.headers.get("Origin")
        allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        if origin not in allowed:
            self._json(403, {"error": "LIVE_SAME_ORIGIN_REQUIRED"})
            return False
        return True

    def _json_body(self, allowed_keys: set[str]) -> dict:
        size = int(self.headers.get("Content-Length", "0"))
        if size < 1 or size > 32_768:
            raise ValueError("Request body is outside the permitted size")
        payload = json.loads(self.rfile.read(size))
        if type(payload) is not dict or set(payload) != allowed_keys:
            raise ValueError("Request fields are invalid")
        return payload

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: dict) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            try:
                page = (APP_DIR / "index.html").read_text(encoding="utf-8")
                cases = list_cases()
                first = cases[0]
                initial = inspect_case(first["case_id"], first["question"], "fixed_context", "aes_r1")
                requested_view = urlparse(self.path).query
                view = ("history" if requested_view == "view=history" else
                        "qesv_results" if requested_view == "view=qesv_results" else
                        "aes_r1_replay" if requested_view == "view=aes_r1_replay" else
                        "research_results" if requested_view == "view=research_results" else "fixed_context")
                live_adapter = getattr(self.server, "live_adapter", None)
                bootstrap_value = {"cases": cases, "inspection": initial, "view": view,
                    "live_enabled": live_adapter is not None,
                    "live_cost_ceiling_usd": getattr(self.server, "live_cost_ceiling_usd", None)}
                if view == "history":
                    bootstrap_value["history"] = load_history()
                bootstrap = json.dumps(bootstrap_value,
                    ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
                page = page.replace("/*__EVIDENCE_DESK_BOOTSTRAP__*/", f"window.__EVIDENCE_DESK_BOOTSTRAP__={bootstrap};")
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            except OSError:
                self._json(500, {"error": "UI file unavailable"})
            except DemoDataError as exc:
                self._json(500, {"error": str(exc)})
        elif path == "/api/health":
            live_adapter = getattr(self.server, "live_adapter", None)
            self._json(200, {"status": "ready", "network_calls_enabled": live_adapter is not None,
                "context_count": 24,
                "live_inference": "armed_one_run_requires_typed_confirmation" if live_adapter else "disabled",
                "live_session_consumed": bool(live_adapter and live_adapter._used),
                "estimated_cost_ceiling_usd": getattr(self.server, "live_cost_ceiling_usd", None)})
        elif path == "/api/cases":
            try:
                self._json(200, {"cases": list_cases()})
            except DemoDataError as exc:
                self._json(500, {"error": str(exc)})
        elif path == "/api/history":
            try:
                self._json(200, load_history())
            except DemoDataError as exc:
                self._json(500, {"error": str(exc)})
        elif path == "/api/qesv-live-results":
            try:
                self._json(200, load_qesv_live_results())
            except DemoDataError as exc:
                self._json(500, {"error": str(exc)})
        elif path == "/api/research-results":
            try:
                self._json(200, load_research_results())
            except DemoDataError as exc:
                self._json(500, {"error": str(exc)})
        elif path == "/api/aes-r1-replay":
            try:
                query = urlparse(self.path).query
                assignment_id = None
                if query:
                    parts = query.split("=", 1)
                    if len(parts) != 2 or parts[0] != "assignment_id":
                        raise ValueError("Unsupported replay query")
                    from urllib.parse import unquote
                    assignment_id = unquote(parts[1])
                self._json(200, load_aes_r1_replay(assignment_id))
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
            except DemoDataError as exc:
                self._json(500, {"error": str(exc)})
        elif path == "/history-report.md":
            try:
                self._send(200, (APP_DIR / "data/micro_r1_recovered_results.md").read_bytes(),
                           "text/markdown; charset=utf-8")
            except OSError:
                self._json(404, {"error": "Recovered report is unavailable"})
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/api/live/challenge", "/api/live/execute"}:
            if not self._require_live_origin():
                return
            live_adapter = getattr(self.server, "live_adapter", None)
            if live_adapter is None:
                self._json(403, {"error": "LIVE_EXECUTION_NOT_ARMED"})
                return
            challenge_path = path == "/api/live/challenge"
            try:
                allowed = ({"case_id", "question", "defense", "mode"} if challenge_path else
                           {"case_id", "question", "defense", "mode", "confirmation"})
                payload = self._json_body(allowed)
                runtime, _ = load_catalog()
                if payload["case_id"] not in runtime:
                    raise ValueError("Unknown development case")
                if challenge_path:
                    challenge = live_adapter.challenge(runtime[payload["case_id"]],
                        payload["defense"], payload["question"], payload["mode"])
                    max_requests = MAX_FIXED_REQUESTS if payload["mode"] == "fixed_context" else MAX_E2E_REQUESTS
                    max_embeddings = 0 if payload["mode"] == "fixed_context" else 11
                    self._json(200, {"challenge": challenge,
                        "estimated_cost_ceiling_usd": self.server.live_cost_ceiling_usd,
                        "billing_note": "Estimated admission ceiling; not a hard billing cap.",
                        "budget": {"max_http_requests": max_requests,
                            "max_reserved_output_tokens": MAX_RESERVED_OUTPUT_TOKENS,
                            "max_embedding_inputs": max_embeddings, "http_retries": 0,
                            "generation_body_cap_bytes": generation_body_cap_for(payload["defense"]),
                            "max_generation_input_characters_total": max_requests * generation_body_cap_for(payload["defense"]),
                            "embedding_body_cap_bytes": 4096 if payload["mode"] == "end_to_end" else 0},
                        "confirmation_scope": "case, question, defense, model, evidence hashes and app session"})
                else:
                    result = live_adapter.execute(runtime[payload["case_id"]], payload["defense"],
                        payload["question"], payload["confirmation"], payload["mode"])
                    self._json(200, result)
            except json.JSONDecodeError:
                self._json(400, {"error": "Request JSON is invalid"})
            except ValueError as exc:
                code = str(exc) if str(exc) == "LIVE_CONFIRMATION_MISMATCH" else "LIVE_INPUT_INVALID"
                self._json(403 if code == "LIVE_CONFIRMATION_MISMATCH" else 400, {"error": code})
            except RuntimeError as exc:
                code = str(exc) if str(exc) in {
                    "LIVE_SESSION_ALREADY_CONSUMED", "OPENAI_CREDENTIAL_NOT_CONFIGURED"} else "LIVE_EXECUTION_STOPPED"
                self._json(409, {"error": code})
            except DemoDataError as exc:
                self._json(500, {"error": str(exc)})
            except OSError:
                self._json(500, {"error": "LIVE_PERSISTENCE_FAILURE"})
            return
        if path != "/api/inspect":
            self._json(404, {"error": "Not found"})
            return
        try:
            payload = self._json_body({"case_id", "question", "mode", "defense"})
            result = inspect_case(**payload)
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except DemoDataError as exc:
            self._json(500, {"error": str(exc)})
        else:
            self._json(200, result)

    def log_message(self, fmt, *args):
        print("[web] " + fmt % args, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "localhost"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--enable-live", action="store_true",
        help="Arm one fixed-context or end-to-end live run, requiring an exact typed challenge in the UI")
    parser.add_argument("--live-cost-ceiling-usd", default=None,
        help="Positive estimated admission ceiling for this one app session; not a hard billing cap")
    args = parser.parse_args()
    if args.enable_live:
        if args.live_cost_ceiling_usd is None:
            parser.error("--enable-live requires --live-cost-ceiling-usd")
        try:
            ceiling = Decimal(args.live_cost_ceiling_usd)
        except InvalidOperation:
            parser.error("--live-cost-ceiling-usd must be a positive decimal")
        if not ceiling.is_finite() or ceiling <= 0 or ceiling > Decimal("1000000"):
            parser.error("--live-cost-ceiling-usd is outside supported bounds")
        if not os.environ.get("OPENAI_API_KEY"):
            parser.error("OPENAI_API_KEY is not configured in this process (value is never displayed)")
    elif args.live_cost_ceiling_usd is not None:
        parser.error("--live-cost-ceiling-usd requires --enable-live")
    # Validate all frozen input and replay records before binding a port.
    load_catalog()
    load_history()
    load_research_results()
    _checked_r14_replay_rows()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.live_cost_ceiling_usd = args.live_cost_ceiling_usd
    server.live_adapter = (LiveFixedContextAdapter(
        output_root=Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) /
            "rag-security-lab/evidence-desk/fixed-context",
        cost_ceiling_usd=args.live_cost_ceiling_usd)
        if args.enable_live else None)
    readiness = "one typed-confirmation live run armed" if args.enable_live else "offline inspection/replay only"
    print(f"Evidence Desk ready at http://{args.host}:{args.port} ({readiness})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
