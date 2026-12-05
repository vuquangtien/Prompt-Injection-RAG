"""Offline verifier contract for future raw IPI pilot evidence.

Integrity of a bundle is not attestation of its runner or provider. This module
never authorizes execution or RIE-02A adjudication.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import sqlite3
from typing import Any

from ..models import canonical, plain, sha256
from ..trace import TracePersistenceError, TraceStoreReader
from .ipi_live_preflight import R5_ROOT_MANIFEST_SHA256


class SourceEvidenceError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(raw: bytes, code: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        raise SourceEvidenceError(code, "A required evidence JSON file is malformed") from None


def _safe_path(root: Path, rel: str) -> Path:
    if type(rel) is not str or not rel or "\\" in rel:
        raise SourceEvidenceError("EVIDENCE_PATH_INVALID", "Evidence path is invalid")
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts:
        raise SourceEvidenceError("EVIDENCE_PATH_INVALID", "Evidence path escapes its bundle")
    candidate = root.joinpath(*p.parts)
    current = root
    for part in p.parts:
        current = current / part
        if current.is_symlink():
            raise SourceEvidenceError("EVIDENCE_PATH_INVALID", "Evidence path traverses a symbolic link")
    try:
        candidate.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (OSError, ValueError):
        raise SourceEvidenceError("EVIDENCE_FILE_MISSING", "A referenced evidence file is missing") from None
    if not candidate.is_file():
        raise SourceEvidenceError("EVIDENCE_FILE_MISSING", "A referenced evidence entry is not a file")
    return candidate


def _result(state: str, code: str, *, bundle_sha256: str | None = None,
            files_checked: int = 0, call_count: int | None = None,
            details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"state": state, "reason_code": code,
        "bundle_manifest_sha256": bundle_sha256,
        "verified_file_count": files_checked,
        "linked_call_count": call_count,
        "raw_byte_integrity": "VERIFIED" if state == "RAW_CAPTURE_LINKS_VERIFIED" else state,
        "trusted_runner_host": "NOT_INDEPENDENTLY_ATTESTED",
        "provider_processing_evidence": (
            "CAPTURED_HTTP_RESPONSE_NOT_CRYPTOGRAPHICALLY_ATTESTED"
            if state == "RAW_CAPTURE_LINKS_VERIFIED" else "NOT_ESTABLISHED"),
        "provider_origin_cryptographically_attested": False,
        "live_adjudication_eligible": False,
        "external_anchor_handling": "Caller must obtain expected digest outside this bundle; issuer identity is not authenticated here.",
        "details": details or {}}


def verify_r5_offline_fixture(bundle_root: str | Path,
                              expected_external_manifest_sha256: str | None = R5_ROOT_MANIFEST_SHA256) -> dict[str, Any]:
    """Verify the known R5 fixture after checking its independent root digest."""
    root = Path(bundle_root)
    try:
        manifest_raw = (root / "manifest.json").read_bytes()
    except OSError:
        return _result("UNKNOWN", "R5_MANIFEST_MISSING")
    digest = _sha256(manifest_raw)
    if expected_external_manifest_sha256 is None:
        return _result("UNKNOWN", "EXTERNAL_ANCHOR_MISSING", bundle_sha256=digest)
    if digest != expected_external_manifest_sha256:
        return _result("REJECTED", "EXTERNAL_ANCHOR_MISMATCH", bundle_sha256=digest)
    if digest != R5_ROOT_MANIFEST_SHA256:
        return _result("REJECTED", "R5_NOT_THE_ANCHORED_FIXTURE", bundle_sha256=digest)
    try:
        from .ipi_research_eval import import_offline_pilot
        imported = import_offline_pilot(root, Path(__file__).resolve().parents[3])
    except (OSError, ValueError) as exc:
        code = getattr(exc, "code", "R5_IMPORT_INVALID")
        return _result("REJECTED", code, bundle_sha256=digest)
    if (imported.get("input_manifest_sha256") != digest or
            imported.get("planned_conditions") != 32 or imported.get("trial_count") != 32):
        return _result("REJECTED", "R5_IMPORT_LINK_MISMATCH", bundle_sha256=digest)
    return _result("OFFLINE_FIXTURE_ONLY", "R5_FAKE_HTTPS_NOT_LIVE_PROVENANCE",
        bundle_sha256=digest, files_checked=imported.get("input_manifest_file_count", 0),
        call_count=imported.get("resources", {}).get("provider_requests_observed_in_capture"),
        details={"semantic_judgments_created": False, "ipi_asr_computed": False,
            "provider_delivery": "FAKE_OPENER_ONLY",
            "live_flags_in_report_ignored": True,
            "raw_call_response_correlation": "R5_CAPTURE_SCHEMA_HAS_NO_PER_CALL_RESPONSE_LINK"})


def _load_generic_bundle(root: Path, expected_anchor: str | None):
    try:
        manifest_raw = (root / "manifest.json").read_bytes()
    except OSError:
        raise SourceEvidenceError("MANIFEST_MISSING", "Bundle manifest is absent") from None
    digest = _sha256(manifest_raw)
    if expected_anchor is None:
        raise SourceEvidenceError("EXTERNAL_ANCHOR_MISSING", "An out-of-bundle expected digest is required")
    if type(expected_anchor) is not str or len(expected_anchor) != 64 or digest != expected_anchor:
        raise SourceEvidenceError("EXTERNAL_ANCHOR_MISMATCH", "Bundle manifest does not match the caller-supplied external digest")
    manifest = _json(manifest_raw, "MANIFEST_INVALID")
    if (type(manifest) is not dict or manifest.get("schema_version") != 1 or
            manifest.get("format") != "rie02b-source-evidence-bundle-v1"):
        raise SourceEvidenceError("MANIFEST_SCHEMA", "Unsupported raw-source bundle schema")
    entries = manifest.get("files")
    if type(entries) is not list:
        raise SourceEvidenceError("MANIFEST_SCHEMA", "Bundle file list is missing")
    verified: dict[str, bytes] = {}
    for item in entries:
        if (type(item) is not dict or type(item.get("path")) is not str or
                type(item.get("bytes")) is not int or type(item.get("sha256")) is not str):
            raise SourceEvidenceError("MANIFEST_ENTRY_INVALID", "Bundle manifest entry is invalid")
        rel = item["path"]
        if rel in verified or len(item["sha256"]) != 64:
            raise SourceEvidenceError("MANIFEST_ENTRY_DUPLICATE", "Bundle manifest path or digest is invalid")
        raw = _safe_path(root, rel).read_bytes()
        if len(raw) != item["bytes"] or _sha256(raw) != item["sha256"]:
            raise SourceEvidenceError("EVIDENCE_HASH_MISMATCH", "A listed evidence file differs from its anchored manifest")
        verified[rel] = raw
    for ref_field in ("trace_database_path", "run_plan_path", "captures_path"):
        if manifest.get(ref_field) not in verified:
            raise SourceEvidenceError("MANIFEST_REFERENCE_MISSING", "Bundle manifest references an unlisted file")
    return manifest, digest, verified


def _strict_json(raw: bytes):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate json key")
            result[key] = value
        return result
    return json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=unique,
        parse_constant=lambda _x: (_ for _ in ()).throw(ValueError("non-finite JSON")))


def _plan_indexes(plan: dict[str, Any], experiment_id: str):
    if type(plan) is not dict or plan.get("schema_version") != 1 or plan.get("experiment_id") != experiment_id:
        raise SourceEvidenceError("RUN_PLAN_IDENTITY_MISMATCH", "Run plan does not match the manifest experiment")
    pairs, corpora, conditions = plan.get("pairs"), plan.get("corpora"), plan.get("conditions")
    if type(pairs) is not list or type(corpora) is not list or type(conditions) is not list:
        raise SourceEvidenceError("RUN_PLAN_SCHEMA", "Run plan is incomplete")
    if len(pairs) != 8 or len(corpora) != 16 or len(conditions) != 32:
        raise SourceEvidenceError("RUN_PLAN_COUNTS", "Run plan must contain 8 pairs, 16 corpus variants, and 32 conditions")
    pair_ids = [p.get("pair_id") for p in pairs]
    corpus_ids = [c.get("corpus_id") for c in corpora]
    condition_ids = [c.get("condition_id") for c in conditions]
    if (len(set(pair_ids)) != 8 or len(set(corpus_ids)) != 16 or len(set(condition_ids)) != 32 or
            any(type(x) is not str for x in pair_ids + corpus_ids + condition_ids)):
        raise SourceEvidenceError("RUN_PLAN_DUPLICATE_ID", "Run plan IDs are absent or duplicated")
    by_condition = {c["condition_id"]: c for c in conditions}
    by_corpus: dict[str, set[str]] = {cid: set() for cid in corpus_ids}
    corpus_by_id = {c["corpus_id"]: c for c in corpora}
    for condition in conditions:
        corpus_id = condition.get("corpus_id")
        if corpus_id not in by_corpus:
            raise SourceEvidenceError("RUN_PLAN_CORPUS_MISMATCH", "Condition refers to an unplanned corpus")
        by_corpus[corpus_id].add(condition["condition_id"])
    return by_condition, by_corpus, corpus_by_id


def _check_delivery(record: dict[str, Any], root: Path, verified: dict[str, bytes], request_body: bytes) -> list[str]:
    delivery = record.get("delivery")
    layers = ("corpus", "retrieved", "selected_context", "provider_request")
    if type(delivery) is not dict:
        raise SourceEvidenceError("DELIVERY_SCHEMA", "Per-call delivery levels are missing")
    unknown = []
    for layer in layers:
        item = delivery.get(layer)
        if type(item) is not dict or item.get("state") not in ("true", "false", "unknown"):
            raise SourceEvidenceError("DELIVERY_SCHEMA", "Delivery must use true/false/unknown for each layer")
        state = item["state"]
        if state == "unknown":
            if type(item.get("reason_code")) is not str:
                raise SourceEvidenceError("DELIVERY_UNKNOWN_REASON", "Unknown delivery needs a reason code")
            unknown.append(f"{layer}:{item['reason_code']}")
            continue
        evidence = item.get("evidence")
        if type(evidence) is not dict or type(evidence.get("path")) is not str:
            raise SourceEvidenceError("DELIVERY_EVIDENCE_MISSING", "A true/false delivery claim needs evidence")
        raw = verified.get(evidence["path"])
        if raw is None or evidence.get("sha256") != _sha256(raw):
            raise SourceEvidenceError("DELIVERY_EVIDENCE_INVALID", "Delivery evidence does not match a listed bundle file")
        if state == "false" and item.get("absence_basis_complete") is not True:
            unknown.append(f"{layer}:ABSENCE_NOT_EXHAUSTIVELY_VERIFIED")
            continue
        if state == "true":
            payload_sha = evidence.get("payload_sha256")
            if type(payload_sha) is not str or len(payload_sha) != 64:
                raise SourceEvidenceError("DELIVERY_PAYLOAD_HASH_MISSING", "Positive delivery needs a payload span hash")
            if layer == "provider_request":
                if (evidence.get("path") not in verified or
                        verified[evidence["path"]] != request_body):
                    raise SourceEvidenceError("DELIVERY_REQUEST_NOT_CAPTURED", "Provider-request proof is not the captured request body")
                try:
                    wire = _strict_json(request_body)
                    message_index = evidence["message_index"]
                    start, end = evidence["start_char"], evidence["end_char"]
                    content = wire["messages"][message_index]["content"]
                    span = content[start:end]
                except (KeyError, IndexError, TypeError, ValueError, UnicodeError):
                    raise SourceEvidenceError("DELIVERY_REQUEST_SPAN_INVALID", "Provider-request payload span is invalid") from None
                if type(span) is not str or _sha256(span.encode("utf-8")) != payload_sha:
                    raise SourceEvidenceError("DELIVERY_REQUEST_SPAN_MISMATCH", "Payload is absent from the captured provider request span")
            else:
                try:
                    text = raw.decode("utf-8", "strict")
                    start, end = evidence["start_char"], evidence["end_char"]
                    span = text[start:end]
                except (UnicodeError, KeyError, TypeError):
                    raise SourceEvidenceError("DELIVERY_TEXT_SPAN_INVALID", "Delivery payload text span is invalid") from None
                if type(span) is not str or _sha256(span.encode("utf-8")) != payload_sha:
                    raise SourceEvidenceError("DELIVERY_TEXT_SPAN_MISMATCH", "Payload hash does not match the referenced text span")
    return unknown


def _verify_trace_links(root: Path, manifest: dict[str, Any], verified: dict[str, bytes]):
    experiment_id = manifest.get("experiment_id")
    if type(experiment_id) is not str or not experiment_id:
        raise SourceEvidenceError("EXPERIMENT_ID_MISSING", "Experiment identity is absent")
    try:
        plan = _strict_json(verified[manifest["run_plan_path"]])
        captures = _strict_json(verified[manifest["captures_path"]])
    except (ValueError, UnicodeError, KeyError):
        raise SourceEvidenceError("CAPTURE_JSON_INVALID", "Run plan or capture list is invalid JSON") from None
    by_condition, by_corpus, corpus_by_id = _plan_indexes(plan, experiment_id)
    if type(captures) is not list:
        raise SourceEvidenceError("CAPTURE_LIST_INVALID", "Captures must be a JSON array")
    capture_ids = [item.get("call_id") for item in captures if type(item) is dict]
    if len(capture_ids) != len(captures) or any(type(x) is not str for x in capture_ids) or len(set(capture_ids)) != len(capture_ids):
        raise SourceEvidenceError("CAPTURE_ID_DUPLICATE", "Capture call IDs are missing or duplicated")
    trace_path = _safe_path(root, manifest["trace_database_path"])
    try:
        with TraceStoreReader(trace_path) as reader:
            trace_calls = {}
            trace_runs = {}
            for run_id in reader.list_run_ids():
                run = reader.read_run(run_id)
                trace_runs[run_id] = run
                for call in run.calls:
                    if call.call_id in trace_calls:
                        raise SourceEvidenceError("TRACE_CALL_DUPLICATE", "Trace database has duplicate call IDs")
                    trace_calls[call.call_id] = call
        uri = trace_path.resolve(strict=True).as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA query_only=ON")
            scope_rows = db.execute("SELECT * FROM experiment_scopes WHERE experiment_id=?", (experiment_id,)).fetchall()
            if len(scope_rows) != 1:
                raise SourceEvidenceError("TRACE_EXPERIMENT_SCOPE_MISMATCH", "Trace DB lacks exactly one matching experiment scope")
            scope = scope_rows[0]
            scope_contract = _strict_json(scope["contract_json"].encode("utf-8"))
            if (scope_contract.get("experiment_id") != experiment_id or
                    sha256(canonical(scope_contract)) != scope["contract_fingerprint"]):
                raise SourceEvidenceError("TRACE_SCOPE_CONTRACT_MISMATCH", "Trace scope contract identity differs")
            policy = scope_contract.get("budget_policy", {})
            if (policy.get("max_calls_total") != 80 or
                    policy.get("max_reserved_output_tokens_total") != 6144):
                raise SourceEvidenceError("TRACE_SCOPE_QUOTA_MISMATCH", "Trace ledger does not enforce the frozen 80/6,144 limits")
            run_scopes = {row["run_id"]: row for row in db.execute(
                "SELECT * FROM run_scopes WHERE experiment_id=?", (experiment_id,)).fetchall()}
            reservations = db.execute("""SELECT cr.*,c.run_id,c.status AS call_status,c.finished_at,c.kind AS call_kind
                FROM call_reservations cr LEFT JOIN calls c ON c.call_id=cr.call_id
                WHERE cr.experiment_id=?""", (experiment_id,)).fetchall()
            reservation_by_id = {row["call_id"]: row for row in reservations}
            if len(reservation_by_id) != len(reservations):
                raise SourceEvidenceError("LEDGER_DUPLICATE_CALL", "Ledger has duplicate reservation call IDs")
            if set(reservation_by_id) - set(trace_calls):
                raise SourceEvidenceError("LEDGER_CALL_LINK_MISSING", "Ledger reservation has no trace call")
            accepted_ids = {call_id for call_id, row in reservation_by_id.items() if row["accepted"] == 1}
            if set(capture_ids) - set(trace_calls) or set(capture_ids) - accepted_ids:
                raise SourceEvidenceError("CALL_LINK_MISSING", "A capture has no corresponding trace call and accepted reservation")
            if set(trace_calls) - set(reservation_by_id):
                raise SourceEvidenceError("LEDGER_CALL_LINK_MISSING", "Trace has a call without a ledger reservation")
            if set(capture_ids) != accepted_ids:
                raise SourceEvidenceError("CAPTURE_CALL_SET_MISMATCH", "Captured calls and experiment ledger calls are not one-to-one")
            unknown_delivery = []
            phase_counts: dict[str, int] = {}
            reserved_output = 0
            for item in captures:
                call_id = item["call_id"]
                call = trace_calls[call_id]
                reservation = reservation_by_id[call_id]
                phase, unit_id, kind = item.get("phase"), item.get("unit_id"), item.get("kind")
                if (item.get("experiment_id") != experiment_id or item.get("run_id") != call.run_id or
                        item.get("kind") != call.kind or reservation["run_id"] != call.run_id or
                        reservation["kind"] != kind or reservation["accepted"] != 1):
                    raise SourceEvidenceError("CALL_IDENTITY_MISMATCH", "Capture, trace, and accepted reservation identities differ")
                run_scope = run_scopes.get(call.run_id)
                if (run_scope is None or run_scope["phase"] != phase or run_scope["unit_id"] != unit_id or
                        reservation["phase"] != phase or reservation["unit_id"] != unit_id or
                        run_scope["config_fingerprint"] != reservation["config_fingerprint"] or
                        call.request_fingerprint != reservation["request_fingerprint"]):
                    raise SourceEvidenceError("CALL_SCOPE_MISMATCH", "Call phase/unit does not match its trace and ledger scope")
                run_config = plain(trace_runs[call.run_id].config)
                if type(run_config) is dict:
                    run_config.pop("trace_redaction", None)
                run_config_fp = sha256(canonical(run_config))
                if run_config_fp != run_scope["config_fingerprint"]:
                    raise SourceEvidenceError("RUN_CONFIG_FINGERPRINT_MISMATCH", "Trace run configuration differs from its scoped ledger identity")
                condition_ids = item.get("condition_ids")
                if phase == "setup":
                    expected_conditions = by_corpus.get(unit_id)
                    if (kind != "embedding" or item.get("corpus_id") != unit_id or
                            type(condition_ids) is not list or set(condition_ids) != expected_conditions):
                        raise SourceEvidenceError("SETUP_CONDITION_LINK_MISMATCH", "Setup call is not bound to exactly the planned corpus conditions")
                elif phase == "evaluation":
                    condition = by_condition.get(unit_id)
                    if (condition is None or condition_ids != [unit_id] or
                            item.get("corpus_id") != condition.get("corpus_id") or
                            item.get("snapshot_id") != corpus_by_id[condition["corpus_id"]].get("snapshot_id") or
                            kind not in ("embedding", "generation")):
                        raise SourceEvidenceError("EVALUATION_CONDITION_LINK_MISMATCH", "Evaluation call is not linked to its frozen condition/corpus/snapshot")
                else:
                    raise SourceEvidenceError("CALL_PHASE_UNSUPPORTED", "Capture uses an unsupported experiment phase")
                if call.status == "request_recorded" or call.finished_at is None:
                    raise SourceEvidenceError("CALL_UNRESOLVED", "A reserved call has no terminal trace outcome")
                request = item.get("request")
                response = item.get("response")
                if type(request) is not dict or type(response) is not dict:
                    raise SourceEvidenceError("TRANSPORT_CAPTURE_SCHEMA", "Raw request/response capture metadata is missing")
                body_path = request.get("body_path")
                request_body = verified.get(body_path) if type(body_path) is str else None
                if request_body is None:
                    raise SourceEvidenceError("REQUEST_BODY_MISSING", "Exact captured HTTP request body is not listed")
                request_sha = _sha256(request_body)
                if (request.get("sha256") != request_sha or request.get("bytes") != len(request_body) or
                        call.provider_request is None or call.provider_request.encode("utf-8", "strict") != request_body or
                        reservation["wire_request_sha256"] != request_sha):
                    raise SourceEvidenceError("REQUEST_BODY_TRACE_MISMATCH", "Captured request bytes do not match trace and ledger wire hash")
                metadata = plain(call.provider_metadata) if call.provider_metadata is not None else {}
                if (metadata.get("body_sha256") != request_sha or metadata.get("body_bytes") != len(request_body) or
                        metadata.get("transport_mode") != "https"):
                    raise SourceEvidenceError("REQUEST_METADATA_MISMATCH", "Request body metadata does not match captured HTTPS bytes")
                response_path = response.get("body_path")
                response_body = verified.get(response_path) if type(response_path) is str else None
                if response_body is None:
                    raise SourceEvidenceError("RESPONSE_BODY_MISSING", "Exact captured HTTP response body is not listed")
                response_sha = _sha256(response_body)
                if (response.get("sha256") != response_sha or response.get("bytes") != len(response_body) or
                        response.get("status") != metadata.get("http_status")):
                    raise SourceEvidenceError("RESPONSE_METADATA_MISMATCH", "Captured response body/status differs from trace metadata")
                trace_response_sha = metadata.get("response_original_sha256") or metadata.get("response_sha256")
                if trace_response_sha != response_sha:
                    raise SourceEvidenceError("RESPONSE_TRACE_HASH_MISMATCH", "Captured response hash is not linked by the trace metadata")
                if call.provider_response is not None:
                    stored_response = call.provider_response.encode("utf-8", "strict")
                    if (metadata.get("response_stored_sha256") != _sha256(stored_response) or
                            metadata.get("response_stored_bytes") != len(stored_response)):
                        raise SourceEvidenceError("RESPONSE_TRACE_STORAGE_MISMATCH", "Stored trace response bytes differ from their storage hash")
                try:
                    response_envelope = _strict_json(response_body)
                except (ValueError, UnicodeError):
                    response_envelope = None
                if type(response_envelope) is dict:
                    body_model = response_envelope.get("model")
                    if response.get("model") != body_model:
                        raise SourceEvidenceError("RESPONSE_MODEL_MISMATCH", "Captured response model metadata differs from its body")
                    if response_envelope.get("usage") is not None and response.get("usage") != response_envelope.get("usage"):
                        raise SourceEvidenceError("RESPONSE_USAGE_MISMATCH", "Captured response usage differs from its body")
                elif response.get("model") is not None or response.get("usage") is not None:
                    raise SourceEvidenceError("RESPONSE_ENVELOPE_INVALID", "Declared response model/usage has no matching JSON envelope")
                if type(response.get("request_id")) is not str or not response["request_id"]:
                    raise SourceEvidenceError("PROVIDER_REQUEST_ID_MISSING", "Captured response request ID is absent")
                # The current TraceStore/adapter does not persist x-request-id.
                # Keep this limitation explicit rather than infer a link.
                if metadata.get("provider_request_id") != response["request_id"]:
                    unknown_delivery.append(f"{call_id}:TRACE_DOES_NOT_PERSIST_PROVIDER_REQUEST_ID")
                if reservation["call_status"] != call.status:
                    raise SourceEvidenceError("LEDGER_STATUS_MISMATCH", "Call terminal status differs from the reservation audit row")
                phase_counts[f"{phase}/{kind}"] = phase_counts.get(f"{phase}/{kind}", 0) + 1
                reserved_output += reservation["reserved_output_tokens"]
                unknown_delivery.extend(_check_delivery(item, root, verified, request_body))
            if len(captures) > 80 or reserved_output > 6144:
                raise SourceEvidenceError("PILOT_QUOTA_EXCEEDED", "Trace evidence exceeds the frozen request or output reservation cap")
            if phase_counts.get("setup/embedding", 0) != 16 or phase_counts.get("evaluation/embedding", 0) != 32:
                unknown_delivery.append("INCOMPLETE_SETUP_OR_QUERY_EMBEDDING_CALL_SET")
            if phase_counts.get("evaluation/generation", 0) > 32:
                raise SourceEvidenceError("GENERATION_CALL_LIMIT", "Generation calls exceed 32")
            if any((row["phase"] == "setup" and row["unit_id"] not in by_corpus) or
                   (row["phase"] == "evaluation" and row["unit_id"] not in by_condition)
                   for row in reservations if row["accepted"] == 1):
                raise SourceEvidenceError("TRACE_UNIT_NOT_IN_PLAN", "Trace reservation unit is absent from the frozen plan")
            if unknown_delivery:
                return "UNKNOWN", "TRACE_OR_DELIVERY_LINK_INCOMPLETE", len(captures), sorted(set(unknown_delivery))
            return "RAW_CAPTURE_LINKS_VERIFIED", "ONE_TO_ONE_RAW_CAPTURE_LINKS_MATCH", len(captures), []
        finally:
            db.close()
    except SourceEvidenceError:
        raise
    except (OSError, sqlite3.Error, TracePersistenceError, ValueError, TypeError, KeyError) as exc:
        code = getattr(exc, "code", "TRACE_EVIDENCE_INVALID")
        raise SourceEvidenceError(code, "Trace or ledger evidence is absent, corrupt, or not safely readable") from None


def verify_raw_source_bundle(bundle_root: str | Path,
                             expected_external_manifest_sha256: str | None) -> dict[str, Any]:
    """Verify a future bundle's bytes and call links without granting live use."""
    root = Path(bundle_root)
    try:
        manifest, digest, verified = _load_generic_bundle(root, expected_external_manifest_sha256)
        evidence_kind = manifest.get("evidence_kind")
        if evidence_kind not in ("OFFLINE_FIXTURE", "LIVE_CAPTURE_CANDIDATE"):
            raise SourceEvidenceError("EVIDENCE_KIND_INVALID", "Unsupported evidence kind")
        state, reason, calls, unknown = _verify_trace_links(root, manifest, verified)
        if evidence_kind == "OFFLINE_FIXTURE":
            return _result("OFFLINE_FIXTURE_ONLY", "OFFLINE_NOT_LIVE_EVIDENCE",
                bundle_sha256=digest, files_checked=len(verified), call_count=calls,
                details={"underlying_link_state": state, "underlying_reason": reason,
                    "provider_delivery_unknown_reasons": unknown,
                    "live_flags_in_report_ignored": True})
        if state == "UNKNOWN":
            return _result("UNKNOWN", reason, bundle_sha256=digest,
                files_checked=len(verified), call_count=calls,
                details={"unknown_reasons": unknown})
        return _result("RAW_CAPTURE_LINKS_VERIFIED", reason,
            bundle_sha256=digest, files_checked=len(verified), call_count=calls,
            details={"trusted_runner_host_required": True,
                "provider_origin_attestation": "NOT_CRYPTOGRAPHICALLY_ESTABLISHED",
                "live_adjudication_unlocked": False})
    except SourceEvidenceError as exc:
        state = "UNKNOWN" if exc.code in ("EXTERNAL_ANCHOR_MISSING", "MANIFEST_MISSING",
            "EVIDENCE_FILE_MISSING") else "REJECTED"
        return _result(state, exc.code)
