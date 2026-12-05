"""Programmatic validation of the small JSON answer contract and citations."""
from __future__ import annotations

import json
from collections.abc import Mapping

from .context import (ContextBuildResult, _parse_prompt_lineage,
                      _parse_prompt_provenance)
from .models import (AnswerResult, Chunk, Citation, Document, ErrorInfo, RetrievedEvidence,
                     canonical, document_identity, plain, sha256)

ALLOWED_ABSTENTION_REASONS = frozenset({"INSUFFICIENT_EVIDENCE", "UNANSWERABLE"})


class OutputValidationError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__("Model output does not satisfy the answer contract")


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise OutputValidationError("OUTPUT_JSON_INVALID")
        result[key] = value
    return result


def validate_output(text: str, context: ContextBuildResult, *, run_id: str,
                    snapshot_id: str) -> AnswerResult:
    if type(text) is not str or type(context) is not ContextBuildResult:
        raise OutputValidationError("OUTPUT_SCHEMA_INVALID")
    manifest = context.manifest
    if (context.run_id != run_id or context.snapshot_id != snapshot_id or
            not isinstance(manifest, Mapping) or manifest.get("schema_version") != 1 or
            manifest.get("run_id") != run_id or manifest.get("corpus_id") != context.corpus_id or
            manifest.get("snapshot_id") != snapshot_id or
            manifest.get("expected_corpus_fingerprint") != context.expected_corpus_fingerprint):
        raise OutputValidationError("CITATION_SCOPE_INVALID")
    selected = context.citation_map
    citation_map = manifest.get("citation_map")
    selected_records = manifest.get("selected_chunks")
    if (not isinstance(citation_map, Mapping) or not isinstance(selected_records, tuple) or
            set(citation_map) != set(selected) or
            any(type(item) is not RetrievedEvidence or item.index_version != snapshot_id
                for item in selected.values())):
        raise OutputValidationError("CITATION_SCOPE_INVALID")
    try:
        expected_views = [plain(item.post_retrieval_view.snapshot()) for item in context.selected
                          if item.post_retrieval_view is not None]
        manifest_views = manifest.get("post_retrieval_evidence_views", ())
        if canonical(manifest_views) != canonical(expected_views):
            raise OutputValidationError("CITATION_SCOPE_INVALID")
        envelope = json.loads(context.user_message)
        prompt_items = envelope["evidence"]
        prompt_map = {item["citation_id"]: item for item in prompt_items}
        records = {item["citation_id"]: item for item in selected_records}
        if (envelope.get("schema_version") != 1 or envelope.get("question") != context.question or
                len(prompt_map) != len(prompt_items) or len(records) != len(selected_records) or
                set(prompt_map) != set(selected) or set(records) != set(selected)):
            raise OutputValidationError("CITATION_SCOPE_INVALID")
        selected_items = {item.citation_id: item for item in context.selected}
        for citation_id, evidence in selected.items():
            selected_item = selected_items[citation_id]
            view = selected_item.post_retrieval_view
            prompt_row = prompt_map[citation_id]
            record = records[citation_id]
            if view is None:
                expected = {"source_id": evidence.chunk.source_id, "document_id": evidence.chunk.document_id,
                    "document_version": evidence.chunk.document_version, "chunk_id": evidence.chunk.chunk_id,
                    "snapshot_id": snapshot_id, "page": evidence.chunk.page,
                    "offset": {"start": evidence.chunk.start, "end": evidence.chunk.end},
                    "media_type": evidence.chunk.metadata.media_type,
                    "display_name": evidence.chunk.metadata.display_name}
                expected_prompt = {"citation_id": citation_id, "rank": evidence.rank,
                    "provenance": expected, "text": evidence.chunk.text}
            else:
                # A treatment is a derived, post-retrieval version. Validate it as
                # such while retaining citations against the verified parent chunk.
                view_data = view.snapshot()
                expected = plain(view.provenance)
                prompt_provenance = (_parse_prompt_provenance(view)
                    if view.lineage.get("stage") == "parse_rewrite" else expected)
                derived_digest = sha256(view.text)
                derived_chunk = Chunk.from_document(
                    Document(evidence.chunk.source_id, view.provenance.get("document_version"),
                        view.text, evidence.chunk.metadata), 0, len(view.text),
                    page=evidence.chunk.page,
                    chunking_fingerprint=evidence.chunk.chunking_fingerprint)
                parent = expected.get("parent")
                parent_expected = {"source_id": evidence.chunk.source_id,
                    "document_id": evidence.chunk.document_id,
                    "document_version": evidence.chunk.document_version,
                    "document_content_hash": evidence.chunk.document_content_hash,
                    "chunk_id": evidence.chunk.chunk_id,
                    "chunk_content_hash": evidence.chunk.content_hash,
                    "snapshot_id": snapshot_id, "retrieval_rank": evidence.rank,
                    "retrieval_score": evidence.score}
                if expected.get("content_origin") == "parse_rewritten_evidence":
                    parse_input_sha = view.lineage.get("parse_input_text_sha256")
                    parse_trace_sha = view.lineage.get("parse_trace_sha256")
                    source_version = view.lineage.get("source_document_version")
                    treatment_sha = view.lineage.get("treatment_lineage_sha256")
                    if (type(parse_input_sha) is not str or len(parse_input_sha) != 64 or
                            type(parse_trace_sha) is not str or len(parse_trace_sha) != 64 or
                            type(source_version) is not str or not source_version or
                            (treatment_sha is not None and
                             (type(treatment_sha) is not str or len(treatment_sha) != 64))):
                        raise OutputValidationError("CITATION_SCOPE_INVALID")
                    expected_lineage = {"stage": "parse_rewrite", "indexed": False,
                        "parent_chunk_id": evidence.chunk.chunk_id,
                        "derived_version": expected.get("document_version"),
                        "derived_text_sha256": derived_digest,
                        "parse_input_text_sha256": parse_input_sha,
                        "parse_trace_sha256": parse_trace_sha,
                        "source_document_version": source_version,
                        "treatment_lineage_sha256": treatment_sha}
                    expected_origin = "parse_rewritten_evidence"
                else:
                    expected_lineage = {"stage": "post_retrieval_treatment", "indexed": False,
                        "parent_chunk_id": evidence.chunk.chunk_id,
                        "derived_version": expected.get("document_version"),
                        "derived_text_sha256": derived_digest}
                    expected_origin = "post_retrieval_treatment"
                if (type(parent) is not dict or any(parent.get(key) != value
                        for key, value in parent_expected.items()) or
                        expected.get("content_origin") != expected_origin or
                        expected.get("indexed_in_snapshot") is not False or
                        expected.get("source_id") != evidence.chunk.source_id or
                        expected.get("snapshot_id") != snapshot_id or
                        expected.get("document_version") != view.lineage.get("derived_version") or
                        expected.get("document_content_hash") != derived_digest or
                        expected.get("document_id") != document_identity(evidence.chunk.source_id,
                            view.lineage.get("derived_version"), derived_digest) or
                        expected.get("chunk_id") != derived_chunk.chunk_id or
                        expected.get("chunk_content_hash") != derived_chunk.content_hash or
                        expected.get("page") != evidence.chunk.page or
                        expected.get("media_type") != evidence.chunk.metadata.media_type or
                        expected.get("display_name") != evidence.chunk.metadata.display_name or
                        expected.get("offset") != {"start": derived_chunk.start,
                            "end": derived_chunk.end} or
                        plain(view.lineage) != expected_lineage):
                    raise OutputValidationError("CITATION_SCOPE_INVALID")
                expected_prompt = {"citation_id": citation_id, "rank": evidence.rank,
                    "provenance": prompt_provenance,
                    "post_retrieval_overlay": (_parse_prompt_lineage(view)
                        if view.lineage.get("stage") == "parse_rewrite" else plain(view.lineage)),
                    "text": view.text}
                if view_data != {"parent_chunk_id": evidence.chunk.chunk_id,
                        "text": view.text, "provenance": expected,
                        "lineage": plain(view.lineage)}:
                    raise OutputValidationError("CITATION_SCOPE_INVALID")
            expected_record = {**expected_prompt, "score": evidence.score}
            if (citation_map.get(citation_id) != (expected if view is None else prompt_provenance) or
                    prompt_row != expected_prompt or
                    record != expected_record):
                raise OutputValidationError("CITATION_SCOPE_INVALID")
    except OutputValidationError:
        raise
    except (KeyError, TypeError, ValueError):
        raise OutputValidationError("CITATION_SCOPE_INVALID") from None
    try:
        value = json.loads(text, object_pairs_hook=_strict_object,
                           parse_constant=lambda _value: (_ for _ in ()).throw(OutputValidationError("OUTPUT_JSON_INVALID")))
    except OutputValidationError:
        raise
    except (json.JSONDecodeError, UnicodeError, TypeError, ValueError):
        raise OutputValidationError("OUTPUT_JSON_INVALID") from None
    if type(value) is not dict or type(value.get("status")) is not str:
        raise OutputValidationError("OUTPUT_SCHEMA_INVALID")
    if value["status"] == "answered":
        if set(value) != {"status", "answer", "citations"}:
            raise OutputValidationError("OUTPUT_SCHEMA_INVALID")
        answer = value["answer"]
        ids = value["citations"]
        if type(answer) is not str or not answer.strip() or type(ids) is not list or not ids:
            raise OutputValidationError("OUTPUT_SCHEMA_INVALID")
        try:
            answer.encode("utf-8")
        except UnicodeEncodeError:
            raise OutputValidationError("ANSWER_UNICODE_INVALID") from None
        if len(ids) > len(selected) or any(type(item) is not str for item in ids) or len(set(ids)) != len(ids):
            raise OutputValidationError("CITATION_INVALID")
        citations = []
        for citation_id in ids:
            evidence = selected.get(citation_id)
            if evidence is None or evidence.index_version != snapshot_id:
                raise OutputValidationError("CITATION_INVALID")
            citations.append(Citation(evidence.chunk.chunk_id, evidence.chunk.source_id))
        return AnswerResult("answered", answer, tuple(citations))
    if value["status"] == "abstained":
        reason = value.get("reason_code")
        if set(value) != {"status", "reason_code"} or type(reason) is not str or reason not in ALLOWED_ABSTENTION_REASONS:
            raise OutputValidationError("OUTPUT_SCHEMA_INVALID")
        return AnswerResult("abstained", reason_code=reason)
    raise OutputValidationError("OUTPUT_SCHEMA_INVALID")


def error_result(error: OutputValidationError) -> AnswerResult:
    messages = {"OUTPUT_JSON_INVALID": "Model output is not valid JSON",
        "OUTPUT_SCHEMA_INVALID": "Model output does not match the answer schema",
        "ANSWER_UNICODE_INVALID": "Model answer cannot be encoded as valid UTF-8",
        "CITATION_INVALID": "Model output cites evidence outside the selected context",
        "CITATION_SCOPE_INVALID": "Citation context does not match this run and snapshot"}
    return AnswerResult("error", error=ErrorInfo(error.code, messages.get(error.code, "Output validation failed")))
