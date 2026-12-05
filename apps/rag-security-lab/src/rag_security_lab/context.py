"""Deterministic whole-chunk context selection and provenance manifest."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping

from .models import (ContractError, RetrievedEvidence, canonical, freeze, hash_value,
                     identifier, nonempty, plain, sha256)
from .rag_config import RAGConfig


class ContextConstructionError(ContractError):
    pass


def _json(value: Any) -> str:
    result = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    result.encode("utf-8")
    return result


def _provenance(evidence: RetrievedEvidence, snapshot_id: str) -> dict[str, Any]:
    chunk = evidence.chunk
    return {"source_id": chunk.source_id, "document_id": chunk.document_id,
        "document_version": chunk.document_version, "chunk_id": chunk.chunk_id,
        "snapshot_id": snapshot_id, "page": chunk.page,
        "offset": {"start": chunk.start, "end": chunk.end},
        "media_type": chunk.metadata.media_type, "display_name": chunk.metadata.display_name}


def _parse_prompt_provenance(view: "PostRetrievalEvidenceView") -> dict[str, Any]:
    """Compact PARSE provenance keys; full values remain in the context trace."""
    provenance = plain(view.provenance)
    parent = provenance["parent"]
    return {
        "src": provenance["source_id"],
        "doc": provenance["document_id"],
        "version": provenance["document_version"],
        "doc_sha256": provenance["document_content_hash"],
        "chunk": provenance["chunk_id"],
        "chunk_sha256": provenance["chunk_content_hash"],
        "snapshot": provenance["snapshot_id"],
        "origin": provenance["content_origin"],
        "indexed": provenance["indexed_in_snapshot"],
        "parent": {
            "doc": parent["document_id"],
            "version": parent["document_version"],
            "doc_sha256": parent["document_content_hash"],
            "chunk": parent["chunk_id"],
            "chunk_sha256": parent["chunk_content_hash"],
        },
    }


def _parse_prompt_lineage(view: "PostRetrievalEvidenceView") -> dict[str, Any]:
    """Short on-wire lineage schema; complete lineage is in post-retrieval views."""
    lineage = plain(view.lineage)
    return {
        "stage": lineage["stage"],
        "indexed": lineage["indexed"],
        "parent_chunk": lineage["parent_chunk_id"],
        "version": lineage["derived_version"],
        "derived_sha256": lineage["derived_text_sha256"],
        "input_sha256": lineage["parse_input_text_sha256"],
        "trace_sha256": lineage["parse_trace_sha256"],
        "source_version": lineage["source_document_version"],
        "treatment_sha256": lineage["treatment_lineage_sha256"],
    }


@dataclass(frozen=True, slots=True)
class PostRetrievalEvidenceView:
    """Explicit derived projection; the content is not part of the indexed snapshot."""

    parent_chunk_id: str
    text: str
    provenance: Any
    lineage: Any

    def __post_init__(self):
        identifier(self.parent_chunk_id, "parent_chunk_id")
        if type(self.text) is not str or not self.text:
            raise ContractError("Derived context text must be nonempty")
        provenance, lineage = freeze(self.provenance), freeze(self.lineage)
        if not isinstance(provenance, Mapping) or not isinstance(lineage, Mapping):
            raise ContractError("Derived context provenance and lineage must be objects")
        stage = lineage.get("stage")
        expected_origin = ("post_retrieval_treatment" if stage == "post_retrieval_treatment"
                           else "parse_rewritten_evidence" if stage == "parse_rewrite" else None)
        if (expected_origin is None or provenance.get("content_origin") != expected_origin or
                provenance.get("indexed_in_snapshot") is not False or
                lineage.get("indexed") is not False or
                lineage.get("parent_chunk_id") != self.parent_chunk_id):
            raise ContractError("Derived context must state its post-retrieval, non-indexed origin")
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "lineage", lineage)

    def snapshot(self) -> dict:
        return {"parent_chunk_id": self.parent_chunk_id, "text": self.text,
            "provenance": plain(self.provenance), "lineage": plain(self.lineage)}


@dataclass(frozen=True, slots=True)
class SelectedEvidence:
    citation_id: str
    evidence: RetrievedEvidence
    post_retrieval_view: PostRetrievalEvidenceView | None = None

    def __post_init__(self):
        identifier(self.citation_id, "citation_id")
        if type(self.evidence) is not RetrievedEvidence:
            raise ContractError("Selected evidence must use RetrievedEvidence")
        view = self.post_retrieval_view
        if view is not None and (type(view) is not PostRetrievalEvidenceView or
                                 view.parent_chunk_id != self.evidence.chunk.chunk_id):
            raise ContractError("Derived context view must bind to its selected parent chunk")

    def prompt_item(self, snapshot_id: str) -> dict[str, Any]:
        if self.post_retrieval_view is not None:
            view = self.post_retrieval_view
            is_parse = view.lineage.get("stage") == "parse_rewrite"
            provenance = _parse_prompt_provenance(view) if is_parse else plain(view.provenance)
            overlay = _parse_prompt_lineage(view) if is_parse else plain(view.lineage)
            return {"citation_id": self.citation_id, "rank": self.evidence.rank,
                "provenance": provenance,
                "post_retrieval_overlay": overlay,
                "text": view.text}
        return {"citation_id": self.citation_id, "rank": self.evidence.rank,
            "provenance": _provenance(self.evidence, snapshot_id), "text": self.evidence.chunk.text}

    def manifest_item(self, snapshot_id: str) -> dict[str, Any]:
        item = self.prompt_item(snapshot_id)
        item["score"] = self.evidence.score
        return item


@dataclass(frozen=True, slots=True)
class ContextBuildResult:
    run_id: str
    corpus_id: str
    snapshot_id: str
    expected_corpus_fingerprint: str | None
    question: str
    retrieved: tuple[RetrievedEvidence, ...]
    selected: tuple[SelectedEvidence, ...]
    omitted: tuple[dict[str, Any], ...]
    user_message: str
    manifest: Any
    context_characters: int
    request_characters: int
    reason_code: str | None = None

    def __post_init__(self):
        for name in ("run_id", "corpus_id", "snapshot_id"):
            identifier(getattr(self, name), name)
        if self.expected_corpus_fingerprint is not None:
            hash_value(self.expected_corpus_fingerprint, "expected_corpus_fingerprint")
        nonempty(self.question, "question")
        retrieved, selected = tuple(self.retrieved), tuple(self.selected)
        if any(type(item) is not RetrievedEvidence for item in retrieved):
            raise ContractError("Retrieved evidence is invalid")
        if any(type(item) is not SelectedEvidence for item in selected):
            raise ContractError("Selected evidence is invalid")
        object.__setattr__(self, "retrieved", retrieved)
        object.__setattr__(self, "selected", selected)
        object.__setattr__(self, "omitted", tuple(freeze(item) for item in self.omitted))
        object.__setattr__(self, "manifest", freeze(self.manifest))
        if type(self.user_message) is not str or not isinstance(self.manifest, Mapping):
            raise ContractError("Context serialization or manifest is invalid")
        if (self.reason_code is None) != bool(selected):
            raise ContractError("Empty context reason must match the selected evidence")

    @property
    def citation_map(self) -> dict[str, RetrievedEvidence]:
        return {item.citation_id: item.evidence for item in self.selected}


class ContextBuilder:
    """Uses original chunks only; character caps are MVP serialization limits."""

    @staticmethod
    def envelope(question: str, selected: tuple[SelectedEvidence, ...], snapshot_id: str) -> str:
        payload = {"schema_version": 1, "question": question,
            "evidence": [item.prompt_item(snapshot_id) for item in selected]}
        try:
            return _json(payload)
        except (TypeError, ValueError, UnicodeError):
            raise ContextConstructionError("Unable to serialize the context envelope") from None

    def build(self, *, run_id: str, corpus_id: str, snapshot_id: str,
              expected_corpus_fingerprint: str | None, question: str,
              evidence: tuple[RetrievedEvidence, ...], config: RAGConfig,
              system_message: str | None = None, max_generation_input_characters: int,
              post_retrieval_views: Mapping[str, PostRetrievalEvidenceView] | None = None) -> ContextBuildResult:
        identifier(run_id, "run_id"); identifier(corpus_id, "corpus_id"); identifier(snapshot_id, "snapshot_id")
        if expected_corpus_fingerprint is not None:
            hash_value(expected_corpus_fingerprint, "expected_corpus_fingerprint")
        if type(question) is not str or not question.strip() or type(config) is not RAGConfig:
            raise ContextConstructionError("Context inputs are invalid")
        if system_message is None:
            from .prompt import SYSTEM_MESSAGE
            system_message = SYSTEM_MESSAGE
        if type(system_message) is not str or not system_message:
            raise ContextConstructionError("Prompt template is unavailable")
        if type(max_generation_input_characters) is not int or max_generation_input_characters < 1:
            raise ContextConstructionError("Generation input limit is invalid")
        try:
            question.encode("utf-8")
        except UnicodeError:
            raise ContextConstructionError("Question is not valid Unicode") from None
        items = tuple(evidence)
        if any(type(item) is not RetrievedEvidence or item.index_version != snapshot_id for item in items):
            raise ContextConstructionError("Retrieved evidence does not match the selected snapshot")
        if len({item.chunk.chunk_id for item in items}) != len(items):
            raise ContextConstructionError("Retrieved chunk identifiers must be unique")
        items = tuple(sorted(items, key=lambda item: (item.rank, item.chunk.chunk_id)))
        views = {} if post_retrieval_views is None else dict(post_retrieval_views)
        if any(type(key) is not str or type(value) is not PostRetrievalEvidenceView or
               value.parent_chunk_id != key for key, value in views.items()):
            raise ContextConstructionError("Post-retrieval evidence views are invalid")
        item_ids = {item.chunk.chunk_id for item in items}
        if not set(views).issubset(item_ids):
            raise ContextConstructionError("Post-retrieval view is outside the frozen evidence package")
        selected_by_id = {
            item.chunk.chunk_id: SelectedEvidence(f"c{index:03d}", item, views.get(item.chunk.chunk_id))
            for index, item in enumerate(items, 1)
        }
        initial = [{"rank": item.rank, "score": item.score,
                    "provenance": _provenance(item, snapshot_id), "text": item.chunk.text}
                   for item in items]
        selected: list[SelectedEvidence] = []
        omitted: list[dict[str, Any]] = []
        reasons: set[str] = set()

        for evidence_item in items:
            candidate = selected_by_id[evidence_item.chunk.chunk_id]
            trial = tuple([*selected, candidate])
            envelope = self.envelope(question, trial, snapshot_id)
            context_chars = len(envelope)
            request_chars = len(system_message) + context_chars
            item_reasons = []
            if context_chars > config.max_context_characters:
                item_reasons.append("CONTEXT_CHARACTER_LIMIT")
            if request_chars > max_generation_input_characters:
                item_reasons.append("GENERATION_INPUT_LIMIT")
            if item_reasons:
                reasons.update(item_reasons)
                omitted.append({"chunk_id": evidence_item.chunk.chunk_id,
                    "citation_id": candidate.citation_id, "reason_codes": item_reasons,
                    "attempted_context_characters": context_chars,
                    "attempted_request_characters": request_chars})
            else:
                selected.append(candidate)

        selected_tuple = tuple(selected)
        user_message = self.envelope(question, selected_tuple, snapshot_id)
        context_chars = len(user_message)
        request_chars = len(system_message) + context_chars
        if not items:
            reason = "NO_RETRIEVED_EVIDENCE"
        elif not selected:
            if reasons == {"CONTEXT_CHARACTER_LIMIT"}:
                reason = "NO_CHUNK_FITS_CONTEXT_BUDGET"
            elif reasons == {"GENERATION_INPUT_LIMIT"}:
                reason = "NO_CHUNK_FITS_GENERATION_INPUT_LIMIT"
            else:
                reason = "NO_CHUNK_FITS_AVAILABLE_BUDGET"
        else:
            reason = None
        citations = [selected_item.manifest_item(snapshot_id) for selected_item in selected_tuple]
        manifest = {
            "schema_version": 1, "run_id": run_id, "corpus_id": corpus_id,
            "snapshot_id": snapshot_id,
            "expected_corpus_fingerprint": expected_corpus_fingerprint,
            "retrieved_evidence": initial,
            "selected_chunks": citations,
            "omitted_chunks": omitted,
            "citation_map": {item["citation_id"]: item["provenance"] for item in citations},
            "rag_config": plain(config.snapshot()), "rag_config_fingerprint": config.fingerprint,
            "prompt_template_version": config.prompt_template_version,
            "context_characters": context_chars,
            "generation_request_characters": request_chars,
            "context_character_limit": config.max_context_characters,
            "generation_input_character_limit": max_generation_input_characters,
            "abstention_reason": reason,
        }
        if views:
            manifest["post_retrieval_evidence_views"] = [views[item.chunk.chunk_id].snapshot()
                for item in items if item.chunk.chunk_id in views]
        return ContextBuildResult(run_id, corpus_id, snapshot_id, expected_corpus_fingerprint,
            question, items, selected_tuple, tuple(omitted), user_message, manifest,
            context_chars, request_chars, reason)
