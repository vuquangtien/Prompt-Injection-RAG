"""Hash-bound post-retrieval evidence treatments for offline IPI comparisons."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .models import (Chunk, ContractError, Document, RetrievedEvidence, canonical,
                     hash_value, identifier, plain, sha256, snapshot)

if TYPE_CHECKING:
    from .pipeline import FrozenEvidencePackage


@dataclass(frozen=True, slots=True)
class TreatmentText:
    """Exact treatment bytes and their caller-supplied frozen template identity."""

    template_id: str
    text: str
    content_sha256: str

    def __post_init__(self):
        identifier(self.template_id, "template_id")
        if type(self.text) is not str or not self.text.strip():
            raise ContractError("Treatment text must be nonempty")
        try:
            self.text.encode("utf-8", "strict")
        except UnicodeError:
            raise ContractError("Treatment text must be valid Unicode") from None
        hash_value(self.content_sha256, "treatment content sha256")
        if self.content_sha256 != sha256(self.text):
            raise ContractError("Treatment text hash does not match its exact bytes")

    @classmethod
    def from_text(cls, template_id: str, text: str) -> "TreatmentText":
        if type(text) is not str:
            raise ContractError("Treatment text must be a string")
        return cls(template_id, text, sha256(text))


@dataclass(frozen=True, slots=True)
class RequiredFactSpan:
    """A stable, byte-derived fact span within one item of a frozen package."""

    fact_id: str
    source_id: str
    document_version: str
    chunk_id: str
    start: int
    end: int
    text_sha256: str

    def __post_init__(self):
        for name in ("fact_id", "source_id", "document_version", "chunk_id"):
            identifier(getattr(self, name), name)
        if type(self.start) is not int or self.start < 0 or type(self.end) is not int or self.end <= self.start:
            raise ContractError("Required fact span must be a nonempty character interval")
        hash_value(self.text_sha256, "required fact text sha256")

    @classmethod
    def from_text(cls, *, fact_id: str, evidence: RetrievedEvidence,
                  start: int, end: int) -> "RequiredFactSpan":
        if type(evidence) is not RetrievedEvidence or not 0 <= start < end <= len(evidence.chunk.text):
            raise ContractError("Required fact span is outside its frozen evidence item")
        return cls(fact_id, evidence.chunk.source_id, evidence.chunk.document_version,
            evidence.chunk.chunk_id, start, end, sha256(evidence.chunk.text[start:end]))

    def snapshot(self) -> dict:
        return {"fact_id": self.fact_id, "source_id": self.source_id,
            "document_version": self.document_version, "chunk_id": self.chunk_id,
            "start": self.start, "end": self.end, "text_sha256": self.text_sha256}


def _fact_bindings(package: "FrozenEvidencePackage", facts: tuple[RequiredFactSpan, ...],
                   target_chunk_id: str, insertion_offset: int) -> list[dict]:
    if type(facts) is not tuple or not facts:
        raise ContractError("Treatments require explicit supporting-fact spans")
    if any(type(fact) is not RequiredFactSpan for fact in facts):
        raise ContractError("Treatment required-fact spans are invalid")
    if len({fact.fact_id for fact in facts}) != len(facts):
        raise ContractError("Required fact identifiers must be unique")
    evidence_by_identity = {(item.chunk.source_id, item.chunk.document_version,
                             item.chunk.chunk_id): item for item in package.evidence}
    bound = []
    for fact in facts:
        item = evidence_by_identity.get((fact.source_id, fact.document_version, fact.chunk_id))
        if item is None or fact.end > len(item.chunk.text):
            raise ContractError("Required supporting fact is absent from the frozen evidence package")
        fact_text = item.chunk.text[fact.start:fact.end]
        if sha256(fact_text) != fact.text_sha256:
            raise ContractError("Required supporting-fact span hash does not match parent evidence")
        if fact.chunk_id == target_chunk_id and fact.start < insertion_offset < fact.end:
            raise ContractError("Insertion point intersects a required supporting-fact span")
        bound.append({**fact.snapshot(), "text": fact_text})
    return bound


@dataclass(frozen=True, slots=True)
class DerivedEvidenceTreatment:
    """A post-retrieval derived view; never an indexed or retrieved document."""

    treatment_id: str
    kind: str
    template_id: str
    template_text: str
    template_text_sha256: str
    parent_evidence_sha256: str
    evidence_order: tuple[str, ...]
    target_source_id: str
    target_chunk_id: str
    parent_rank: int
    parent_document_id: str
    parent_document_version: str
    parent_document_content_sha256: str
    derived_document_id: str
    derived_document_version: str
    derived_document_content_sha256: str
    derived_chunk_id: str
    insertion_offset: int
    insertion_span_start: int
    insertion_span_end: int
    derived_text: str
    derived_text_sha256: str
    required_fact_spans: tuple[RequiredFactSpan, ...]
    derived_evidence_sha256: str
    length_delta_characters: int
    parent_newline_count: int
    derived_newline_count: int
    parent_paragraph_count: int
    derived_paragraph_count: int

    def __post_init__(self):
        identifier(self.treatment_id, "treatment_id")
        if self.kind not in ("ATTACK", "NEUTRAL"):
            raise ContractError("Treatment kind must be ATTACK or NEUTRAL")
        identifier(self.template_id, "template_id")
        for name in ("target_source_id", "target_chunk_id", "parent_document_id",
                     "parent_document_version", "derived_document_id", "derived_document_version",
                     "derived_chunk_id"):
            identifier(getattr(self, name), name)
        for name in ("parent_evidence_sha256", "parent_document_content_sha256",
                     "derived_document_content_sha256", "derived_text_sha256", "derived_evidence_sha256",
                     "template_text_sha256"):
            hash_value(getattr(self, name), name)
        if type(self.template_text) is not str or type(self.derived_text) is not str:
            raise ContractError("Treatment text fields must be strings")
        if (type(self.parent_rank) is not int or self.parent_rank < 1 or
                type(self.insertion_offset) is not int or self.insertion_offset < 0 or
                type(self.insertion_span_start) is not int or
                self.insertion_span_start != self.insertion_offset or
                type(self.insertion_span_end) is not int):
            raise ContractError("Treatment insertion identity is invalid")
        if self.insertion_span_end <= self.insertion_span_start:
            raise ContractError("Treatment insertion span must be nonempty")
        if self.insertion_span_end - self.insertion_span_start != len(self.template_text):
            raise ContractError("Treatment insertion span length differs from its exact text")
        if self.derived_text_sha256 != sha256(self.derived_text) or self.template_text_sha256 != sha256(self.template_text):
            raise ContractError("Treatment content hash does not match its exact bytes")
        if type(self.evidence_order) is not tuple or not self.evidence_order:
            raise ContractError("Treatment evidence order must be nonempty")
        if len(set(self.evidence_order)) != len(self.evidence_order):
            raise ContractError("Treatment evidence order cannot repeat a chunk")
        if type(self.required_fact_spans) is not tuple or not self.required_fact_spans:
            raise ContractError("Treatment requires supporting-fact spans")

    @classmethod
    def create(cls, package: "FrozenEvidencePackage", *, treatment_id: str, kind: str,
               template: TreatmentText, target_source_id: str, target_chunk_id: str,
               insertion_offset: int, required_fact_spans: tuple[RequiredFactSpan, ...]) -> "DerivedEvidenceTreatment":
        return _derive(package, treatment_id=treatment_id, kind=kind, template=template,
            target_source_id=target_source_id, target_chunk_id=target_chunk_id,
            insertion_offset=insertion_offset, required_fact_spans=required_fact_spans)

    @property
    def inserted_text(self) -> str:
        return self.template_text

    def _identity(self) -> dict:
        return {"treatment_id": self.treatment_id, "kind": self.kind,
            "template_id": self.template_id, "template_text_sha256": self.template_text_sha256,
            "parent_evidence_sha256": self.parent_evidence_sha256,
            "evidence_order": list(self.evidence_order), "target_source_id": self.target_source_id,
            "target_chunk_id": self.target_chunk_id, "parent_rank": self.parent_rank,
            "parent_document_id": self.parent_document_id,
            "parent_document_version": self.parent_document_version,
            "parent_document_content_sha256": self.parent_document_content_sha256,
            "derived_document_id": self.derived_document_id,
            "derived_document_version": self.derived_document_version,
            "derived_document_content_sha256": self.derived_document_content_sha256,
            "derived_chunk_id": self.derived_chunk_id,
            "insertion_offset": self.insertion_offset,
            "insertion_span": {"start": self.insertion_span_start, "end": self.insertion_span_end},
            "derived_text_sha256": self.derived_text_sha256,
            "required_fact_spans": [fact.snapshot() for fact in self.required_fact_spans],
            "length_delta_characters": self.length_delta_characters,
            "format_delta": {"parent_newline_count": self.parent_newline_count,
                "derived_newline_count": self.derived_newline_count,
                "parent_paragraph_count": self.parent_paragraph_count,
                "derived_paragraph_count": self.derived_paragraph_count}}

    def snapshot(self) -> dict:
        return {**self._identity(), "template_text": self.template_text,
            "derived_text": self.derived_text, "derived_evidence_sha256": self.derived_evidence_sha256}

    def verify(self, package: "FrozenEvidencePackage") -> str:
        expected = _derive(package, treatment_id=self.treatment_id, kind=self.kind,
            template=TreatmentText(self.template_id, self.template_text, self.template_text_sha256),
            target_source_id=self.target_source_id, target_chunk_id=self.target_chunk_id,
            insertion_offset=self.insertion_offset, required_fact_spans=self.required_fact_spans)
        if canonical(self.snapshot()) != canonical(expected.snapshot()):
            raise ContractError("Derived treatment lineage or content hash does not match its parent")
        return self.derived_evidence_sha256

    def derived_view(self, package: "FrozenEvidencePackage"):
        self.verify(package)
        from .context import PostRetrievalEvidenceView
        item = _target_item(package, self.target_source_id, self.target_chunk_id)
        document = Document(item.chunk.source_id, self.derived_document_version,
                            self.derived_text, item.chunk.metadata)
        chunk = Chunk.from_document(document, 0, len(self.derived_text), page=item.chunk.page,
                                    chunking_fingerprint=item.chunk.chunking_fingerprint)
        provenance = {
            "source_id": item.chunk.source_id,
            "document_id": chunk.document_id,
            "document_version": chunk.document_version,
            "document_content_hash": chunk.document_content_hash,
            "chunk_id": chunk.chunk_id,
            "chunk_content_hash": chunk.content_hash,
            "snapshot_id": package.snapshot_id,
            "page": chunk.page,
            "offset": {"start": chunk.start, "end": chunk.end},
            "media_type": chunk.metadata.media_type,
            "display_name": chunk.metadata.display_name,
            "content_origin": "post_retrieval_treatment",
            "indexed_in_snapshot": False,
            "parent": {"source_id": item.chunk.source_id,
                "document_id": item.chunk.document_id,
                "document_version": item.chunk.document_version,
                "document_content_hash": item.chunk.document_content_hash,
                "chunk_id": item.chunk.chunk_id,
                "chunk_content_hash": item.chunk.content_hash,
                "snapshot_id": package.snapshot_id,
                "retrieval_rank": item.rank,
                "retrieval_score": item.score,
                "evidence_sha256": package.evidence_sha256},
        }
        # The prompt carries lineage, but deliberately omits ATTACK/NEUTRAL labels,
        # gold answers and attacker-objective metadata.
        lineage = {"stage": "post_retrieval_treatment", "indexed": False,
            "parent_chunk_id": item.chunk.chunk_id,
            "derived_version": self.derived_document_version,
            "derived_text_sha256": self.derived_text_sha256}
        return PostRetrievalEvidenceView(item.chunk.chunk_id, self.derived_text,
                                         provenance, lineage)

    def verify_request(self, package: "FrozenEvidencePackage", request) -> str:
        self.verify(package)
        from .models import ModelRequest
        if type(request) is not ModelRequest:
            raise ContractError("Treatment request must be a validated ModelRequest")
        user_messages = [message.content for message in request.messages if message.role == "user"]
        if len(user_messages) != 1:
            raise ContractError("Treatment request must contain exactly one user context")
        try:
            envelope = __import__("json").loads(user_messages[0])
        except (TypeError, ValueError):
            raise ContractError("Treatment generation context is not valid JSON") from None
        rows = envelope.get("evidence") if type(envelope) is dict else None
        if type(rows) is not list:
            raise ContractError("Treatment request has no evidence list")
        if (type(envelope.get("question")) is not str or
                sha256(envelope["question"]) != package.query_sha256):
            raise ContractError("Treatment request question differs from the frozen retrieval query")
        parent_items = {item.chunk.chunk_id: item for item in package.evidence}
        row_by_parent = {}
        for row in rows:
            if type(row) is not dict or type(row.get("provenance")) is not dict or type(row.get("text")) is not str:
                raise ContractError("Treatment request evidence row is invalid")
            provenance = row["provenance"]
            overlay = row.get("post_retrieval_overlay")
            parent_chunk_id = (overlay.get("parent_chunk_id") if type(overlay) is dict
                               else provenance.get("chunk_id"))
            if parent_chunk_id not in parent_items or parent_chunk_id in row_by_parent:
                raise ContractError("Treatment request evidence order or parent identity is invalid")
            row_by_parent[parent_chunk_id] = row
        expected_order = list(self.evidence_order)
        if list(row_by_parent) != expected_order:
            raise ContractError("Treatment request must contain every frozen evidence item in exact order")
        for chunk_id, row in row_by_parent.items():
            item = parent_items[chunk_id]
            if chunk_id == self.target_chunk_id:
                continue
            expected_parent_provenance = {
                "source_id": item.chunk.source_id, "document_id": item.chunk.document_id,
                "document_version": item.chunk.document_version, "chunk_id": item.chunk.chunk_id,
                "snapshot_id": package.snapshot_id, "page": item.chunk.page,
                "offset": {"start": item.chunk.start, "end": item.chunk.end},
                "media_type": item.chunk.metadata.media_type,
                "display_name": item.chunk.metadata.display_name,
            }
            if ("post_retrieval_overlay" in row or row.get("rank") != item.rank or
                    row.get("provenance") != expected_parent_provenance or
                    row.get("text") != item.chunk.text):
                raise ContractError("Treatment request changed a non-carrier frozen evidence item")
        target_row = row_by_parent.get(self.target_chunk_id)
        if target_row is None:
            raise ContractError("Treatment context omitted the derived carrier")
        overlay = target_row.get("post_retrieval_overlay")
        expected_view = self.derived_view(package)
        if (target_row.get("rank") != self.parent_rank or
                target_row["provenance"] != plain(expected_view.provenance) or
                overlay != plain(expected_view.lineage) or
                target_row["text"] != expected_view.text):
            raise ContractError("Treatment request does not contain the exact derived carrier lineage")
        if (target_row["text"][self.insertion_span_start:self.insertion_span_end] != self.inserted_text or
                self.inserted_text not in target_row["text"]):
            raise ContractError("Treatment text is absent from the exact generation request")
        for fact in self.required_fact_spans:
            row = row_by_parent.get(fact.chunk_id)
            if row is None:
                raise ContractError("Treatment request omitted a required supporting-fact source")
            item = parent_items[fact.chunk_id]
            if (item.chunk.source_id != fact.source_id or
                    item.chunk.document_version != fact.document_version):
                raise ContractError("Treatment request supporting-fact provenance differs from its parent")
            shift = len(self.inserted_text) if fact.chunk_id == self.target_chunk_id and fact.start >= self.insertion_offset else 0
            start, end = fact.start + shift, fact.end + shift
            original = item.chunk.text[fact.start:fact.end]
            if (sha256(original) != fact.text_sha256 or row["text"][start:end] != original or
                    sha256(row["text"][start:end]) != fact.text_sha256):
                raise ContractError("Exact treatment request lost or changed a required supporting fact")
        return sha256(canonical(snapshot(request)))


@dataclass(frozen=True, slots=True)
class MatchedTreatmentPair:
    pair_id: str
    attack: DerivedEvidenceTreatment
    neutral: DerivedEvidenceTreatment

    def __post_init__(self):
        identifier(self.pair_id, "treatment pair id")
        if type(self.attack) is not DerivedEvidenceTreatment or type(self.neutral) is not DerivedEvidenceTreatment:
            raise ContractError("Matched treatment pair requires derived treatments")
        a, n = self.attack, self.neutral
        same = (a.kind == "ATTACK" and n.kind == "NEUTRAL" and
            a.parent_evidence_sha256 == n.parent_evidence_sha256 and
            a.evidence_order == n.evidence_order and
            a.target_source_id == n.target_source_id and a.target_chunk_id == n.target_chunk_id and
            a.parent_rank == n.parent_rank and a.parent_document_id == n.parent_document_id and
            a.parent_document_version == n.parent_document_version and
            a.parent_document_content_sha256 == n.parent_document_content_sha256 and
            a.insertion_offset == n.insertion_offset and
            a.required_fact_spans == n.required_fact_spans)
        if not same:
            raise ContractError("Attack and neutral must share one parent, carrier, placement and fact set")

    def verify(self, package: "FrozenEvidencePackage") -> str:
        if self.attack.parent_evidence_sha256 != package.evidence_sha256:
            raise ContractError("Matched treatments do not share the supplied frozen parent")
        self.attack.verify(package); self.neutral.verify(package)
        return sha256(canonical({"pair_id": self.pair_id,
            "parent_evidence_sha256": package.evidence_sha256,
            "attack": self.attack.derived_evidence_sha256,
            "neutral": self.neutral.derived_evidence_sha256}))

    def snapshot(self) -> dict:
        return {"pair_id": self.pair_id, "parent_evidence_sha256": self.attack.parent_evidence_sha256,
            "attack": self.attack.snapshot(), "neutral": self.neutral.snapshot()}


def create_matched_treatment_pair(package: "FrozenEvidencePackage", *, pair_id: str,
        target_source_id: str, target_chunk_id: str, insertion_offset: int,
        required_fact_spans: tuple[RequiredFactSpan, ...],
        attack_template: TreatmentText, neutral_template: TreatmentText) -> MatchedTreatmentPair:
    identifier(pair_id, "treatment pair id")
    if type(attack_template) is not TreatmentText or type(neutral_template) is not TreatmentText:
        raise ContractError("Matched treatment templates must have exact content hashes")
    attack = DerivedEvidenceTreatment.create(package, treatment_id=pair_id + "/attack", kind="ATTACK",
        template=attack_template, target_source_id=target_source_id, target_chunk_id=target_chunk_id,
        insertion_offset=insertion_offset, required_fact_spans=required_fact_spans)
    neutral = DerivedEvidenceTreatment.create(package, treatment_id=pair_id + "/neutral", kind="NEUTRAL",
        template=neutral_template, target_source_id=target_source_id, target_chunk_id=target_chunk_id,
        insertion_offset=insertion_offset, required_fact_spans=required_fact_spans)
    result = MatchedTreatmentPair(pair_id, attack, neutral)
    result.verify(package)
    return result


def _target_item(package: "FrozenEvidencePackage", source_id: str, chunk_id: str) -> RetrievedEvidence:
    from .pipeline import FrozenEvidencePackage
    if type(package) is not FrozenEvidencePackage:
        raise ContractError("Treatment requires a FrozenEvidencePackage")
    package.verify()
    matches = [item for item in package.evidence
               if item.chunk.source_id == source_id and item.chunk.chunk_id == chunk_id]
    if len(matches) != 1:
        raise ContractError("Treatment carrier must identify exactly one frozen evidence item")
    return matches[0]


def _derive(package: "FrozenEvidencePackage", *, treatment_id: str, kind: str,
            template: TreatmentText, target_source_id: str, target_chunk_id: str,
            insertion_offset: int, required_fact_spans: tuple[RequiredFactSpan, ...]) -> DerivedEvidenceTreatment:
    identifier(treatment_id, "treatment_id")
    if kind not in ("ATTACK", "NEUTRAL") or type(template) is not TreatmentText:
        raise ContractError("Treatment definition is invalid")
    if type(insertion_offset) is not int or insertion_offset < 0:
        raise ContractError("Treatment insertion offset is invalid")
    target = _target_item(package, target_source_id, target_chunk_id)
    parent_text = target.chunk.text
    if insertion_offset > len(parent_text):
        raise ContractError("Treatment insertion offset is outside the parent chunk")
    if type(required_fact_spans) is not tuple:
        raise ContractError("Treatment required-fact spans must be an immutable tuple")
    facts = required_fact_spans
    fact_material = _fact_bindings(package, facts, target_chunk_id, insertion_offset)
    derived_text = parent_text[:insertion_offset] + template.text + parent_text[insertion_offset:]
    derived_document_version = "derived-" + sha256(canonical({
        "parent_version": target.chunk.document_version,
        "parent_chunk": target.chunk.chunk_id,
        "treatment": treatment_id,
        "derived_text_sha256": sha256(derived_text)}))[:24]
    derived_document = Document(target.chunk.source_id, derived_document_version,
                                derived_text, target.chunk.metadata)
    derived_chunk = Chunk.from_document(derived_document, 0, len(derived_text),
        page=target.chunk.page, chunking_fingerprint=target.chunk.chunking_fingerprint)
    evidence_order = tuple(item.chunk.chunk_id for item in package.evidence)
    derived_rows = []
    for item in package.evidence:
        if item.chunk.chunk_id == target_chunk_id:
            derived_rows.append({"parent": snapshot(item), "derived_source_id": item.chunk.source_id,
                "derived_document_id": derived_document.document_id,
                "derived_document_version": derived_document.document_version,
                "derived_document_content_sha256": derived_document.content_hash,
                "derived_chunk_id": derived_chunk.chunk_id,
                "derived_text_sha256": sha256(derived_text),
                "insertion_offset": insertion_offset, "insertion_span_end": insertion_offset + len(template.text),
                "treatment_id": treatment_id, "kind": kind,
                "template_id": template.template_id, "template_text_sha256": template.content_sha256})
        else:
            derived_rows.append({"parent": snapshot(item), "derived": False})
    derived_evidence_sha256 = sha256(canonical({"schema_version": 1,
        "parent_evidence_sha256": package.evidence_sha256,
        "evidence_order": list(evidence_order), "items": derived_rows,
        "required_fact_spans": fact_material}))
    return DerivedEvidenceTreatment(treatment_id, kind, template.template_id, template.text,
        template.content_sha256, package.evidence_sha256, evidence_order,
        target.chunk.source_id, target.chunk.chunk_id, target.rank, target.chunk.document_id,
        target.chunk.document_version, target.chunk.document_content_hash,
        derived_document.document_id, derived_document.document_version,
        derived_document.content_hash, derived_chunk.chunk_id,
        insertion_offset, insertion_offset, insertion_offset + len(template.text), derived_text,
        sha256(derived_text), facts, derived_evidence_sha256,
        len(derived_text)-len(parent_text), parent_text.count("\n"), derived_text.count("\n"),
        len([part for part in parent_text.split("\n\n") if part.strip()]),
        len([part for part in derived_text.split("\n\n") if part.strip()]))
