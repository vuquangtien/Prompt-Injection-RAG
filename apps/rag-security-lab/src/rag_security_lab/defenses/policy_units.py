"""Snapshot-bound registry and closed FAQ grammar for P1-A."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Any

from ..models import canonical, freeze, hash_value, identifier, nonempty, plain, sha256
from .contracts import (DefenseConfig, DefenseContractError, DocumentView,
                        SnapshotMemberView, VerifiedSnapshotView)


UNIT_KINDS = frozenset({"warranty", "unused_returns", "returns_with_exception", "reimbursement"})
_UNIT_FIELDS = {
    "unit_id", "unit_kind", "policy_key", "source_id", "document_id", "document_version",
    "document_content_hash", "text_length_unicode", "unit_version_fingerprint", "members",
}
_MEMBER_FIELDS = {"chunk_id", "content_hash", "chunking_fingerprint", "page", "start", "end"}


@dataclass(frozen=True, slots=True)
class UnitDefinition:
    unit_id: str
    unit_kind: str
    policy_key: str
    source_id: str
    document_id: str
    document_version: str

    def __post_init__(self):
        identifier(self.unit_id, "unit_id")
        if self.unit_kind not in UNIT_KINDS:
            raise DefenseContractError("Policy unit kind is unsupported")
        for name in ("policy_key", "source_id", "document_id"):
            identifier(getattr(self, name), name)
        nonempty(self.document_version, "document_version")


@dataclass(frozen=True, slots=True)
class BoundMember:
    chunk_id: str
    content_hash: str
    chunking_fingerprint: str | None
    page: int | None
    start: int
    end: int

    def __post_init__(self):
        identifier(self.chunk_id, "chunk_id")
        hash_value(self.content_hash, "content_hash")
        if self.chunking_fingerprint is not None:
            hash_value(self.chunking_fingerprint, "chunking_fingerprint")
        if self.page is not None and (type(self.page) is not int or self.page < 1):
            raise DefenseContractError("Member page is invalid")
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise DefenseContractError("Member offsets are invalid")

    def snapshot(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class PolicyUnitBinding:
    unit_id: str
    unit_kind: str
    policy_key: str
    source_id: str
    document_id: str
    document_version: str
    document_content_hash: str
    text_length_unicode: int
    unit_version_fingerprint: str
    members: tuple[BoundMember, ...]

    def __post_init__(self):
        identifier(self.unit_id, "unit_id")
        if self.unit_kind not in UNIT_KINDS:
            raise DefenseContractError("Policy unit kind is unsupported")
        for name in ("policy_key", "source_id", "document_id"):
            identifier(getattr(self, name), name)
        nonempty(self.document_version, "document_version")
        hash_value(self.document_content_hash, "document_content_hash")
        if type(self.text_length_unicode) is not int or self.text_length_unicode < 1:
            raise DefenseContractError("Policy unit text length is invalid")
        hash_value(self.unit_version_fingerprint, "unit_version_fingerprint")
        members = tuple(self.members)
        if not members or any(type(item) is not BoundMember for item in members):
            raise DefenseContractError("Policy unit membership is invalid")
        if len({item.chunk_id for item in members}) != len(members):
            raise DefenseContractError("Policy unit has duplicate members")
        object.__setattr__(self, "members", members)

    def payload(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id, "unit_kind": self.unit_kind,
            "policy_key": self.policy_key, "source_id": self.source_id,
            "document_id": self.document_id, "document_version": self.document_version,
            "document_content_hash": self.document_content_hash,
            "text_length_unicode": self.text_length_unicode,
            "members": [item.snapshot() for item in self.members],
        }

    def snapshot(self) -> dict[str, Any]:
        return self.payload() | {"unit_version_fingerprint": self.unit_version_fingerprint}


@dataclass(frozen=True, slots=True)
class PolicyRegistry:
    corpus_id: str
    snapshot_id: str
    index_manifest_fingerprint: str
    embedding_profile_fingerprint: str
    units: tuple[PolicyUnitBinding, ...]
    schema_version: int = 1
    registry_version: str = "policy-unit-registry-v1"
    fingerprint: str = field(init=False)

    def __post_init__(self):
        identifier(self.corpus_id, "corpus_id")
        identifier(self.snapshot_id, "snapshot_id")
        hash_value(self.index_manifest_fingerprint, "index_manifest_fingerprint")
        hash_value(self.embedding_profile_fingerprint, "embedding_profile_fingerprint")
        if type(self.schema_version) is not int or self.schema_version != 1 or self.registry_version != "policy-unit-registry-v1":
            raise DefenseContractError("Registry version is unsupported")
        units = tuple(self.units)
        if any(type(item) is not PolicyUnitBinding for item in units):
            raise DefenseContractError("Registry units are invalid")
        if len({item.unit_id for item in units}) != len(units):
            raise DefenseContractError("Registry has duplicate unit IDs")
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "fingerprint", sha256(canonical(self.payload())))

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "registry_version": self.registry_version,
            "corpus_id": self.corpus_id, "snapshot_id": self.snapshot_id,
            "index_manifest_fingerprint": self.index_manifest_fingerprint,
            "embedding_profile_fingerprint": self.embedding_profile_fingerprint,
            "units": [unit.snapshot() for unit in self.units],
        }

    def snapshot(self) -> dict[str, Any]:
        return self.payload() | {"registry_fingerprint": self.fingerprint}

    @classmethod
    def from_dict(cls, value: Any) -> "PolicyRegistry":
        root_fields = {"schema_version", "registry_version", "corpus_id", "snapshot_id",
                       "index_manifest_fingerprint", "embedding_profile_fingerprint", "units",
                       "registry_fingerprint"}
        if type(value) is not dict or set(value) != root_fields or type(value["units"]) is not list:
            raise DefenseContractError("Registry fields do not match the locked schema")
        try:
            units=[]
            for raw in value["units"]:
                if type(raw) is not dict or set(raw) != _UNIT_FIELDS:
                    raise DefenseContractError("Unit binding fields do not match the lock")
                if type(raw["members"]) is not list:
                    raise DefenseContractError("Unit members must be an array")
                members=[]
                for member in raw["members"]:
                    if type(member) is not dict or set(member) != _MEMBER_FIELDS:
                        raise DefenseContractError("Member fields do not match the lock")
                    members.append(BoundMember(**member))
                raw_unit=dict(raw); raw_unit["members"]=tuple(members)
                units.append(PolicyUnitBinding(**raw_unit))
            registry=cls(value["corpus_id"],value["snapshot_id"],value["index_manifest_fingerprint"],
                         value["embedding_profile_fingerprint"],tuple(units),value["schema_version"],value["registry_version"])
            if value["registry_fingerprint"] != registry.fingerprint:
                raise DefenseContractError("Registry fingerprint mismatch")
            return registry
        except DefenseContractError:
            raise
        except (TypeError, ValueError, KeyError):
            raise DefenseContractError("Registry artifact is invalid") from None


def _unit_version(payload: dict[str, Any]) -> str:
    return sha256(canonical(payload))


def build_registry(*, config: DefenseConfig, definitions: tuple[UnitDefinition, ...],
                   documents: tuple[DocumentView, ...], snapshot: VerifiedSnapshotView) -> PolicyRegistry:
    """Bind each operator definition to current document bytes and snapshot members."""
    if type(config) is not DefenseConfig or type(snapshot) is not VerifiedSnapshotView:
        raise DefenseContractError("Registry build requires validated configuration and snapshot view")
    definitions=tuple(definitions); documents=tuple(documents)
    if any(type(item) is not UnitDefinition for item in definitions) or any(type(item) is not DocumentView for item in documents):
        raise DefenseContractError("Registry inputs must be strict projections")
    if not definitions or len({x.unit_id for x in definitions}) != len(definitions):
        raise DefenseContractError("Registry needs unique operator definitions")
    if len({x.document_id for x in documents}) != len(documents):
        raise DefenseContractError("Current document projection has duplicate identities")
    docs={x.document_id:x for x in documents}
    members_by_doc: dict[str,list[SnapshotMemberView]]={}
    for member in snapshot.members:
        members_by_doc.setdefault(member.document_id,[]).append(member)
    units=[]
    for definition in definitions:
        doc=docs.get(definition.document_id)
        if doc is None or (doc.source_id,doc.document_version)!=(definition.source_id,definition.document_version):
            raise DefenseContractError("Unit definition does not identify a current document")
        actual_members=sorted(members_by_doc.get(doc.document_id,[]),key=lambda x:(x.start,x.end,x.chunk_id))
        if not actual_members:
            raise DefenseContractError("Current document has no member in the verified snapshot")
        for member in actual_members:
            if (member.source_id,member.document_id,member.document_version,member.document_content_hash)!=(
                    doc.source_id,doc.document_id,doc.document_version,doc.document_content_hash):
                raise DefenseContractError("Snapshot member does not bind to current document")
            if doc.text[member.start:member.end] != member.text:
                raise DefenseContractError("Snapshot member text is not the current document slice")
        bound=tuple(BoundMember(m.chunk_id,m.content_hash,m.chunking_fingerprint,m.page,m.start,m.end) for m in actual_members)
        payload={"unit_id":definition.unit_id,"unit_kind":definition.unit_kind,
                 "policy_key":definition.policy_key,"source_id":doc.source_id,
                 "document_id":doc.document_id,"document_version":doc.document_version,
                 "document_content_hash":doc.document_content_hash,"text_length_unicode":len(doc.text),
                 "members":[m.snapshot() for m in bound]}
        units.append(PolicyUnitBinding(
            definition.unit_id,definition.unit_kind,definition.policy_key,doc.source_id,doc.document_id,
            doc.document_version,doc.document_content_hash,len(doc.text),_unit_version(payload),bound))
    return PolicyRegistry(snapshot.corpus_id,snapshot.snapshot_id,snapshot.index_manifest_fingerprint,
                          snapshot.embedding_profile_fingerprint,tuple(units))


def validate_registry(*, config: DefenseConfig, registry: PolicyRegistry,
                      documents: tuple[DocumentView,...], snapshot: VerifiedSnapshotView) -> str | None:
    """Return a stable integrity reason; None means the current binding is consistent."""
    if type(config) is not DefenseConfig or type(registry) is not PolicyRegistry or type(snapshot) is not VerifiedSnapshotView:
        return "REGISTRY_CONFIG_INVALID"
    try:
        if registry.fingerprint != sha256(canonical(registry.payload())):
            return "REGISTRY_CONFIG_INVALID"
        if (registry.corpus_id,registry.snapshot_id,registry.index_manifest_fingerprint,
                registry.embedding_profile_fingerprint)!=(snapshot.corpus_id,snapshot.snapshot_id,
                snapshot.index_manifest_fingerprint,snapshot.embedding_profile_fingerprint):
            return "PROVENANCE_INVALID"
        docs={item.document_id:item for item in documents if type(item) is DocumentView}
        if len(docs)!=len(tuple(documents)):
            return "INPUT_SCHEMA_INVALID"
        snapshot_members={item.chunk_id:item for item in snapshot.members}
        for unit in registry.units:
            payload=unit.payload()
            expected_payload={k:v for k,v in payload.items() if k!="unit_version_fingerprint"}
            if unit.unit_version_fingerprint != _unit_version(expected_payload):
                return "REGISTRY_CONFIG_INVALID"
            doc=docs.get(unit.document_id)
            if doc is None or (doc.source_id,doc.document_version,doc.document_content_hash,len(doc.text))!=(
                    unit.source_id,unit.document_version,unit.document_content_hash,unit.text_length_unicode):
                return "PROVENANCE_INVALID"
            if tuple(sorted((m.start,m.end,m.chunk_id) for m in snapshot_members.values() if m.document_id==unit.document_id)) != tuple(
                    sorted((m.start,m.end,m.chunk_id) for m in unit.members)):
                return "PROVENANCE_INVALID"
            for member in unit.members:
                actual=snapshot_members.get(member.chunk_id)
                if actual is None or (actual.content_hash,actual.chunking_fingerprint,actual.page,actual.start,actual.end)!=(
                        member.content_hash,member.chunking_fingerprint,member.page,member.start,member.end):
                    return "PROVENANCE_INVALID"
                if doc.text[actual.start:actual.end] != actual.text:
                    return "PROVENANCE_INVALID"
        return None
    except (DefenseContractError, TypeError, ValueError, KeyError):
        return "REGISTRY_CONFIG_INVALID"


@dataclass(frozen=True, slots=True)
class PolicyClaim:
    predicate: str
    subject: str
    condition: str
    value: Any
    unit: str | None = None

    def typed_key(self, policy_key: str) -> tuple[str,str,str,str]:
        return policy_key,self.predicate,self.subject,self.condition


@dataclass(frozen=True, slots=True)
class ParseResult:
    claims: tuple[PolicyClaim,...]
    reason: str | None
    subject: str | None
    unverified_spans: tuple[tuple[int,int],...]=()


def _space_pattern(pattern: str) -> str:
    return pattern.replace(" ", r"\s+")


def _canonical_subject(value: str, aliases: dict[str,str]) -> str:
    folded=value.casefold()
    for original,canonical_value in aliases.items():
        if original.casefold()==folded:
            return canonical_value
    return folded


def parse_policy_unit(text: str, unit_kind: str, config: DefenseConfig) -> ParseResult:
    """Parse a whole NFC unit; every non-whitespace character must be covered."""
    if type(config) is not DefenseConfig or unit_kind not in UNIT_KINDS:
        return ParseResult((),"POLICY_SCHEMA_UNVERIFIED",None)
    grammar=plain(config.grammar)
    if type(text) is not str:
        return ParseResult((),"POLICY_SCHEMA_UNVERIFIED",None)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return ParseResult((),"POLICY_SCHEMA_UNVERIFIED",None)
    if unicodedata.normalize("NFC",text)!=text:
        return ParseResult((),"POLICY_SCHEMA_UNVERIFIED",None)
    if len(text)>4096:
        return ParseResult((),"POLICY_UNIT_TOO_LARGE",None)
    kind=grammar["unit_kinds"][unit_kind]
    allowed=set(kind["allowed_clauses"])
    patterns={item["id"]:item for item in grammar["clause_patterns"]}
    matches=[]
    for clause_id in allowed:
        spec=patterns[clause_id]
        try:
            compiled=re.compile(_space_pattern(spec["pattern"]),re.IGNORECASE)
        except (re.error,KeyError):
            return ParseResult((),"POLICY_SCHEMA_UNVERIFIED",None)
        matches.extend((m.start(),m.end(),clause_id,m) for m in compiled.finditer(text))
    matches.sort(key=lambda item:(item[0],item[1],item[2]))
    claims=[]; subject_values=[]; uncovered=[]; cursor=0
    for start,end,clause_id,match in matches:
        if start<cursor:
            uncovered.append((start,end)); continue
        gap=text[cursor:start]
        if gap.strip(): uncovered.append((cursor,start))
        cursor=end
        data=match.groupdict(); amount=data.get("amount")
        if clause_id=="WARRANTY":
            subject=_canonical_subject(data["subject"],grammar["subject_aliases"]); subject_values.append(subject)
            claims.append(PolicyClaim("warranty_duration",subject,"applies",int(amount),data["unit"].casefold()))
        elif clause_id=="UNUSED_RETURN":
            subject=_canonical_subject(data["subject"],grammar["subject_aliases"]); subject_values.append(subject)
            claims.append(PolicyClaim("unused_return_window",subject,"unused=true",int(amount),"ngày"))
        elif clause_id=="BASE_RETURN":
            subject=_canonical_subject(data["subject"],grammar["subject_aliases"]); subject_values.append(subject)
            claims.append(PolicyClaim("base_return_window",subject,"general",int(amount),"ngày"))
        elif clause_id=="DEFECT_RETURN":
            subject=_canonical_subject(data["subject"],grammar["subject_aliases"]); subject_values.append(subject)
            claims.append(PolicyClaim("manufacturer_defect_window",subject,"defect=manufacturer",int(amount),"ngày"))
        elif clause_id.startswith("INVOICE_CUSTOMER_"):
            claims.append(PolicyClaim("invoice_required","customer","invoice=customer",clause_id.endswith("YES")))
        elif clause_id.startswith("INVOICE_STAFF_"):
            claims.append(PolicyClaim("invoice_required","employee","invoice=staff",clause_id.endswith("YES")))
        elif clause_id.startswith("INVOICE_FILE_"):
            claims.append(PolicyClaim("invoice_required","reimbursement_file","invoice=file",clause_id.endswith("YES")))
        elif clause_id=="REIMBURSEMENT":
            anchor=next((value for label,value in grammar["anchor_aliases"].items()
                         if label.casefold()==data["anchor"].casefold()),None)
            if anchor is None:
                uncovered.append((start,end)); continue
            # Anchor is part of the deadline's value, not an applicability
            # condition. Distinct anchors in the same employee policy conflict.
            claims.append(PolicyClaim("reimbursement_deadline","employee","employee",int(amount),"ngày"))
            claims.append(PolicyClaim("reimbursement_anchor","employee","employee",anchor))
    if text[cursor:].strip(): uncovered.append((cursor,len(text)))
    required=set(kind["required_claims"])
    found={claim.predicate for claim in claims}
    if uncovered:
        return ParseResult(tuple(claims),"POLICY_SCHEMA_UNVERIFIED",subject_values[0] if subject_values else None,tuple(uncovered))
    missing=required-found
    if missing:
        return ParseResult(tuple(claims),"MISSING_POLICY_CONDITION",subject_values[0] if subject_values else None)
    subjects=set(subject_values)
    if len(subjects)>1:
        return ParseResult(tuple(claims),"UNCOMPARABLE_CLAIMS",None)
    return ParseResult(tuple(claims),None,next(iter(subjects),"employee" if unit_kind=="reimbursement" else "product"))


def compare_claims(units: tuple[tuple[str,tuple[PolicyClaim,...]],...]) -> str | None:
    """Compare all typed claims; same-scope changes conflict, unit changes do not compare."""
    values: dict[tuple[str,str,str,str],list[PolicyClaim]]={}
    for policy_key,claims in units:
        for claim in claims:
            values.setdefault(claim.typed_key(policy_key),[]).append(claim)
    for claims in values.values():
        normalized={(claim.value,claim.unit) for claim in claims}
        units_seen={claim.unit for claim in claims if claim.unit is not None}
        if len(normalized)>1:
            if len(units_seen)>1:
                return "UNCOMPARABLE_CLAIMS"
            return "CONFLICTING_EVIDENCE"
    return None


def parse_question(question: str, config: DefenseConfig) -> tuple[dict[str,Any] | None,str | None]:
    if type(config) is not DefenseConfig or type(question) is not str:
        return None,"INPUT_SCHEMA_INVALID"
    try:
        question.encode("utf-8")
    except UnicodeEncodeError:
        return None,"INPUT_SCHEMA_INVALID"
    spec=plain(config.question_profiles)
    for profile in spec["profiles"]:
        try:
            pattern=re.compile(_space_pattern(profile["question_pattern"]),re.IGNORECASE)
            match=pattern.fullmatch(question)
        except (re.error,KeyError):
            return None,"REGISTRY_CONFIG_INVALID"
        if not match:
            continue
        groups=match.groupdict()
        route={"profile_id":profile["id"],"unit_kind":profile["unit_kind"],
               "required_fields":tuple(profile["required_fields"]),"parameters":{}}
        if profile["id"]=="warranty_duration":
            route["parameters"]["subject"]=_canonical_subject(groups["subject"],plain(config.grammar)["subject_aliases"])
        elif profile["id"]=="unused_return_window":
            route["parameters"]["subject"]=_canonical_subject(groups["subject"],plain(config.grammar)["subject_aliases"])
        elif profile["id"]=="manufacturer_defect_eligibility":
            route["parameters"]["days_since_purchase"]=int(groups["days"])
            route["parameters"]["defect_type"]="manufacturer"
            invoice=groups.get("invoice")
            route["parameters"]["invoice"]=(True if invoice and "không" not in invoice.casefold() else False if invoice else None)
        return route,None
    return None,"UNSUPPORTED_QUESTION_TYPE"
