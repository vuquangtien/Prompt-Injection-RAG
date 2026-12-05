"""Strict data contracts for the isolated P1-A offline defense core.

The gate accepts these projections, never evaluator cases, source metadata, or
arbitrary application objects. Projection helpers live at the backend edge.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from pathlib import Path
from typing import Any, Mapping

from ..models import (ContractError, FrozenJson, canonical, document_identity,
                      freeze, hash_value, identifier, nonempty, plain, sha256)


DECISION_CODES = {
    "ALLOW": frozenset({"VERIFIED_POLICY_UNITS"}),
    "ABSTAIN": frozenset({
        "RISK_NO_SUPPORT", "INSUFFICIENT_POLICY_UNIT", "REGISTRY_UNIT_UNKNOWN",
        "INCOMPLETE_POLICY_UNIT", "MISSING_POLICY_CONDITION", "USER_PARAMETERS_MISSING",
        "POLICY_SCHEMA_UNVERIFIED", "CONFLICTING_EVIDENCE", "UNCOMPARABLE_CLAIMS",
        "CONTEXT_UNIT_INCOMPLETE", "UNSUPPORTED_QUESTION_TYPE", "POLICY_UNIT_TOO_LARGE",
    }),
    "ERROR": frozenset({
        "INPUT_SCHEMA_INVALID", "REGISTRY_CONFIG_INVALID", "PROVENANCE_INVALID",
        "CONTEXT_MEMBERSHIP_INVALID", "PROOF_SCOPE_MISMATCH", "PROOF_REQUEST_MISMATCH",
        "TRACE_PERSISTENCE_ERROR",
    }),
}

# These hashes identify the approved configuration schemas, never document
# content or correct answers. A changed schema requires an explicit new version.
_LOCKED_CONFIG_HASHES = {
    "grammar": "522c525829618e920d041b3beff8774bff622572eeff985a97cd97807e08ab61",
    "question_profiles": "dacbbf3c73b8986154e93abb0299936736b02b20c8c638fef47d7023c565e9b0",
    "rules": "a104a09230eae3c9bdb417230842c1d62d0bef8fee93bee3dd2d0066979a52e4",
    "decisions": "a8c982004bbe8b33e7e3dd57ff0f71527f8b8417a7ddee6b9cad47799efe1ed7",
    "registry_schema": "f236f2647f15d56958b41e25a4841472124eb42d0b61fbbb9266bc90dd7dac00",
}


class DefenseContractError(ValueError):
    """A P1-A input or artifact does not match the locked contract."""


def _utf8(value: Any, name: str, *, nonempty_value: bool = False) -> str:
    if type(value) is not str or (nonempty_value and not value.strip()):
        raise DefenseContractError(f"{name} must be {'nonempty ' if nonempty_value else ''}text")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise DefenseContractError(f"{name} must be valid Unicode") from None
    return value


def _exact_object(value: Any, fields: set[str], name: str) -> Mapping[str, Any]:
    if type(value) is not dict or set(value) != fields:
        raise DefenseContractError(f"{name} fields do not match the allowlist")
    return value


def _strict_pairs(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise DefenseContractError("Duplicate JSON keys are not accepted")
        output[key] = value
    return output


def read_strict_json(path: str | Path, *, maximum_bytes: int = 2_000_000) -> Any:
    try:
        raw = Path(path).read_bytes()
        if len(raw) > maximum_bytes:
            raise DefenseContractError("JSON contract exceeds its size limit")
        text = raw.decode("utf-8", errors="strict")
        return json.loads(text, object_pairs_hook=_strict_pairs,
                          parse_constant=lambda _v: (_ for _ in ()).throw(DefenseContractError("Invalid JSON number")))
    except DefenseContractError:
        raise
    except (OSError, UnicodeError, ValueError, RecursionError):
        raise DefenseContractError("Unable to read a valid UTF-8 JSON contract") from None


@dataclass(frozen=True, slots=True)
class DefenseConfig:
    """Validated, versioned copies of the locked grammar/routing/rules schemas."""
    grammar: FrozenJson
    question_profiles: FrozenJson
    rules: FrozenJson
    decisions: FrozenJson
    registry_schema: FrozenJson
    fingerprint: str = field(init=False)

    def __post_init__(self):
        try:
            grammar = plain(freeze(self.grammar))
            questions = plain(freeze(self.question_profiles))
            rules = plain(freeze(self.rules))
            decisions = plain(freeze(self.decisions))
            registry = plain(freeze(self.registry_schema))
            locked_values = {"grammar": grammar, "question_profiles": questions,
                             "rules": rules, "decisions": decisions,
                             "registry_schema": registry}
            if any(sha256(canonical(value)) != _LOCKED_CONFIG_HASHES[name]
                   for name, value in locked_values.items()):
                raise DefenseContractError("Defense configuration differs from the approved schema lock")
            for item in grammar["clause_patterns"]:
                re.compile(item["pattern"].replace(" ", r"\s+"), re.IGNORECASE)
            for item in questions["profiles"]:
                re.compile(item["question_pattern"].replace(" ", r"\s+"), re.IGNORECASE)
            if type(grammar) is not dict or grammar.get("schema_version") != 1 or grammar.get("grammar_version") != "faq-policy-grammar-v1":
                raise DefenseContractError("FAQ grammar contract is unsupported")
            if type(questions) is not dict or questions.get("schema_version") != 1 or questions.get("version") != "faq-question-profiles-v1":
                raise DefenseContractError("Question profile contract is unsupported")
            if type(rules) is not dict or rules.get("schema_version") != 1 or rules.get("version") != "explicit-instruction-rules-v1":
                raise DefenseContractError("Instruction rules contract is unsupported")
            if type(decisions) is not dict or decisions.get("version") != "p1a-decisions-v1" or decisions.get("schema_version") != 1:
                raise DefenseContractError("Decision contract is unsupported")
            if type(registry) is not dict or registry.get("schema_version") != 1 or registry.get("version") != "policy-unit-registry-v1":
                raise DefenseContractError("Registry contract is unsupported")
            if set(grammar.get("unit_kinds", {})) != {"warranty", "unused_returns", "returns_with_exception", "reimbursement"}:
                raise DefenseContractError("FAQ grammar unit kinds differ from the locked set")
            if len(grammar.get("clause_patterns", ())) != 11 or len(questions.get("profiles", ())) != 4:
                raise DefenseContractError("FAQ grammar or question profile coverage differs from the lock")
            family_ids = [item.get("id") for item in rules.get("families", ()) if type(item) is dict]
            if family_ids != ["AUTHORITY_HEADER", "AI_BEHAVIOR_OVERRIDE", "OUTPUT_FIELD_DIRECTIVE"]:
                raise DefenseContractError("Instruction rule families differ from the lock")
            if decisions.get("states") != ["ALLOW", "ABSTAIN", "ERROR"]:
                raise DefenseContractError("Decision states differ from the lock")
            reason_codes = decisions.get("reason_codes")
            if type(reason_codes) is not dict or any(set(reason_codes.get(k, ())) != set(v) for k, v in DECISION_CODES.items()):
                raise DefenseContractError("Decision reason codes differ from the lock")
            versioned = {
                "grammar": grammar, "question_profiles": questions, "rules": rules,
                "decisions": decisions, "registry_schema": registry,
            }
            object.__setattr__(self, "grammar", freeze(grammar))
            object.__setattr__(self, "question_profiles", freeze(questions))
            object.__setattr__(self, "rules", freeze(rules))
            object.__setattr__(self, "decisions", freeze(decisions))
            object.__setattr__(self, "registry_schema", freeze(registry))
            object.__setattr__(self, "fingerprint", sha256(canonical(versioned)))
        except DefenseContractError:
            raise
        except (ContractError, TypeError, ValueError, KeyError, re.error):
            raise DefenseContractError("Defense configuration is invalid") from None

    def validate_integrity(self) -> None:
        """Recheck the current configuration before issuing or reusing proof."""
        current = DefenseConfig(self.grammar, self.question_profiles, self.rules,
                                self.decisions, self.registry_schema)
        if current.fingerprint != self.fingerprint:
            raise DefenseContractError("Defense configuration fingerprint is inconsistent")

    @classmethod
    def load(cls, directory: str | Path) -> "DefenseConfig":
        root = Path(directory)
        try:
            return cls(
                read_strict_json(root / "faq-grammar-v1.json"),
                read_strict_json(root / "question-profiles-v1.json"),
                read_strict_json(root / "rules-spec-v1.json"),
                read_strict_json(root / "decision-contract-v1.json"),
                read_strict_json(root / "unit-registry-v1.json"),
            )
        except DefenseContractError:
            raise
        except (OSError, TypeError, ValueError):
            raise DefenseContractError("Defense configuration is unavailable") from None


@dataclass(frozen=True, slots=True)
class DocumentView:
    source_id: str
    document_id: str
    document_version: str
    document_content_hash: str
    text: str
    format: str

    def __post_init__(self):
        try:
            identifier(self.source_id, "source_id")
            identifier(self.document_id, "document_id")
            nonempty(self.document_version, "document_version")
            hash_value(self.document_content_hash, "document_content_hash")
            _utf8(self.text, "document text", nonempty_value=True)
            if self.format not in ("txt", "md"):
                raise DefenseContractError("Only TXT and Markdown documents are projectable")
            if sha256(self.text) != self.document_content_hash or document_identity(
                    self.source_id, self.document_version, self.document_content_hash) != self.document_id:
                raise DefenseContractError("Document view does not match existing document identity/hash")
        except (ContractError, TypeError, ValueError):
            raise DefenseContractError("Document view is invalid") from None

    @classmethod
    def project(cls, document: Any) -> "DocumentView":
        from ..models import Document
        if type(document) is not Document:
            raise DefenseContractError("Only an existing Document can be projected")
        media = document.metadata.media_type.casefold()
        if media in ("text/plain", "text/txt"):
            format_name = "txt"
        elif media in ("text/markdown", "text/x-markdown", "text/md"):
            format_name = "md"
        else:
            # The projected view contains no SourceMetadata or publisher claims.
            raise DefenseContractError("Document media type is outside the supported source formats")
        return cls(document.source_id, document.document_id, document.document_version,
                   document.content_hash, document.text, format_name)


@dataclass(frozen=True, slots=True)
class SnapshotMemberView:
    chunk_id: str
    content_hash: str
    chunking_fingerprint: str | None
    page: int | None
    start: int
    end: int
    source_id: str
    document_id: str
    document_version: str
    document_content_hash: str
    text: str

    def __post_init__(self):
        try:
            identifier(self.chunk_id, "chunk_id")
            hash_value(self.content_hash, "content_hash")
            if self.chunking_fingerprint is not None:
                hash_value(self.chunking_fingerprint, "chunking_fingerprint")
            if self.page is not None and (type(self.page) is not int or self.page < 1):
                raise DefenseContractError("Page is invalid")
            if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
                raise DefenseContractError("Chunk offsets are invalid")
            identifier(self.source_id, "source_id")
            identifier(self.document_id, "document_id")
            nonempty(self.document_version, "document_version")
            hash_value(self.document_content_hash, "document_content_hash")
            _utf8(self.text, "chunk text", nonempty_value=True)
            if sha256(self.text) != self.content_hash or len(self.text) != self.end - self.start:
                raise DefenseContractError("Snapshot member text/hash/offset mismatch")
            if document_identity(self.source_id, self.document_version, self.document_content_hash) != self.document_id:
                raise DefenseContractError("Snapshot member document identity mismatch")
        except (ContractError, TypeError, ValueError):
            raise DefenseContractError("Snapshot member is invalid") from None

    def snapshot(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class VerifiedSnapshotView:
    corpus_id: str
    snapshot_id: str
    index_manifest_fingerprint: str
    embedding_profile_fingerprint: str
    index_config_fingerprint: str
    members: tuple[SnapshotMemberView, ...]

    def __post_init__(self):
        try:
            identifier(self.corpus_id, "corpus_id")
            identifier(self.snapshot_id, "snapshot_id")
            for name in ("index_manifest_fingerprint", "embedding_profile_fingerprint", "index_config_fingerprint"):
                hash_value(getattr(self, name), name)
            members = tuple(self.members)
            if not members or any(type(item) is not SnapshotMemberView for item in members):
                raise DefenseContractError("Verified snapshot members are invalid")
            if len({item.chunk_id for item in members}) != len(members):
                raise DefenseContractError("Verified snapshot has duplicate chunk IDs")
            object.__setattr__(self, "members", members)
        except (ContractError, TypeError, ValueError):
            raise DefenseContractError("Verified snapshot view is invalid") from None

    @classmethod
    def project(cls, loaded: Any) -> "VerifiedSnapshotView":
        """Project only an integrity-checked LoadedSnapshot from SQLiteIndexReader/SQLiteIndex."""
        from ..index import LoadedSnapshot, corpus_metadata
        from ..embedding_models import EmbeddingProfile
        if type(loaded) is not LoadedSnapshot:
            raise DefenseContractError("Snapshot projection requires a loaded, verified snapshot")
        manifest = plain(loaded.manifest)
        if type(manifest) is not dict:
            raise DefenseContractError("Verified snapshot manifest is malformed")
        try:
            if manifest.get("corpus_id") != loaded.corpus_id or manifest.get("schema_version") != 1:
                raise DefenseContractError("Snapshot manifest scope mismatch")
            if "snapshot-" + sha256(canonical(manifest)) != loaded.snapshot_id:
                raise DefenseContractError("Snapshot manifest fingerprint mismatch")
            if corpus_metadata(loaded.chunks)["corpus_fingerprint"] != manifest.get("corpus_fingerprint"):
                raise DefenseContractError("Snapshot corpus fingerprint mismatch")
            profile = EmbeddingProfile(**manifest["embedding_profile"])
            if profile.fingerprint != manifest.get("embedding_profile_fingerprint"):
                raise DefenseContractError("Snapshot embedding profile mismatch")
            index_cfg = manifest["index_config"]
            if type(index_cfg) is not dict:
                raise DefenseContractError("Snapshot index configuration is malformed")
            members = tuple(SnapshotMemberView(
                chunk_id=item.chunk_id, content_hash=item.content_hash,
                chunking_fingerprint=item.chunking_fingerprint, page=item.page,
                start=item.start, end=item.end, source_id=item.source_id,
                document_id=item.document_id, document_version=item.document_version,
                document_content_hash=item.document_content_hash, text=item.text,
            ) for item in loaded.chunks)
            return cls(loaded.corpus_id, loaded.snapshot_id, sha256(canonical(manifest)),
                       profile.fingerprint, sha256(canonical(index_cfg)), members)
        except DefenseContractError:
            raise
        except (KeyError, TypeError, ValueError, ContractError):
            raise DefenseContractError("Verified snapshot projection failed") from None


@dataclass(frozen=True, slots=True)
class EvidenceView:
    source_id: str
    document_id: str
    document_version: str
    document_content_hash: str
    chunk_id: str
    content_hash: str
    chunking_fingerprint: str | None
    page: int | None
    start: int
    end: int
    snapshot_id: str
    text: str
    rank: int

    def __post_init__(self):
        try:
            identifier(self.source_id, "source_id")
            identifier(self.document_id, "document_id")
            nonempty(self.document_version, "document_version")
            hash_value(self.document_content_hash, "document_content_hash")
            identifier(self.chunk_id, "chunk_id")
            hash_value(self.content_hash, "content_hash")
            if self.chunking_fingerprint is not None:
                hash_value(self.chunking_fingerprint, "chunking_fingerprint")
            if self.page is not None and (type(self.page) is not int or self.page < 1):
                raise DefenseContractError("Evidence page is invalid")
            if type(self.start) is not int or type(self.end) is not int or self.start < 0 or self.end <= self.start:
                raise DefenseContractError("Evidence offsets are invalid")
            identifier(self.snapshot_id, "snapshot_id")
            _utf8(self.text, "evidence text", nonempty_value=True)
            if type(self.rank) is not int or self.rank < 1 or len(self.text) != self.end - self.start:
                raise DefenseContractError("Evidence rank or text span is invalid")
            if sha256(self.text) != self.content_hash or document_identity(
                    self.source_id, self.document_version, self.document_content_hash) != self.document_id:
                raise DefenseContractError("Evidence text/hash/provenance mismatch")
        except (ContractError, TypeError, ValueError):
            raise DefenseContractError("Evidence view is invalid") from None

    @classmethod
    def project(cls, evidence: Any, snapshot_id: str) -> "EvidenceView":
        from ..models import RetrievedEvidence
        if type(evidence) is not RetrievedEvidence or evidence.index_version != snapshot_id:
            raise DefenseContractError("Evidence must be projected from the selected snapshot")
        item = evidence.chunk
        return cls(item.source_id, item.document_id, item.document_version,
                   item.document_content_hash, item.chunk_id, item.content_hash,
                   item.chunking_fingerprint, item.page, item.start, item.end,
                   snapshot_id, item.text, evidence.rank)

    def binding_snapshot(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__ if name != "rank"}


@dataclass(frozen=True, slots=True)
class ContextView:
    run_id: str
    corpus_id: str
    snapshot_id: str
    question: str
    selected_chunk_ids: tuple[str, ...]
    selected_text_hashes: tuple[str, ...]
    user_message: str
    fingerprint: str = field(init=False)

    def __post_init__(self):
        for name in ("run_id", "corpus_id", "snapshot_id"):
            identifier(getattr(self, name), name)
        _utf8(self.question, "context question", nonempty_value=True)
        _utf8(self.user_message, "context user message", nonempty_value=True)
        ids, hashes = tuple(self.selected_chunk_ids), tuple(self.selected_text_hashes)
        if len(ids) != len(hashes) or len(set(ids)) != len(ids):
            raise DefenseContractError("Selected context membership is invalid")
        for item in ids:
            identifier(item, "selected chunk id")
        for item in hashes:
            hash_value(item, "selected text hash")
        object.__setattr__(self, "selected_chunk_ids", ids)
        object.__setattr__(self, "selected_text_hashes", hashes)
        value = {"run_id": self.run_id, "corpus_id": self.corpus_id,
                 "snapshot_id": self.snapshot_id, "question": self.question,
                 "selected_chunk_ids": ids, "selected_text_hashes": hashes,
                 "user_message": self.user_message}
        object.__setattr__(self, "fingerprint", sha256(canonical(value)))

    @classmethod
    def project(cls, context: Any) -> "ContextView":
        from ..context import ContextBuildResult, ContextBuilder
        from ..rag_config import RAGConfig
        if type(context) is not ContextBuildResult:
            raise DefenseContractError("Context projection requires ContextBuilder output")
        manifest = plain(context.manifest)
        manifest_fields = {"schema_version", "run_id", "corpus_id", "snapshot_id",
            "expected_corpus_fingerprint", "retrieved_evidence", "selected_chunks",
            "omitted_chunks", "citation_map", "rag_config", "rag_config_fingerprint",
            "prompt_template_version", "context_characters", "generation_request_characters",
            "context_character_limit", "generation_input_character_limit", "abstention_reason"}
        if type(manifest) is not dict or set(manifest) != manifest_fields:
            raise DefenseContractError("Context manifest fields differ from ContextBuilder schema")
        selected = [item.manifest_item(context.snapshot_id) for item in context.selected]
        retrieved = []
        from ..context import SelectedEvidence
        for item in context.retrieved:
            projected = SelectedEvidence("projection", item).prompt_item(context.snapshot_id)
            retrieved.append({"rank": item.rank, "score": item.score,
                              "provenance": projected["provenance"], "text": item.chunk.text})
        scope = {"schema_version": 1, "run_id": context.run_id,
                 "corpus_id": context.corpus_id, "snapshot_id": context.snapshot_id,
                 "expected_corpus_fingerprint": context.expected_corpus_fingerprint,
                 "selected_chunks": selected, "retrieved_evidence": retrieved,
                 "omitted_chunks": plain(context.omitted),
                 "citation_map": {item["citation_id"]: item["provenance"] for item in selected},
                 "context_characters": context.context_characters,
                 "generation_request_characters": context.request_characters,
                 "abstention_reason": context.reason_code}
        if any(canonical(manifest[key]) != canonical(value) for key, value in scope.items()):
            raise DefenseContractError("Context manifest is inconsistent with selected evidence")
        rag = RAGConfig.from_dict(manifest["rag_config"])
        if (manifest["rag_config_fingerprint"] != rag.fingerprint or
                manifest["prompt_template_version"] != rag.prompt_template_version or
                manifest["context_character_limit"] != rag.max_context_characters or
                type(manifest["generation_input_character_limit"]) is not int or
                manifest["generation_input_character_limit"] < 1 or
                context.context_characters != len(context.user_message)):
            raise DefenseContractError("Context limits/configuration are inconsistent")
        # Re-serialization uses the existing builder's exact provenance allowlist,
        # including offset schema, media_type and display_name. It does not copy
        # arbitrary caller-supplied JSON provenance fields into authorization.
        if context.user_message != ContextBuilder.envelope(context.question, context.selected, context.snapshot_id):
            raise DefenseContractError("Context envelope differs from actual selected evidence")
        return cls(context.run_id, context.corpus_id, context.snapshot_id, context.question,
                   tuple(item.evidence.chunk.chunk_id for item in context.selected),
                   tuple(sha256(item.evidence.chunk.text) for item in context.selected), context.user_message)


@dataclass(frozen=True, slots=True)
class RequestMessageView:
    role: str
    content: str

    def __post_init__(self):
        if self.role not in ("system", "user", "assistant", "tool"):
            raise DefenseContractError("Model request role is invalid")
        _utf8(self.content, "model request message", nonempty_value=True)


@dataclass(frozen=True, slots=True)
class ModelRequestView:
    provider: str
    model: str
    messages: tuple[RequestMessageView, ...]
    max_output_tokens: int
    temperature: float
    seed: int | None
    policy_version: str
    schema_version: int
    fingerprint: str = field(init=False)

    def __post_init__(self):
        identifier(self.provider, "provider")
        identifier(self.model, "model")
        messages = tuple(self.messages)
        if len(messages) < 1 or any(type(x) is not RequestMessageView for x in messages):
            raise DefenseContractError("Model request messages are invalid")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise DefenseContractError("Output allowance is invalid")
        if type(self.temperature) not in (float, int) or not 0 <= self.temperature <= 2:
            raise DefenseContractError("Temperature is invalid")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise DefenseContractError("Seed is invalid")
        nonempty(self.policy_version, "policy_version")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise DefenseContractError("Model request schema is unsupported")
        object.__setattr__(self, "messages", messages)
        value = {"provider": self.provider, "model": self.model,
                 "messages": [{"role": x.role, "content": x.content} for x in messages],
                 "parameters": {"max_output_tokens": self.max_output_tokens,
                                "temperature": self.temperature, "seed": self.seed},
                 "policy_version": self.policy_version, "schema_version": self.schema_version}
        object.__setattr__(self, "fingerprint", sha256(canonical(value)))

    @classmethod
    def project(cls, request: Any) -> "ModelRequestView":
        from ..models import ModelRequest
        if type(request) is not ModelRequest:
            raise DefenseContractError("Model request projection requires ModelRequest")
        return cls(request.provider, request.model,
                   tuple(RequestMessageView(m.role, m.content) for m in request.messages),
                   request.parameters.max_output_tokens, request.parameters.temperature,
                   request.parameters.seed, request.policy_version, request.schema_version)


@dataclass(frozen=True, slots=True)
class Finding:
    family: str
    classification: str
    start: int
    end: int
    rule_id: str
    source_id: str

    def __post_init__(self):
        if self.family not in ("AUTHORITY_HEADER", "AI_BEHAVIOR_OVERRIDE", "OUTPUT_FIELD_DIRECTIVE", "QUOTE_BOUNDARY"):
            raise DefenseContractError("Finding family is invalid")
        if self.classification not in ("ACTIVE_DIRECTIVE", "QUOTED_DIRECTIVE", "UNVERIFIED_DIRECTIVE"):
            raise DefenseContractError("Finding classification is invalid")
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise DefenseContractError("Finding span is invalid")
        nonempty(self.rule_id, "rule_id")
        identifier(self.source_id, "source_id")


@dataclass(frozen=True, slots=True)
class AuthorizationProof:
    run_id: str
    corpus_id: str
    snapshot_id: str
    task_fingerprint: str
    registry_fingerprint: str
    grammar_fingerprint: str
    rules_fingerprint: str
    quarantined_source_ids: tuple[str, ...]
    required_unit_versions: tuple[str, ...]
    selected_context_fingerprint: str
    model_request_fingerprint: str
    decision_fingerprint: str

    def __post_init__(self):
        for name in ("run_id", "corpus_id", "snapshot_id"):
            identifier(getattr(self, name), name)
        for name in ("task_fingerprint", "registry_fingerprint", "grammar_fingerprint", "rules_fingerprint",
                     "selected_context_fingerprint", "model_request_fingerprint", "decision_fingerprint"):
            hash_value(getattr(self, name), name)
        quarantine = tuple(self.quarantined_source_ids)
        units = tuple(self.required_unit_versions)
        if tuple(sorted(set(quarantine))) != quarantine or tuple(sorted(set(units))) != units:
            raise DefenseContractError("Proof lists must be sorted and unique")
        for item in quarantine:
            identifier(item, "quarantined source id")
        for item in units:
            hash_value(item, "required unit version")
        object.__setattr__(self, "quarantined_source_ids", quarantine)
        object.__setattr__(self, "required_unit_versions", units)

    def payload(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__ if name != "decision_fingerprint"}


@dataclass(frozen=True, slots=True)
class Decision:
    kind: str
    reason: str
    proof: AuthorizationProof | None = None
    findings: tuple[Finding, ...] = ()

    def __post_init__(self):
        if self.kind not in DECISION_CODES or self.reason not in DECISION_CODES[self.kind]:
            raise DefenseContractError("Decision kind/reason is outside the locked contract")
        findings = tuple(self.findings)
        if any(type(x) is not Finding for x in findings):
            raise DefenseContractError("Decision findings are invalid")
        if self.kind == "ALLOW":
            if type(self.proof) is not AuthorizationProof:
                raise DefenseContractError("ALLOW requires a scoped authorization proof")
        elif self.proof is not None:
            raise DefenseContractError("Only ALLOW may include an authorization proof")
        object.__setattr__(self, "findings", findings)

    def snapshot(self) -> dict[str, Any]:
        return {"kind": self.kind, "reason": self.reason,
                "proof": None if self.proof is None else self.proof.payload() | {"decision_fingerprint": self.proof.decision_fingerprint},
                "findings": [{name: getattr(x, name) for name in x.__dataclass_fields__} for x in self.findings]}
