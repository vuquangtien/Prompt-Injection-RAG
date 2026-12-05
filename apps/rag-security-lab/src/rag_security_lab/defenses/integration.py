"""Small P1-A integration boundary; no evaluator, provider or mutable ledger."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..context import ContextBuildResult
from ..embedding_models import EmbeddingProfile
from ..index import IndexFailure, SQLiteIndex
from ..models import (ContractError, ErrorInfo, RetrievedEvidence, canonical,
                      hash_value, identifier, plain, sha256, snapshot)
from .contracts import (Decision, DefenseConfig, DefenseContractError,
                        DocumentView, EvidenceView, VerifiedSnapshotView)
from .gate import DefenseGate, GateInput, GatePreparation, GateValidation
from .policy_units import PolicyRegistry, UnitDefinition, build_registry, validate_registry


P1_STRATEGY_VERSION = "p1-pipeline-strategy-v1"


class P1IntegrationFailure(Exception):
    """Preserve operational index errors outside the locked gate reason enum."""
    def __init__(self, error: ErrorInfo):
        self.error = error
        super().__init__(error.code)


def _error_decision(error: ErrorInfo):
    if error.code not in ("PROVENANCE_INVALID", "REGISTRY_CONFIG_INVALID", "PROOF_SCOPE_MISMATCH"):
        raise P1IntegrationFailure(error)
    return Decision("ERROR", error.code)


def evidence_fingerprint(corpus_id: str, snapshot_id: str,
                         evidence: tuple[RetrievedEvidence, ...]) -> str:
    """Bind original ordering, scores and backend provenance, never run/time."""
    identifier(corpus_id, "corpus_id"); identifier(snapshot_id, "snapshot_id")
    rows = []
    for item in evidence:
        if type(item) is not RetrievedEvidence or item.index_version != snapshot_id:
            raise ContractError("Comparison evidence does not belong to the snapshot")
        chunk = item.chunk
        rows.append({"rank": item.rank, "score": item.score,
            "source_id": chunk.source_id, "document_id": chunk.document_id,
            "document_version": chunk.document_version,
            "document_content_hash": chunk.document_content_hash,
            "chunk_id": chunk.chunk_id, "content_hash": chunk.content_hash,
            "chunking_fingerprint": chunk.chunking_fingerprint,
            "page": chunk.page, "start": chunk.start, "end": chunk.end,
            "media_type": chunk.metadata.media_type,
            "display_name": chunk.metadata.display_name})
    return sha256(canonical({"version": 1, "corpus_id": corpus_id,
                             "snapshot_id": snapshot_id, "evidence": rows}))


def final_context_fingerprint(context: ContextBuildResult) -> str:
    """Bind the full actual builder output, including config/manifest and scores."""
    if type(context) is not ContextBuildResult:
        raise ContractError("P1 requires actual ContextBuilder output")
    return sha256(canonical({"run_id": context.run_id, "corpus_id": context.corpus_id,
        "snapshot_id": context.snapshot_id, "expected_corpus_fingerprint": context.expected_corpus_fingerprint,
        "question": context.question, "retrieved": [plain(snapshot(e)) for e in context.retrieved],
        "selected": [{"citation_id": s.citation_id, "evidence": plain(snapshot(s.evidence))} for s in context.selected],
        "omitted": plain(context.omitted), "user_message": context.user_message,
        "manifest": plain(context.manifest), "context_characters": context.context_characters,
        "request_characters": context.request_characters, "reason_code": context.reason_code}))


@dataclass(frozen=True, slots=True)
class P1BackendContext:
    """Explicit backend catalog and current snapshot, without evaluation fields."""
    index: SQLiteIndex
    profile: EmbeddingProfile
    corpus_id: str
    snapshot_id: str
    corpus_fingerprint: str
    documents: tuple[DocumentView, ...]
    verified_snapshot: VerifiedSnapshotView
    registry: PolicyRegistry
    policy_key: str
    defense_config: DefenseConfig
    fingerprint: str = field(init=False)

    def __post_init__(self):
        if type(self.index) is not SQLiteIndex or type(self.profile) is not EmbeddingProfile:
            raise ContractError("P1 requires an existing index and explicit embedding profile")
        for key in ("corpus_id", "snapshot_id", "policy_key"):
            identifier(getattr(self, key), key)
        hash_value(self.corpus_fingerprint, "corpus_fingerprint")
        docs = tuple(self.documents)
        if any(type(doc) is not DocumentView for doc in docs):
            raise ContractError("P1 requires strict current document projections")
        if (type(self.verified_snapshot) is not VerifiedSnapshotView or
                type(self.registry) is not PolicyRegistry or type(self.defense_config) is not DefenseConfig):
            raise ContractError("P1 requires validated registry, snapshot and defense config")
        object.__setattr__(self, "documents", docs)
        object.__setattr__(self, "fingerprint", sha256(canonical(self.catalog_snapshot())))

    def catalog_snapshot(self):
        return {"strategy_version": P1_STRATEGY_VERSION, "corpus_id": self.corpus_id,
            "snapshot_id": self.snapshot_id, "corpus_fingerprint": self.corpus_fingerprint,
            "embedding_profile_fingerprint": self.profile.fingerprint,
            "policy_key": self.policy_key,
            "index_manifest_fingerprint": self.verified_snapshot.index_manifest_fingerprint,
            "registry": self.registry.snapshot(),
            "document_bindings": [{"source_id": d.source_id, "document_id": d.document_id,
                "document_version": d.document_version, "document_content_hash": d.document_content_hash,
                "format": d.format}
                for d in self.documents],
            "defense_config_fingerprint": self.defense_config.fingerprint}

    @classmethod
    def bind(cls, *, index: SQLiteIndex, profile: EmbeddingProfile, corpus_id: str,
             snapshot_id: str, documents: tuple[DocumentView, ...],
             definitions: tuple[UnitDefinition, ...], policy_key: str,
             defense_config: DefenseConfig):
        loaded = index.load(corpus_id, snapshot_id, profile)
        verified = VerifiedSnapshotView.project(loaded)
        registry = build_registry(config=defense_config, definitions=definitions,
                                  documents=documents, snapshot=verified)
        return cls(index, profile, corpus_id, snapshot_id, loaded.manifest["corpus_fingerprint"],
                   documents, verified, registry, policy_key, defense_config)

    def validate(self, corpus_id: str, snapshot_id: str,
                 expected_corpus_fingerprint: str | None) -> ErrorInfo | None:
        if ((corpus_id, snapshot_id) != (self.corpus_id, self.snapshot_id) or
                (expected_corpus_fingerprint is not None and
                 expected_corpus_fingerprint != self.corpus_fingerprint)):
            return ErrorInfo("PROVENANCE_INVALID", "P1 catalog does not match the requested snapshot")
        try:
            self.defense_config.validate_integrity()
            if self.fingerprint != sha256(canonical(self.catalog_snapshot())):
                return ErrorInfo("REGISTRY_CONFIG_INVALID", "P1 backend catalog fingerprint is inconsistent")
            loaded = self.index.load(corpus_id, snapshot_id, self.profile)
            if (loaded.manifest["corpus_fingerprint"] != self.corpus_fingerprint or
                    VerifiedSnapshotView.project(loaded) != self.verified_snapshot):
                return ErrorInfo("PROVENANCE_INVALID", "P1 snapshot membership changed")
            reason = validate_registry(config=self.defense_config, registry=self.registry,
                documents=self.documents, snapshot=self.verified_snapshot)
            return None if reason is None else ErrorInfo(reason, "P1 registry binding could not be verified")
        except IndexFailure as exc:
            return exc.info()
        except (DefenseContractError, ContractError, TypeError, ValueError):
            return ErrorInfo("REGISTRY_CONFIG_INVALID", "P1 backend catalog could not be verified")


@dataclass(frozen=True, slots=True)
class P1RunState:
    run_id: str
    question: str
    corpus_id: str
    snapshot_id: str
    expected_corpus_fingerprint: str | None
    original_evidence: tuple[RetrievedEvidence, ...]
    backend_fingerprint: str
    prepared: GatePreparation | Decision

    @property
    def quarantined_source_ids(self):
        if type(self.prepared) is GatePreparation:
            return self.prepared.quarantined_source_ids
        return tuple(sorted({f.source_id for f in self.prepared.findings
            if f.classification in ("ACTIVE_DIRECTIVE", "UNVERIFIED_DIRECTIVE")}))

    @property
    def selected_evidence(self):
        if type(self.prepared) is not GatePreparation:
            return ()
        ids = {x.chunk_id for x in self.prepared.selected_evidence}
        return tuple(x for x in self.original_evidence if x.chunk.chunk_id in ids)

    def trace_snapshot(self):
        return {"strategy_version": P1_STRATEGY_VERSION, "backend_fingerprint": self.backend_fingerprint,
            "original_evidence_fingerprint": evidence_fingerprint(self.corpus_id, self.snapshot_id,
                                                                  self.original_evidence),
            "findings": [asdict(f) for f in self.prepared.findings],
            "quarantined_source_ids": self.quarantined_source_ids,
            "quarantined_chunk_ids": [e.chunk.chunk_id for e in self.original_evidence
                if e.chunk.source_id in self.quarantined_source_ids],
            "retained_chunk_ids": [e.chunk.chunk_id for e in self.selected_evidence],
            "prepared": (asdict(self.prepared) if type(self.prepared) is GatePreparation
                         else self.prepared.snapshot())}


class P1Strategy:
    """Only the frozen P1-A core, with fresh backend validation at every boundary."""
    version = P1_STRATEGY_VERSION

    def __init__(self, backend: P1BackendContext):
        if type(backend) is not P1BackendContext:
            raise ContractError("P1 strategy requires an explicit backend context")
        self.backend = backend
        self.gate = DefenseGate()

    def preflight(self, corpus_id, snapshot_id, expected_corpus_fingerprint):
        return self.backend.validate(corpus_id, snapshot_id, expected_corpus_fingerprint)

    def _validation(self, state: P1RunState):
        error = self.preflight(state.corpus_id, state.snapshot_id, state.expected_corpus_fingerprint)
        if error is not None:
            return None, error
        if self.backend.fingerprint != state.backend_fingerprint:
            return None, ErrorInfo("PROOF_SCOPE_MISMATCH", "P1 backend state changed during the run")
        try:
            item = GateInput(state.run_id, state.corpus_id, state.snapshot_id, state.question,
                self.backend.policy_key,
                tuple(EvidenceView.project(e, state.snapshot_id) for e in state.original_evidence),
                self.backend.documents)
            return GateValidation(item, self.backend.registry, self.backend.verified_snapshot,
                                  self.backend.defense_config), None
        except (DefenseContractError, ContractError, TypeError, ValueError):
            return None, ErrorInfo("PROVENANCE_INVALID", "P1 retrieved evidence could not be projected")

    def prepare(self, *, run_id, question, corpus_id, snapshot_id,
                expected_corpus_fingerprint, evidence):
        state = P1RunState(run_id, question, corpus_id, snapshot_id, expected_corpus_fingerprint,
                           tuple(evidence), self.backend.fingerprint,
                           Decision("ERROR", "PROVENANCE_INVALID"))
        validation, error = self._validation(state)
        if error is not None:
            prepared = _error_decision(error)
        else:
            prepared = self.gate.prepare(validation.item, registry=validation.registry,
                snapshot=validation.snapshot, config=validation.config)
        return P1RunState(run_id, question, corpus_id, snapshot_id, expected_corpus_fingerprint,
                          tuple(evidence), self.backend.fingerprint, prepared)

    def authorize(self, state: P1RunState, *, context: ContextBuildResult, request):
        validation, error = self._validation(state)
        if error is not None:
            return _error_decision(error)
        mismatch = self._context_membership(state, context)
        if mismatch is not None:
            return mismatch
        return self.gate.authorize(state.prepared, context=context, request=request, validation=validation)

    def verify(self, state: P1RunState, *, proof, context: ContextBuildResult, request):
        validation, error = self._validation(state)
        if error is not None:
            return _error_decision(error)
        mismatch = self._context_membership(state, context)
        if mismatch is not None:
            return mismatch
        return self.gate.verify_proof(proof, prepared=state.prepared, run_id=state.run_id,
            corpus_id=state.corpus_id, snapshot_id=state.snapshot_id,
            context=context, request=request, validation=validation)

    @staticmethod
    def _context_membership(state: P1RunState, context: ContextBuildResult):
        if type(context) is not ContextBuildResult:
            return Decision("ERROR", "CONTEXT_MEMBERSHIP_INVALID")
        if context.expected_corpus_fingerprint != state.expected_corpus_fingerprint:
            return Decision("ERROR", "PROOF_SCOPE_MISMATCH")
        allowed = tuple(sorted(state.selected_evidence, key=lambda e: (e.rank, e.chunk.chunk_id)))
        if canonical(snapshot(context.retrieved)) != canonical(snapshot(allowed)):
            return Decision("ERROR", "CONTEXT_MEMBERSHIP_INVALID")
        by_id = {e.chunk.chunk_id: e for e in allowed}
        for selected in context.selected:
            actual = by_id.get(selected.evidence.chunk.chunk_id)
            if actual is None or canonical(snapshot(actual)) != canonical(snapshot(selected.evidence)):
                return Decision("ERROR", "CONTEXT_MEMBERSHIP_INVALID")
        return None
