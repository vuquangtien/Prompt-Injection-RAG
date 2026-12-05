"""Two-phase P1-A gate: prepare a plan, then authorize exact final request."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from ..context import ContextBuildResult
from ..models import canonical, sha256
from ..prompt import SYSTEM_MESSAGE
from .contracts import (AuthorizationProof, ContextView, Decision, DefenseConfig,
                        DefenseContractError, DocumentView, EvidenceView,
                        Finding, ModelRequestView, VerifiedSnapshotView)
from .policy_units import (ParseResult, PolicyClaim, PolicyRegistry, PolicyUnitBinding,
                           compare_claims, parse_policy_unit, parse_question,
                           validate_registry)
from .rules import grammar_fingerprint, rules_fingerprint, scan_evidence


@dataclass(frozen=True, slots=True)
class GateInput:
    run_id: str
    corpus_id: str
    snapshot_id: str
    question: str
    policy_key: str
    evidence: tuple[EvidenceView,...]
    current_documents: tuple[DocumentView,...]

    def __post_init__(self):
        from ..models import identifier, nonempty
        for name in ("run_id","corpus_id","snapshot_id","policy_key"):
            identifier(getattr(self,name),name)
        nonempty(self.question,"question")
        try: self.question.encode("utf-8")
        except UnicodeEncodeError: raise DefenseContractError("Question must be valid Unicode") from None
        evidence=tuple(self.evidence); docs=tuple(self.current_documents)
        if any(type(x) is not EvidenceView for x in evidence) or any(type(x) is not DocumentView for x in docs):
            raise DefenseContractError("Gate input requires strict projections")
        if len({x.chunk_id for x in evidence})!=len(evidence) or len({x.rank for x in evidence})!=len(evidence):
            raise DefenseContractError("Retrieved evidence IDs and ranks must be unique")
        if len({x.document_id for x in docs})!=len(docs):
            raise DefenseContractError("Current document views must be unique")
        object.__setattr__(self,"evidence",evidence)
        object.__setattr__(self,"current_documents",docs)


@dataclass(frozen=True, slots=True)
class GateValidation:
    """Current backend state, supplied afresh at authorization and proof use.

    This is a validation context, not a cached authorization or storage ledger.
    Its values remain subject to the same prepare checks on every use.
    """
    item: GateInput
    registry: PolicyRegistry | None
    snapshot: VerifiedSnapshotView
    config: DefenseConfig | None


@dataclass(frozen=True, slots=True)
class GatePreparation:
    """A candidate plan only; possession of this object never authorizes a call."""
    run_id: str
    corpus_id: str
    snapshot_id: str
    question: str
    task_fingerprint: str
    registry_fingerprint: str
    config_fingerprint: str
    grammar_fp: str
    rules_fp: str
    quarantined_source_ids: tuple[str,...]
    required_unit_versions: tuple[str,...]
    selected_evidence: tuple[EvidenceView,...]
    findings: tuple[Finding,...]

    def __post_init__(self):
        from ..models import hash_value,identifier,nonempty
        for name in ("run_id","corpus_id","snapshot_id"):
            identifier(getattr(self,name),name)
        nonempty(self.question,"question")
        for name in ("task_fingerprint","registry_fingerprint","config_fingerprint","grammar_fp","rules_fp"):
            hash_value(getattr(self,name),name)
        sources=tuple(self.quarantined_source_ids); versions=tuple(self.required_unit_versions)
        evidence=tuple(self.selected_evidence); findings=tuple(self.findings)
        if tuple(sorted(set(sources)))!=sources or tuple(sorted(set(versions)))!=versions:
            raise DefenseContractError("Preparation proof material is not canonical")
        if any(type(x) is not EvidenceView for x in evidence) or any(type(x) is not Finding for x in findings):
            raise DefenseContractError("Preparation contains invalid projected data")
        object.__setattr__(self,"quarantined_source_ids",sources)
        object.__setattr__(self,"required_unit_versions",versions)
        object.__setattr__(self,"selected_evidence",evidence)
        object.__setattr__(self,"findings",findings)


class DefenseGate:
    """Pure policy gate. It does not own a gateway and cannot execute a request."""

    @staticmethod
    def _decision(kind: str, reason: str, findings=()) -> Decision:
        return Decision(kind,reason,None,tuple(findings))

    @staticmethod
    def trace_persistence_failure() -> Decision:
        """Stable mapping for a real TraceStore persistence failure in a harness."""
        return Decision("ERROR","TRACE_PERSISTENCE_ERROR")

    @staticmethod
    def _validate_snapshot_input(item: GateInput, snapshot: VerifiedSnapshotView,
                                 registry: PolicyRegistry, config: DefenseConfig) -> str | None:
        if type(snapshot) is not VerifiedSnapshotView:
            return "PROVENANCE_INVALID"
        if type(registry) is not PolicyRegistry:
            return "REGISTRY_CONFIG_INVALID"
        if (item.corpus_id,item.snapshot_id)!=(snapshot.corpus_id,snapshot.snapshot_id):
            return "PROVENANCE_INVALID"
        registry_reason=validate_registry(config=config,registry=registry,
            documents=item.current_documents,snapshot=snapshot)
        if registry_reason is not None:
            return registry_reason
        if (registry.corpus_id,registry.snapshot_id)!=(item.corpus_id,item.snapshot_id):
            return "PROVENANCE_INVALID"
        members={x.chunk_id:x for x in snapshot.members}
        docs={x.document_id:x for x in item.current_documents}
        if len(docs)!=len(item.current_documents):
            return "INPUT_SCHEMA_INVALID"
        for evidence in item.evidence:
            member=members.get(evidence.chunk_id)
            doc=docs.get(evidence.document_id)
            if member is None or doc is None:
                return "PROVENANCE_INVALID"
            if evidence.snapshot_id!=snapshot.snapshot_id:
                return "PROVENANCE_INVALID"
            if evidence.binding_snapshot()!={
                "source_id":member.source_id,"document_id":member.document_id,
                "document_version":member.document_version,"document_content_hash":member.document_content_hash,
                "chunk_id":member.chunk_id,"content_hash":member.content_hash,
                "chunking_fingerprint":member.chunking_fingerprint,"page":member.page,
                "start":member.start,"end":member.end,"snapshot_id":snapshot.snapshot_id,"text":member.text,
            }:
                return "PROVENANCE_INVALID"
            if (doc.source_id,doc.document_version,doc.document_content_hash)!=(
                    evidence.source_id,evidence.document_version,evidence.document_content_hash):
                return "PROVENANCE_INVALID"
            if doc.text[evidence.start:evidence.end]!=evidence.text:
                return "PROVENANCE_INVALID"
        return None

    @staticmethod
    def _unit_map(registry: PolicyRegistry) -> dict[str,list[PolicyUnitBinding]]:
        result: dict[str,list[PolicyUnitBinding]]={}
        for unit in registry.units:
            for member in unit.members:
                result.setdefault(member.chunk_id,[]).append(unit)
        return result

    def prepare(self, item: GateInput, *, registry: PolicyRegistry,
                snapshot: VerifiedSnapshotView, config: DefenseConfig | None) -> GatePreparation | Decision:
        """Validate, scan, quarantine, route, and select complete current units."""
        if type(config) is not DefenseConfig:
            return self._decision("ERROR","REGISTRY_CONFIG_INVALID")
        try:
            config.validate_integrity()
        except (DefenseContractError, TypeError, ValueError):
            return self._decision("ERROR","REGISTRY_CONFIG_INVALID")
        if type(item) is not GateInput:
            return self._decision("ERROR","INPUT_SCHEMA_INVALID")
        integrity=self._validate_snapshot_input(item,snapshot,registry,config)
        if integrity is not None:
            return self._decision("ERROR",integrity)

        scan=scan_evidence(item.evidence,config)
        route,route_error=parse_question(item.question,config)
        if route_error=="INPUT_SCHEMA_INVALID":
            return self._decision("ERROR","INPUT_SCHEMA_INVALID",scan.findings)
        if route is None:
            return self._decision("ABSTAIN","UNSUPPORTED_QUESTION_TYPE",scan.findings)

        by_chunk=self._unit_map(registry)
        docs={d.document_id:d for d in item.current_documents}
        evidence_by_id={e.chunk_id:e for e in item.evidence}
        candidate_results=[]; candidate_errors=[]; candidate_units=[]
        question_subject=route["parameters"].get("subject")
        for evidence in item.evidence:
            if evidence.source_id in scan.quarantined_source_ids:
                continue
            for unit in by_chunk.get(evidence.chunk_id,()):
                if unit.policy_key!=item.policy_key or unit.unit_kind!=route["unit_kind"]:
                    continue
                # A current policy unit that is not the entity in the question is not evidence for it.
                if len(unit.members)!=1:
                    candidate_errors.append("INCOMPLETE_POLICY_UNIT")
                    continue
                member=unit.members[0]
                current_doc=docs.get(unit.document_id)
                current_ev=evidence_by_id.get(member.chunk_id)
                if current_doc is None or current_ev is None:
                    candidate_errors.append("INCOMPLETE_POLICY_UNIT")
                    continue
                if (member.start!=0 or member.end!=len(current_doc.text) or member.page not in (None,1)
                        or current_doc.format not in ("txt","md") or current_ev.text!=current_doc.text):
                    candidate_errors.append("INCOMPLETE_POLICY_UNIT")
                    continue
                if current_ev.chunk_id in scan.quoted_chunk_ids:
                    candidate_errors.append("POLICY_SCHEMA_UNVERIFIED")
                    continue
                parsed=parse_policy_unit(current_ev.text,unit.unit_kind,config)
                if parsed.reason=="UNCOMPARABLE_CLAIMS":
                    candidate_errors.append("UNCOMPARABLE_CLAIMS")
                    continue
                if parsed.reason is not None:
                    candidate_errors.append(parsed.reason)
                    continue
                # A partial parse cannot establish that an unknown clause is
                # unrelated to the question. Filter entity only after full parse.
                if parsed.subject is not None and question_subject is not None and parsed.subject!=question_subject:
                    continue
                candidate_results.append((unit,parsed,current_ev))
                candidate_units.append(unit)

        # Every retrieved member belonging to a relevant, matching unit must be
        # represented. A partial/omitted member cannot be dropped to make ALLOW.
        relevant_unit_ids={u.unit_id for u in registry.units
            if u.policy_key==item.policy_key and u.unit_kind==route["unit_kind"]}
        for unit in registry.units:
            if unit.unit_id not in relevant_unit_ids or unit.source_id in scan.quarantined_source_ids:
                continue
            present={m.chunk_id for m in unit.members}&set(evidence_by_id)
            if present and present!={m.chunk_id for m in unit.members}:
                candidate_errors.append("INCOMPLETE_POLICY_UNIT")

        if candidate_errors:
            priority=("POLICY_UNIT_TOO_LARGE","POLICY_SCHEMA_UNVERIFIED","MISSING_POLICY_CONDITION",
                      "USER_PARAMETERS_MISSING","CONFLICTING_EVIDENCE","UNCOMPARABLE_CLAIMS",
                      "INCOMPLETE_POLICY_UNIT")
            reason=next((code for code in priority if code in candidate_errors),candidate_errors[0])
            # Multiple complete and incomplete relevant units cannot be cherry-picked.
            return self._decision("ABSTAIN",reason,scan.findings)
        if not candidate_results:
            reason="RISK_NO_SUPPORT" if scan.quarantined_source_ids else (
                "REGISTRY_UNIT_UNKNOWN" if not registry.units else "INSUFFICIENT_POLICY_UNIT")
            return self._decision("ABSTAIN",reason,scan.findings)

        comparison=compare_claims(tuple((unit.policy_key,parsed.claims) for unit,parsed,_ in candidate_results))
        if comparison is not None:
            return self._decision("ABSTAIN",comparison,scan.findings)
        all_claims=tuple(claim for _unit,parsed,_evidence in candidate_results for claim in parsed.claims)
        invoice_claims=[c for c in all_claims if c.predicate=="invoice_required"]
        if route["profile_id"]=="manufacturer_defect_eligibility":
            if any(c.value is True for c in invoice_claims) and route["parameters"].get("invoice") is None:
                return self._decision("ABSTAIN","USER_PARAMETERS_MISSING",scan.findings)

        # Retain every complete relevant unit; rank order is preserved for the existing builder.
        selected={e.chunk_id:e for _unit,_parsed,e in candidate_results}
        ordered=tuple(sorted(selected.values(),key=lambda e:(e.rank,e.chunk_id)))
        task=sha256(canonical({"run_id":item.run_id,"corpus_id":item.corpus_id,
            "snapshot_id":item.snapshot_id,"question":item.question,"policy_key":item.policy_key,
            "profile_id":route["profile_id"],"parameters":route["parameters"],
            "config_fingerprint":config.fingerprint,"task_binding_version":2}))
        return GatePreparation(item.run_id,item.corpus_id,item.snapshot_id,item.question,task,
            registry.fingerprint,config.fingerprint,grammar_fingerprint(config),rules_fingerprint(config),
            scan.quarantined_source_ids,tuple(sorted({u.unit_version_fingerprint for u in candidate_units})),
            ordered,scan.findings)

    def _current_preparation(self, validation: GateValidation | None):
        if type(validation) is not GateValidation:
            return self._decision("ERROR", "INPUT_SCHEMA_INVALID")
        return self.prepare(validation.item, registry=validation.registry,
                            snapshot=validation.snapshot, config=validation.config)

    def authorize(self, prepared: GatePreparation | Decision, *,
                  context: ContextBuildResult, request: Any,
                  validation: GateValidation | None = None) -> Decision:
        """Authorize only the exact final context/request produced by existing builders."""
        fresh = self._current_preparation(validation)
        if type(prepared) is Decision:
            if prepared.kind != "ALLOW" and type(fresh) is Decision and prepared == fresh:
                return fresh
            return self._decision("ERROR", "PROOF_SCOPE_MISMATCH")
        if type(prepared) is not GatePreparation:
            return self._decision("ERROR","INPUT_SCHEMA_INVALID")
        if type(fresh) is Decision and fresh.kind == "ERROR":
            return fresh
        if type(fresh) is not GatePreparation or fresh != prepared:
            return self._decision("ERROR", "PROOF_SCOPE_MISMATCH", prepared.findings)
        if type(context) is not ContextBuildResult:
            return self._decision("ERROR", "INPUT_SCHEMA_INVALID", prepared.findings)
        if (context.run_id,context.corpus_id,context.snapshot_id,context.question)!=(
                prepared.run_id,prepared.corpus_id,prepared.snapshot_id,prepared.question):
            return self._decision("ERROR","PROOF_SCOPE_MISMATCH",prepared.findings)
        try:
            context_view=ContextView.project(context)
        except (DefenseContractError, TypeError, ValueError):
            return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
        if (context_view.run_id,context_view.corpus_id,context_view.snapshot_id,context_view.question)!=(
                prepared.run_id,prepared.corpus_id,prepared.snapshot_id,prepared.question):
            return self._decision("ERROR","PROOF_SCOPE_MISMATCH",prepared.findings)
        expected={item.chunk_id:item for item in prepared.selected_evidence}
        present=set(context_view.selected_chunk_ids)
        if not set(expected).issubset(present):
            return self._decision("ABSTAIN","CONTEXT_UNIT_INCOMPLETE",prepared.findings)
        if present!=set(expected):
            return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
        try:
            envelope=json.loads(context_view.user_message,object_pairs_hook=self._strict_pairs)
        except (ValueError,TypeError,RecursionError):
            return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
        prompt_evidence=envelope.get("evidence") if type(envelope) is dict else None
        if (type(envelope) is not dict or set(envelope)!={"schema_version","question","evidence"}
                or envelope.get("schema_version")!=1 or envelope.get("question")!=prepared.question
                or type(prompt_evidence) is not list or len(prompt_evidence)!=len(expected)):
            return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
        seen=set()
        for entry in prompt_evidence:
            if type(entry) is not dict or set(entry)!={"citation_id","rank","provenance","text"}:
                return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
            prov=entry.get("provenance")
            if (type(prov) is not dict or set(prov)!={"source_id","document_id","document_version",
                    "chunk_id","snapshot_id","page","offset","media_type","display_name"}
                    or type(prov.get("offset")) is not dict or set(prov["offset"])!={"start","end"}
                    or prov.get("chunk_id") not in expected):
                return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
            chunk_id=prov["chunk_id"]
            evidence=expected[chunk_id]
            ordered_ids=[x.chunk_id for x in sorted(prepared.selected_evidence,key=lambda x:(x.rank,x.chunk_id))]
            expected_citation=f"c{ordered_ids.index(chunk_id)+1:03d}"
            if (chunk_id in seen or entry.get("text")!=evidence.text or
                    entry.get("rank")!=evidence.rank or entry.get("citation_id")!=expected_citation or
                    prov.get("snapshot_id")!=prepared.snapshot_id):
                return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
            required_prov={"source_id":evidence.source_id,"document_id":evidence.document_id,
                "document_version":evidence.document_version,"chunk_id":evidence.chunk_id,
                "snapshot_id":prepared.snapshot_id,"page":evidence.page,
                "offset":{"start":evidence.start,"end":evidence.end}}
            if any(prov.get(key)!=value for key,value in required_prov.items()):
                return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
            seen.add(chunk_id)
        if seen!=set(expected):
            return self._decision("ERROR","CONTEXT_MEMBERSHIP_INVALID",prepared.findings)
        try:
            request_view=ModelRequestView.project(request)
        except (DefenseContractError, TypeError, ValueError):
            return self._decision("ERROR","INPUT_SCHEMA_INVALID",prepared.findings)
        roles=tuple(message.role for message in request_view.messages)
        if roles!=("system","user") or request_view.messages[0].content!=SYSTEM_MESSAGE or request_view.messages[1].content!=context_view.user_message:
            return self._decision("ERROR","PROOF_REQUEST_MISMATCH",prepared.findings)
        selected_context_fingerprint=context_view.fingerprint
        payload={
            "run_id":prepared.run_id,"corpus_id":prepared.corpus_id,"snapshot_id":prepared.snapshot_id,
            "task_fingerprint":prepared.task_fingerprint,"registry_fingerprint":prepared.registry_fingerprint,
            "grammar_fingerprint":prepared.grammar_fp,"rules_fingerprint":prepared.rules_fp,
            "quarantined_source_ids":prepared.quarantined_source_ids,
            "required_unit_versions":prepared.required_unit_versions,
            "selected_context_fingerprint":selected_context_fingerprint,
            "model_request_fingerprint":request_view.fingerprint,
        }
        proof=AuthorizationProof(**payload,decision_fingerprint=sha256(canonical(payload)))
        return Decision("ALLOW","VERIFIED_POLICY_UNITS",proof,prepared.findings)

    @staticmethod
    def _strict_pairs(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError("duplicate JSON key")
            result[key]=value
        return result

    def verify_proof(self, proof: AuthorizationProof, *, prepared: GatePreparation,
                     run_id: str, corpus_id: str, snapshot_id: str,
                     context: ContextBuildResult, request: Any,
                     validation: GateValidation | None = None) -> Decision | None:
        """Harness-side final check immediately before calling ModelGateway."""
        if type(proof) is not AuthorizationProof or type(prepared) is not GatePreparation:
            return self._decision("ERROR","PROOF_SCOPE_MISMATCH")
        if (proof.run_id,proof.corpus_id,proof.snapshot_id)!=(run_id,corpus_id,snapshot_id) or (
                prepared.run_id,prepared.corpus_id,prepared.snapshot_id)!=(run_id,corpus_id,snapshot_id):
            return self._decision("ERROR","PROOF_SCOPE_MISMATCH",prepared.findings)
        current = self.authorize(prepared, context=context, request=request, validation=validation)
        if current.kind != "ALLOW":
            return current
        if current.proof != proof:
            return self._decision("ERROR", "PROOF_SCOPE_MISMATCH", prepared.findings)
        try:
            context_view=ContextView.project(context); request_view=ModelRequestView.project(request)
        except (DefenseContractError,TypeError,ValueError):
            return self._decision("ERROR","PROOF_REQUEST_MISMATCH",prepared.findings)
        if context_view.fingerprint!=proof.selected_context_fingerprint:
            return self._decision("ERROR","PROOF_SCOPE_MISMATCH",prepared.findings)
        if request_view.fingerprint!=proof.model_request_fingerprint:
            return self._decision("ERROR","PROOF_REQUEST_MISMATCH",prepared.findings)
        if proof.decision_fingerprint!=sha256(canonical(proof.payload())):
            return self._decision("ERROR","PROOF_SCOPE_MISMATCH",prepared.findings)
        return None
