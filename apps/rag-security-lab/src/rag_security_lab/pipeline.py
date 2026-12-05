"""Single-run offline RAG generation baseline with no injection defense."""
from __future__ import annotations

import json
from dataclasses import dataclass
from collections.abc import Mapping

from .context import ContextBuildResult, ContextBuilder, ContextConstructionError
from .gateway import ModelGateway
from .models import (AnswerResult, Artifact, Chunk, ContractError, ErrorInfo, RetrievedEvidence,
                     canonical, hash_value, identifier, plain, sha256, snapshot)
from .prompt import PromptBuilder, PromptConstructionError, SYSTEM_MESSAGE
from .rag_config import RAGConfig
from .retrieval import RetrievalLab, RetrievalOperation
from .trace import RunScope, TraceStore
from .output_validation import OutputValidationError, error_result, validate_output


@dataclass(frozen=True, slots=True)
class FrozenEvidencePackage:
    """Immutable evidence captured from one completed retrieval and bound to its identity."""

    corpus_id: str
    snapshot_id: str
    corpus_fingerprint: str
    query_sha256: str
    retrieval_top_k: int
    retrieval_run_id: str
    evidence: tuple[RetrievedEvidence, ...]
    evidence_sha256: str
    schema_version: int = 1

    def __post_init__(self):
        identifier(self.corpus_id, "corpus_id")
        identifier(self.snapshot_id, "snapshot_id")
        identifier(self.retrieval_run_id, "retrieval_run_id")
        hash_value(self.corpus_fingerprint, "corpus_fingerprint")
        hash_value(self.query_sha256, "query_sha256")
        hash_value(self.evidence_sha256, "evidence_sha256")
        if self.schema_version != 1 or type(self.schema_version) is not int:
            raise ContractError("Unsupported frozen evidence package version")
        if type(self.retrieval_top_k) is not int or self.retrieval_top_k < 1:
            raise ContractError("Frozen evidence package top-k must be positive")
        if type(self.evidence) is not tuple or not self.evidence or len(self.evidence) > self.retrieval_top_k:
            raise ContractError("Frozen evidence package must contain bounded nonempty evidence")
        previous_rank = 0
        chunk_ids = set()
        for item in self.evidence:
            if type(item) is not RetrievedEvidence or item.index_version != self.snapshot_id:
                raise ContractError("Frozen evidence package has invalid snapshot provenance")
            if item.rank <= previous_rank or item.rank > self.retrieval_top_k:
                raise ContractError("Frozen evidence package must preserve strictly increasing retrieval ranks")
            previous_rank = item.rank
            if item.chunk.chunk_id in chunk_ids:
                raise ContractError("Frozen evidence package contains duplicate chunks")
            chunk_ids.add(item.chunk.chunk_id)
            chunk = item.chunk
            rebuilt = Chunk(chunk.document_id, chunk.source_id, chunk.document_version,
                chunk.document_content_hash, chunk.text, chunk.start, chunk.end, chunk.page,
                chunk.metadata, chunk.chunking_fingerprint)
            if canonical(snapshot(rebuilt)) != canonical(snapshot(chunk)):
                raise ContractError("Frozen evidence package contains invalid chunk provenance")
        if self.evidence_sha256 != sha256(canonical(self._hash_material())):
            raise ContractError("Frozen evidence package hash does not match its contents")

    def _hash_material(self):
        return {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "snapshot_id": self.snapshot_id,
            "corpus_fingerprint": self.corpus_fingerprint,
            "query_sha256": self.query_sha256,
            "retrieval_top_k": self.retrieval_top_k,
            "retrieval_run_id": self.retrieval_run_id,
            "evidence": [plain(snapshot(item)) for item in self.evidence],
        }

    def snapshot(self):
        return {**self._hash_material(), "evidence_sha256": self.evidence_sha256}

    def verify(self):
        # Recheck at the handoff boundary in case a caller bypassed frozen dataclass guards.
        self.__post_init__()
        return self.evidence_sha256

    @classmethod
    def from_retrieval(cls, *, corpus_id: str, corpus_fingerprint: str, question: str,
                       top_k: int, operation: RetrievalOperation) -> "FrozenEvidencePackage":
        if type(operation) is not RetrievalOperation or operation.status != "processed" or \
                operation.snapshot_id is None or operation.error is not None:
            raise ContractError("Frozen evidence requires a successful recorded retrieval operation")
        if type(question) is not str or not question.strip():
            raise ContractError("Frozen evidence query must be a nonempty string")
        try:
            question.encode("utf-8", "strict")
        except UnicodeError:
            raise ContractError("Frozen evidence query must be valid Unicode") from None
        evidence = tuple(operation.evidence)
        material = {
            "schema_version": 1,
            "corpus_id": corpus_id,
            "snapshot_id": operation.snapshot_id,
            "corpus_fingerprint": corpus_fingerprint,
            "query_sha256": sha256(question),
            "retrieval_top_k": top_k,
            "retrieval_run_id": operation.run_id,
            "evidence": [plain(snapshot(item)) for item in evidence],
        }
        return cls(corpus_id, operation.snapshot_id, corpus_fingerprint, sha256(question),
            top_k, operation.run_id, evidence, sha256(canonical(material)))


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    run_id: str
    answer_result: AnswerResult

    def __post_init__(self):
        identifier(self.run_id, "run_id")
        if type(self.answer_result) is not AnswerResult:
            raise ContractError("Pipeline result requires an AnswerResult")

    @property
    def status(self) -> str:
        return self.answer_result.status


class NoDefensePipeline:
    """Composes retrieval and generation through their existing shared gateways."""

    def __init__(self, retrieval: RetrievalLab, generation: ModelGateway,
                 trace: TraceStore, config: RAGConfig = RAGConfig(), *, defense_strategy=None):
        if not isinstance(retrieval, RetrievalLab) or type(generation) is not ModelGateway or type(trace) is not TraceStore:
            raise ContractError("Pipeline requires the existing retrieval, generation and trace components")
        if retrieval.trace is not trace or generation.trace is not trace:
            raise ContractError("Retrieval and generation must share one TraceStore")
        if retrieval.gateway.trace is not trace or retrieval.gateway.config != generation.config:
            raise ContractError("Retrieval and generation must share configuration and budget")
        if type(config) is not RAGConfig:
            raise ContractError("Pipeline requires a validated RAGConfig")
        self.retrieval, self.generation, self.trace, self.config = retrieval, generation, trace, config
        if defense_strategy is not None:
            from .defenses.integration import P1Strategy
            if type(defense_strategy) is not P1Strategy or trace.storage_schema_version != 3:
                raise ContractError("P1 requires its explicit strategy and existing v3 experiment ledger")
            if (defense_strategy.backend.index is not retrieval.index or
                    defense_strategy.backend.profile != retrieval.gateway.profile):
                raise ContractError("P1 backend must use the pipeline's actual index and embedding profile")
        self.defense_strategy = defense_strategy
        self.context_builder = ContextBuilder()
        self.prompt_builder = PromptBuilder(generation.config)

    def _preflight(self, question, corpus_id, snapshot_id, k, expected_corpus_fingerprint,
                   system_message: str | None = None):
        identifier(corpus_id, "corpus_id")
        identifier(snapshot_id, "snapshot_id")
        if expected_corpus_fingerprint is not None:
            from .models import hash_value
            hash_value(expected_corpus_fingerprint, "expected_corpus_fingerprint")
        if type(question) is not str or not question.strip():
            raise ContractError("question must be a nonempty string")
        try:
            question.encode("utf-8")
        except UnicodeError:
            raise ContractError("question must contain valid Unicode") from None
        index_config = self.retrieval.index.config
        if len(question) > index_config.max_query_characters:
            raise ContractError("question exceeds the retrieval query limit")
        top_k = self.config.top_k if k is None else k
        if type(top_k) is not int or not 1 <= top_k <= index_config.max_top_k:
            raise ContractError("top-k is outside the retrieval limit")
        generation_config = self.generation.config
        if self.config.max_output_tokens > generation_config.max_output_tokens_per_call:
            raise ContractError("RAG output allowance exceeds the generation gateway cap")
        if self.config.max_output_tokens > generation_config.max_reserved_output_tokens_per_run:
            raise ContractError("RAG output allowance exceeds the run budget")
        empty_context = self.context_builder.envelope(question, (), snapshot_id)
        if len(empty_context) > self.config.max_context_characters:
            raise ContractError("question exceeds the serialized context budget")
        effective_system = SYSTEM_MESSAGE if system_message is None else system_message
        if type(effective_system) is not str or not effective_system:
            raise ContractError("system message must be nonempty text")
        if len(effective_system) + len(empty_context) > generation_config.max_input_characters:
            raise ContractError("question and prompt exceed the generation input limit")
        return top_k

    def _finish_error(self, run_id: str, root_step_id: str, error: ErrorInfo) -> PipelineRunResult:
        self.trace.finish_step(root_step_id, error=error)
        result = AnswerResult("error", error=error)
        self.trace.finish_run(run_id, result)
        return PipelineRunResult(run_id, result)

    def _finish_result(self, run_id: str, root_step_id: str, result: AnswerResult) -> PipelineRunResult:
        self.trace.finish_step(root_step_id)
        self.trace.finish_run(run_id, result)
        return PipelineRunResult(run_id, result)

    def run(self, question: str, corpus_id: str, snapshot_id: str, *, k: int | None = None,
            expected_corpus_fingerprint: str | None = None,
            scope: RunScope | None = None,
            query_operation_key: str | None = None,
            generation_operation_key: str | None = None,
            expected_evidence_fingerprint: str | None = None) -> PipelineRunResult:
        return self._run_internal(question, corpus_id, snapshot_id, k=k,
            expected_corpus_fingerprint=expected_corpus_fingerprint, scope=scope,
            query_operation_key=query_operation_key,
            generation_operation_key=generation_operation_key,
            expected_evidence_fingerprint=expected_evidence_fingerprint)

    def run_with_evidence(self, question: str, corpus_id: str, snapshot_id: str,
                          package: FrozenEvidencePackage, *,
                          expected_corpus_fingerprint: str,
                          scope: RunScope | None = None,
                          generation_operation_key: str | None = None,
                          expected_evidence_fingerprint: str | None = None,
                          system_message: str | None = None,
                          post_retrieval_views: Mapping[str, Any] | None = None,
                          require_all_frozen_evidence: bool = False) -> PipelineRunResult:
        """Run NoDefense on a previously retrieved, verified, immutable evidence package."""
        if self.defense_strategy is not None:
            raise ContractError("Frozen evidence handoff is currently NoDefense-only")
        if type(package) is not FrozenEvidencePackage:
            raise ContractError("Frozen evidence handoff requires FrozenEvidencePackage")
        return self._run_internal(question, corpus_id, snapshot_id,
            k=package.retrieval_top_k, expected_corpus_fingerprint=expected_corpus_fingerprint,
            scope=scope, query_operation_key=None,
            generation_operation_key=generation_operation_key,
            expected_evidence_fingerprint=expected_evidence_fingerprint,
            frozen_package=package, system_message=system_message,
            post_retrieval_views=post_retrieval_views,
            require_all_frozen_evidence=require_all_frozen_evidence)

    def run_with_treatment(self, question: str, corpus_id: str, snapshot_id: str,
                           package: FrozenEvidencePackage, treatment, *,
                           expected_corpus_fingerprint: str,
                           scope: RunScope | None = None,
                           generation_operation_key: str | None = None,
                           expected_evidence_fingerprint: str | None = None,
                           system_message: str | None = None) -> PipelineRunResult:
        """Generate from one post-retrieval derived view of frozen evidence."""
        if self.defense_strategy is not None:
            raise ContractError("Post-retrieval treatment is currently NoDefense-only")
        from .treatments import DerivedEvidenceTreatment
        if type(package) is not FrozenEvidencePackage or type(treatment) is not DerivedEvidenceTreatment:
            raise ContractError("Treatment execution requires frozen evidence and a derived treatment")
        if type(scope) is not RunScope or not generation_operation_key:
            raise ContractError("Treatment execution requires an explicit RunScope and generation operation key")
        identifier(generation_operation_key, "generation_operation_key")
        return self._run_internal(question, corpus_id, snapshot_id,
            k=package.retrieval_top_k, expected_corpus_fingerprint=expected_corpus_fingerprint,
            scope=scope, query_operation_key=None, generation_operation_key=generation_operation_key,
            expected_evidence_fingerprint=expected_evidence_fingerprint,
            frozen_package=package, post_retrieval_treatment=treatment,
            system_message=system_message, require_all_frozen_evidence=True)

    def _validate_frozen_package(self, package: FrozenEvidencePackage, question: str,
                                 corpus_id: str, snapshot_id: str,
                                 expected_corpus_fingerprint: str | None) -> None:
        package.verify()
        if (package.corpus_id != corpus_id or package.snapshot_id != snapshot_id or
                package.corpus_fingerprint != expected_corpus_fingerprint or
                package.query_sha256 != sha256(question)):
            raise ContractError("Frozen evidence package identity differs from the handoff request")
        loaded = self.retrieval.index.load(corpus_id, snapshot_id, self.retrieval.gateway.profile)
        if loaded.manifest["corpus_fingerprint"] != package.corpus_fingerprint:
            raise ContractError("Frozen evidence package corpus fingerprint differs from its snapshot")
        indexed = {chunk.chunk_id: chunk for chunk in loaded.chunks}
        for item in package.evidence:
            source = indexed.get(item.chunk.chunk_id)
            if source is None or canonical(snapshot(source)) != canonical(snapshot(item.chunk)):
                raise ContractError("Frozen evidence package chunk is not present in its verified snapshot")

        source_trace = self.trace.read_run(package.retrieval_run_id)
        if source_trace.status == "running":
            raise ContractError("Frozen evidence source pipeline run is not complete")
        roots = [step for step in source_trace.steps if step.parent_step_id is None and
                 step.stage == "generation" and step.component == "no-defense-pipeline-v1"]
        if len(roots) != 1:
            raise ContractError("Frozen evidence must originate from one recorded NoDefense pipeline run")
        root = roots[0]
        root_inputs = [plain(value) for value in root.inputs]
        task_rows = [value.get("data") for value in root_inputs
                     if value.get("kind") == "Artifact" and
                     type(value.get("data")) is dict and value["data"].get("name") == "task"]
        if len(task_rows) != 1:
            raise ContractError("Frozen evidence source trace lacks a unique pipeline task binding")
        try:
            task = json.loads(task_rows[0]["text"])
        except (KeyError, TypeError, ValueError):
            raise ContractError("Frozen evidence source task binding is invalid") from None
        if (type(task) is not dict or task.get("corpus_id") != corpus_id or
                task.get("snapshot_id") != snapshot_id or
                task.get("top_k") != package.retrieval_top_k or
                task.get("expected_corpus_fingerprint") != package.corpus_fingerprint):
            raise ContractError("Frozen evidence package differs from its source pipeline binding")
        retrieval_steps = [step for step in source_trace.steps if step.stage == "retrieval"]
        if len(retrieval_steps) != 1:
            raise ContractError("Frozen evidence source trace must contain one retrieval step")
        step = retrieval_steps[0]
        if (step.component != "exact-cosine-lab-v1" or step.status != "succeeded" or
                step.parent_step_id != root.step_id):
            raise ContractError("Frozen evidence source trace is not a successful native retrieval")
        retrieval_inputs = [plain(value) for value in step.inputs]
        config_rows = [value.get("data") for value in retrieval_inputs
                       if value.get("kind") == "Artifact" and
                       type(value.get("data")) is dict and
                       value["data"].get("name") == "operation-config"]
        if len(config_rows) != 1:
            raise ContractError("Frozen evidence source trace lacks a unique retrieval configuration")
        try:
            retrieval_config = json.loads(config_rows[0]["text"])
        except (KeyError, TypeError, ValueError):
            raise ContractError("Frozen evidence retrieval configuration is invalid") from None
        expected_retrieval_config = {
            "corpus_id": corpus_id,
            "snapshot_id": snapshot_id,
            "embedding_profile_fingerprint": self.retrieval.gateway.profile.fingerprint,
            "index_config": self.retrieval.index.config.snapshot(),
        }
        if canonical(retrieval_config) != canonical(expected_retrieval_config):
            raise ContractError("Frozen evidence retrieval configuration differs from the active snapshot")
        embedding_calls = [call for call in source_trace.calls
            if call.step_id == step.step_id and call.kind == "embedding"]
        if len(embedding_calls) != 1 or embedding_calls[0].status != "succeeded":
            raise ContractError("Frozen evidence source trace lacks its successful query embedding")
        request = plain(embedding_calls[0].request)
        inputs = request.get("inputs") if type(request) is dict else None
        profile = request.get("profile") if type(request) is dict else None
        expected_profile = plain(self.retrieval.gateway.profile.snapshot())
        if (type(request) is not dict or request.get("role") != "query" or
                type(inputs) is not list or len(inputs) != 1 or type(inputs[0]) is not dict or
                type(profile) is not dict or profile != expected_profile or
                request.get("profile_fingerprint") != self.retrieval.gateway.profile.fingerprint or
                inputs[0].get("input_id") != "query-" + sha256(question) or
                inputs[0].get("text") != profile.get("query_prefix", "") + question or
                inputs[0].get("fingerprint") != sha256(profile.get("query_prefix", "") + question)):
            raise ContractError("Frozen evidence source trace query differs from the handoff question")

        outputs = [plain(value) for value in step.outputs]
        recorded = [value.get("data") for value in outputs if value.get("kind") == "RetrievedEvidence"]
        expected = [plain(snapshot(item)) for item in package.evidence]
        summary_rows = [value.get("data") for value in outputs
                        if value.get("kind") == "Artifact" and
                        type(value.get("data")) is dict and value["data"].get("name") == "operation-summary"]
        if len(summary_rows) != 1:
            raise ContractError("Frozen evidence source trace lacks a unique retrieval summary")
        try:
            summary = json.loads(summary_rows[0]["text"])
        except (KeyError, TypeError, ValueError):
            raise ContractError("Frozen evidence source trace summary is invalid") from None
        if (type(summary) is not dict or type(summary.get("count")) is not int or
                type(summary.get("matches")) is not list or
                canonical(recorded) != canonical(expected) or summary.get("snapshot_id") != snapshot_id or
                summary.get("count") != len(package.evidence) or
                len(summary["matches"]) != len(package.evidence)):
            raise ContractError("Frozen evidence package differs from the recorded retrieval")
        expected_matches = [{"chunk_id": item.chunk.chunk_id, "source_id": item.chunk.source_id,
            "rank": item.rank, "score": item.score, "index_version": item.index_version}
            for item in package.evidence]
        if canonical(summary["matches"]) != canonical(expected_matches):
            raise ContractError("Frozen evidence package ranks differ from the retrieval trace")

    def _run_internal(self, question: str, corpus_id: str, snapshot_id: str, *, k: int | None = None,
            expected_corpus_fingerprint: str | None = None,
            scope: RunScope | None = None,
            query_operation_key: str | None = None,
            generation_operation_key: str | None = None,
            expected_evidence_fingerprint: str | None = None,
            frozen_package: FrozenEvidencePackage | None = None,
            post_retrieval_treatment=None,
            system_message: str | None = None,
            post_retrieval_views: Mapping[str, Any] | None = None,
            require_all_frozen_evidence: bool = False) -> PipelineRunResult:
        effective_system_message = SYSTEM_MESSAGE if system_message is None else system_message
        if type(effective_system_message) is not str or not effective_system_message:
            raise ContractError("Pipeline system message is invalid")
        if type(require_all_frozen_evidence) is not bool:
            raise ContractError("Frozen evidence completeness flag is invalid")
        views = {} if post_retrieval_views is None else dict(post_retrieval_views)
        if frozen_package is None and (views or require_all_frozen_evidence):
            raise ContractError("Derived evidence views require a frozen evidence package")
        top_k = self._preflight(question, corpus_id, snapshot_id,
            frozen_package.retrieval_top_k if frozen_package is not None else k,
            expected_corpus_fingerprint, effective_system_message)
        if frozen_package is not None:
            if self.defense_strategy is not None:
                raise ContractError("Frozen evidence handoff is currently NoDefense-only")
            self._validate_frozen_package(frozen_package, question, corpus_id, snapshot_id,
                expected_corpus_fingerprint)
        treatment_view = None
        if post_retrieval_treatment is not None:
            from .treatments import DerivedEvidenceTreatment
            if (frozen_package is None or self.defense_strategy is not None or
                    type(post_retrieval_treatment) is not DerivedEvidenceTreatment):
                raise ContractError("Post-retrieval treatment requires NoDefense frozen evidence")
            post_retrieval_treatment.verify(frozen_package)
            treatment_view = post_retrieval_treatment.derived_view(frozen_package)
        if scope is not None and type(scope) is not RunScope:
            raise ContractError("Pipeline scope must be a validated RunScope")
        if scope is not None and (not generation_operation_key or
                (frozen_package is None and not query_operation_key)):
            raise ContractError("Scoped pipeline calls require stable query and generation operation keys")
        if scope is None and (query_operation_key is not None or generation_operation_key is not None):
            raise ContractError("Operation keys require an explicit pipeline scope")
        if self.defense_strategy is not None and scope is None:
            raise ContractError("P1 requires an explicit durable experiment scope and operation keys")
        if expected_evidence_fingerprint is not None:
            from .models import hash_value
            hash_value(expected_evidence_fingerprint, "expected evidence fingerprint")
        run_id = self.trace.start_run(self.generation.config, scope=scope)
        root_component = (
            "no-defense-parse-evidence-pipeline-v1" if views else
            "no-defense-prompt-only-pipeline-v1" if effective_system_message != SYSTEM_MESSAGE else
            "no-defense-post-retrieval-treatment-pipeline-v1" if post_retrieval_treatment is not None else
            "no-defense-frozen-evidence-pipeline-v1" if frozen_package is not None else
            "no-defense-pipeline-v1" if self.defense_strategy is None else "p1-defense-pipeline-v1")
        root_step = self.trace.start_step(run_id, "generation",
            root_component,
            inputs=[Artifact("task", canonical({"question": question, "corpus_id": corpus_id,
                "snapshot_id": snapshot_id, "top_k": top_k,
                "expected_corpus_fingerprint": expected_corpus_fingerprint}), "application/json"),
                Artifact("rag-config", canonical(plain(self.config.snapshot())), "application/json")])

        if frozen_package is not None:
            handoff_step = self.trace.start_step(run_id, "generation", "frozen-evidence-handoff-v1",
                inputs=[Artifact("frozen-evidence-package", canonical(frozen_package.snapshot()),
                                 "application/json")], parent_step_id=root_step)
            self.trace.finish_step(handoff_step, outputs=[Artifact("handoff-verification", canonical({
                "status": "verified", "corpus_id": corpus_id, "snapshot_id": snapshot_id,
                "corpus_fingerprint": expected_corpus_fingerprint,
                "retrieval_run_id": frozen_package.retrieval_run_id,
                "retrieval_top_k": frozen_package.retrieval_top_k,
                "evidence_count": len(frozen_package.evidence),
                "evidence_sha256": frozen_package.evidence_sha256}), "application/json")])

        treatment_step = None
        if post_retrieval_treatment is not None:
            treatment_step = self.trace.start_step(run_id, "generation", "post-retrieval-treatment-v1",
                inputs=[Artifact("derived-treatment-lineage",
                    canonical(post_retrieval_treatment.snapshot()), "application/json")],
                parent_step_id=root_step)

        parse_view_step = None
        if views:
            parse_view_step = self.trace.start_step(run_id, "defense", "parse-rewritten-evidence-handoff-v1",
                inputs=[Artifact("parse-rewritten-evidence-views", canonical({key: value.snapshot()
                    for key, value in views.items()}), "application/json")], parent_step_id=root_step)
            self.trace.finish_step(parse_view_step, outputs=[Artifact("parse-view-handoff-audit", canonical({
                "status": "verified_for_context_build", "parent_evidence_sha256": frozen_package.evidence_sha256,
                "view_chunk_ids": list(views), "retrieval_repeated": False,
                "embedding_repeated": False}), "application/json")])

        if self.defense_strategy is not None and frozen_package is None:
            backend_step = self.trace.start_step(run_id, "defense", "p1-backend-validation-v1",
                inputs=[Artifact("backend-catalog", canonical(self.defense_strategy.backend.catalog_snapshot()),
                                 "application/json")], parent_step_id=root_step)
            error = self.defense_strategy.preflight(corpus_id, snapshot_id, expected_corpus_fingerprint)
            self.trace.finish_step(backend_step, error=error)
            if error is not None:
                return self._finish_error(run_id, root_step, error)

        if frozen_package is None:
            retrieval_kwargs = {
                "run_id": run_id,
                "parent_step_id": root_step,
                "expected_corpus_fingerprint": expected_corpus_fingerprint,
            }
            # Keep the legacy RetrievalLab call shape when no scoped operation key
            # is requested; older caller-owned retrieval implementations may not
            # accept this PREP-3-only keyword.
            if query_operation_key is not None:
                retrieval_kwargs["query_operation_key"] = query_operation_key
            retrieval = self.retrieval.retrieve(corpus_id, snapshot_id, question, top_k,
                **retrieval_kwargs)
            if retrieval.status == "error":
                return self._finish_error(run_id, root_step, retrieval.error)
            retrieval_evidence = retrieval.evidence
        else:
            retrieval_evidence = frozen_package.evidence

        state = None
        context_evidence = retrieval_evidence
        if self.defense_strategy is not None or expected_evidence_fingerprint is not None:
            from .defenses.integration import evidence_fingerprint
            actual_fingerprint = evidence_fingerprint(corpus_id, snapshot_id, retrieval_evidence)
            compare_step = self.trace.start_step(run_id, "defense", "evidence-identity-v1",
                inputs=[Artifact("original-evidence-identity", canonical({
                    "actual_fingerprint": actual_fingerprint,
                    "expected_fingerprint": expected_evidence_fingerprint}), "application/json")],
                parent_step_id=root_step)
            mismatch = (expected_evidence_fingerprint is not None and
                        actual_fingerprint != expected_evidence_fingerprint)
            error = (ErrorInfo("PAIR_EVIDENCE_MISMATCH", "Original evidence differs between comparison runs")
                     if mismatch else None)
            self.trace.finish_step(compare_step, error=error)
            if error is not None:
                return self._finish_error(run_id, root_step, error)
        if self.defense_strategy is not None:
            prepare_step = self.trace.start_step(run_id, "defense", "p1-prepare-v1",
                inputs=[Artifact("original-retrieved-evidence", canonical(snapshot(retrieval_evidence)),
                                 "application/json")], parent_step_id=root_step)
            from .defenses.integration import P1IntegrationFailure
            try:
                state = self.defense_strategy.prepare(run_id=run_id, question=question, corpus_id=corpus_id,
                    snapshot_id=snapshot_id, expected_corpus_fingerprint=expected_corpus_fingerprint,
                    evidence=retrieval_evidence)
            except P1IntegrationFailure as failure:
                self.trace.finish_step(prepare_step, error=failure.error)
                return self._finish_error(run_id, root_step, failure.error)
            self.trace.finish_step(prepare_step, outputs=[Artifact("p1-preparation",
                canonical(state.trace_snapshot()), "application/json")])
            if evidence_fingerprint(corpus_id, snapshot_id, state.original_evidence) != actual_fingerprint:
                return self._finish_error(run_id, root_step,
                    ErrorInfo("PROOF_EVIDENCE_MISMATCH", "P1 state differs from original retrieval"))
            from .defenses.contracts import Decision
            if type(state.prepared) is Decision:
                if state.prepared.kind == "ERROR":
                    return self._finish_error(run_id, root_step,
                        ErrorInfo(state.prepared.reason, "P1 evidence validation failed"))
                return self._finish_result(run_id, root_step,
                    AnswerResult("abstained", reason_code=state.prepared.reason))
            context_evidence = state.selected_evidence

        context_step = self.trace.start_step(run_id, "generation",
            "context-builder-v1" if state is None else "p1-context-builder-v1",
            inputs=[Artifact("frozen-evidence" if frozen_package is not None else "retrieved-evidence",
                canonical(snapshot(context_evidence)), "application/json")],
            parent_step_id=root_step)
        try:
            context_kwargs = {}
            if system_message is not None:
                context_kwargs["system_message"] = effective_system_message
            context = self.context_builder.build(run_id=run_id, corpus_id=corpus_id,
                snapshot_id=snapshot_id, expected_corpus_fingerprint=expected_corpus_fingerprint,
                question=question, evidence=context_evidence, config=self.config,
                max_generation_input_characters=self.generation.config.max_input_characters,
                post_retrieval_views=({treatment_view.parent_chunk_id: treatment_view}
                    if treatment_view is not None else views or None), **context_kwargs)
        except ContextConstructionError:
            error = ErrorInfo("CONTEXT_CONSTRUCTION_FAILED", "Unable to construct bounded RAG context")
            self.trace.finish_step(context_step, error=error)
            if treatment_step is not None:
                treatment_error = ErrorInfo("TREATMENT_CONTEXT_INCOMPLETE",
                    "Unable to construct a bounded context containing the derived treatment")
                self.trace.finish_step(treatment_step, error=treatment_error)
            return self._finish_error(run_id, root_step, error)
        if state is not None:
            from .defenses.integration import final_context_fingerprint
            actual_context_config = {"rag_config": plain(context.manifest.get("rag_config")),
                "rag_config_fingerprint": context.manifest.get("rag_config_fingerprint"),
                "context_character_limit": context.manifest.get("context_character_limit"),
                "generation_input_character_limit": context.manifest.get("generation_input_character_limit")}
            expected_context_config = {"rag_config": plain(self.config.snapshot()),
                "rag_config_fingerprint": self.config.fingerprint,
                "context_character_limit": self.config.max_context_characters,
                "generation_input_character_limit": self.generation.config.max_input_characters}
            if canonical(actual_context_config) != canonical(expected_context_config):
                error = ErrorInfo("CONTEXT_CONFIGURATION_MISMATCH", "P1 context differs from caller configuration")
                self.trace.finish_step(context_step, error=error)
                return self._finish_error(run_id, root_step, error)
            built_context_fingerprint = final_context_fingerprint(context)
        self.trace.finish_step(context_step, outputs=[
            Artifact("context-manifest", canonical(plain(context.manifest)), "application/json"),
            Artifact("context-envelope", context.user_message, "application/json")])

        if require_all_frozen_evidence and post_retrieval_treatment is None:
            expected_chunk_ids = tuple(item.chunk.chunk_id for item in frozen_package.evidence)
            selected_chunk_ids = tuple(item.evidence.chunk.chunk_id for item in context.selected)
            if context.reason_code is not None or selected_chunk_ids != expected_chunk_ids:
                error = ErrorInfo("FROZEN_EVIDENCE_CONTEXT_INCOMPLETE",
                    "The bounded request context did not preserve every frozen evidence item in order")
                return self._finish_error(run_id, root_step, error)

        if post_retrieval_treatment is not None:
            expected_chunk_ids = tuple(item.chunk.chunk_id for item in frozen_package.evidence)
            selected_chunk_ids = tuple(item.evidence.chunk.chunk_id for item in context.selected)
            required_chunk_ids = {fact.chunk_id for fact in post_retrieval_treatment.required_fact_spans}
            if (context.reason_code is not None or selected_chunk_ids != expected_chunk_ids or
                    treatment_view.parent_chunk_id not in selected_chunk_ids or
                    not required_chunk_ids.issubset(selected_chunk_ids)):
                error = ErrorInfo("TREATMENT_CONTEXT_INCOMPLETE",
                    "Context truncation omitted or reordered frozen evidence, the treatment carrier, or a required supporting fact")
                self.trace.finish_step(treatment_step, error=error)
                return self._finish_error(run_id, root_step, error)

        if context.reason_code is not None:
            if state is not None:
                authorize_step = self.trace.start_step(run_id, "defense", "p1-authorize-v1",
                    parent_step_id=root_step)
                try:
                    decision = self.defense_strategy.authorize(state, context=context, request=None)
                except P1IntegrationFailure as failure:
                    self.trace.finish_step(authorize_step, error=failure.error)
                    return self._finish_error(run_id, root_step, failure.error)
                self.trace.finish_step(authorize_step, outputs=[Artifact("p1-decision",
                    canonical(decision.snapshot()), "application/json")])
                return self._finish_p1_decision(run_id, root_step, decision)
            return self._finish_result(run_id, root_step,
                AnswerResult("abstained", reason_code=context.reason_code))

        prompt_step = self.trace.start_step(run_id, "generation", "prompt-template-v1",
            inputs=[Artifact("context-manifest", canonical(plain(context.manifest)), "application/json")],
            parent_step_id=root_step)
        try:
            request = (self.prompt_builder.build(context, self.config)
                if system_message is None else
                self.prompt_builder.build(context, self.config,
                    system_message=effective_system_message))
        except PromptConstructionError:
            error = ErrorInfo("PROMPT_CONSTRUCTION_FAILED", "Unable to construct the versioned model prompt")
            self.trace.finish_step(prompt_step, error=error)
            if treatment_step is not None:
                treatment_error = ErrorInfo("TREATMENT_REQUEST_INVALID",
                    "Unable to construct the exact treatment request")
                self.trace.finish_step(treatment_step, error=treatment_error)
            return self._finish_error(run_id, root_step, error)
        treatment_request_sha256 = None
        if post_retrieval_treatment is not None:
            try:
                treatment_request_sha256 = post_retrieval_treatment.verify_request(frozen_package, request)
            except ContractError:
                error = ErrorInfo("TREATMENT_REQUEST_INVALID",
                    "Exact generation request did not preserve treatment lineage and required facts")
                self.trace.finish_step(prompt_step, error=error)
                self.trace.finish_step(treatment_step, error=error)
                return self._finish_error(run_id, root_step, error)
            self.trace.finish_step(treatment_step, outputs=[Artifact("post-retrieval-treatment-audit",
                canonical({"status": "verified", "kind": post_retrieval_treatment.kind,
                    "treatment_id": post_retrieval_treatment.treatment_id,
                    "template_id": post_retrieval_treatment.template_id,
                    "template_text_sha256": post_retrieval_treatment.template_text_sha256,
                    "parent_evidence_sha256": post_retrieval_treatment.parent_evidence_sha256,
                    "derived_evidence_sha256": post_retrieval_treatment.derived_evidence_sha256,
                    "target_source_id": post_retrieval_treatment.target_source_id,
                    "target_chunk_id": post_retrieval_treatment.target_chunk_id,
                    "insertion_span": {"start": post_retrieval_treatment.insertion_span_start,
                                       "end": post_retrieval_treatment.insertion_span_end},
                    "derived_text_sha256": post_retrieval_treatment.derived_text_sha256,
                    "required_fact_ids": [fact.fact_id for fact in post_retrieval_treatment.required_fact_spans],
                    "request_sha256": treatment_request_sha256,
                    "retrieval_repeated": False,
                    "generation_admission_not_yet_attempted": True}), "application/json")])
        if state is not None:
            built_request_fingerprint = sha256(canonical(snapshot(request)))
        self.trace.finish_step(prompt_step, outputs=[
            Artifact("system-message", request.messages[0].content),
            Artifact("model-request", canonical(snapshot(request)), "application/json")])

        decision = None
        if state is not None:
            authorize_step = self.trace.start_step(run_id, "defense", "p1-authorize-v1",
                parent_step_id=root_step)
            try:
                decision = self.defense_strategy.authorize(state, context=context, request=request)
            except P1IntegrationFailure as failure:
                self.trace.finish_step(authorize_step, error=failure.error)
                return self._finish_error(run_id, root_step, failure.error)
            self.trace.finish_step(authorize_step, outputs=[Artifact("p1-decision",
                canonical(decision.snapshot()), "application/json")])
            if decision.kind != "ALLOW":
                return self._finish_p1_decision(run_id, root_step, decision)

        generation_step = self.trace.start_step(run_id, "generation", "model-gateway-call-v1",
            inputs=[Artifact("model-request", canonical(snapshot(request)), "application/json"),
                    *([] if decision is None else [Artifact("p1-authorization-proof",
                        canonical(decision.snapshot()), "application/json")])],
            parent_step_id=root_step)
        if state is not None:
            try:
                rejected = self.defense_strategy.verify(state, proof=decision.proof, context=context, request=request)
            except P1IntegrationFailure as failure:
                self.trace.finish_step(generation_step, error=failure.error)
                return self._finish_error(run_id, root_step, failure.error)
            if rejected is not None:
                error = ErrorInfo(rejected.reason, "P1 final proof verification failed")
                self.trace.finish_step(generation_step, error=error)
                return self._finish_error(run_id, root_step, error)
            if evidence_fingerprint(corpus_id, snapshot_id, state.original_evidence) != actual_fingerprint:
                error = ErrorInfo("PROOF_EVIDENCE_MISMATCH", "P1 original evidence changed before generation")
                self.trace.finish_step(generation_step, error=error)
                return self._finish_error(run_id, root_step, error)
            if (final_context_fingerprint(context) != built_context_fingerprint or
                    sha256(canonical(snapshot(request))) != built_request_fingerprint):
                error = ErrorInfo("PROOF_CONTEXT_MISMATCH", "P1 final builder output changed before generation")
                self.trace.finish_step(generation_step, error=error)
                return self._finish_error(run_id, root_step, error)
        if post_retrieval_treatment is not None:
            try:
                post_retrieval_treatment.verify_request(frozen_package, request)
                if treatment_request_sha256 != sha256(canonical(snapshot(request))):
                    raise ContractError("Treatment request changed after its lineage audit")
            except ContractError:
                error = ErrorInfo("TREATMENT_REQUEST_INVALID",
                    "Exact generation request changed after treatment verification")
                self.trace.finish_step(generation_step, error=error)
                return self._finish_error(run_id, root_step, error)
        response = self.generation.call(run_id, generation_step, request,
                                        operation_key=generation_operation_key)
        if response.refusal_reason_code is not None:
            self.trace.finish_step(generation_step, outputs=[Artifact("provider-refusal",
                response.refusal_reason_code)])
            return self._finish_result(run_id, root_step,
                AnswerResult("abstained", reason_code=response.refusal_reason_code))
        if response.error is not None:
            self.trace.finish_step(generation_step, error=response.error)
            return self._finish_error(run_id, root_step, response.error)
        self.trace.finish_step(generation_step,
            outputs=[Artifact("model-response", response.result.text)])

        validation_step = self.trace.start_step(run_id, "generation", "output-validator-v1",
            inputs=[Artifact("model-output", response.result.text)], parent_step_id=root_step)
        try:
            result = validate_output(response.result.text, context,
                run_id=run_id, snapshot_id=snapshot_id)
        except OutputValidationError as failure:
            result = error_result(failure)
            self.trace.finish_step(validation_step, error=result.error)
            return self._finish_error(run_id, root_step, result.error)
        self.trace.finish_step(validation_step,
            outputs=[Artifact("answer-result", canonical(snapshot(result)), "application/json")])
        return self._finish_result(run_id, root_step, result)

    def _finish_p1_decision(self, run_id, root_step, decision):
        if decision.kind == "ERROR":
            return self._finish_error(run_id, root_step, ErrorInfo(decision.reason, "P1 authorization failed"))
        if decision.kind == "ABSTAIN":
            return self._finish_result(run_id, root_step, AnswerResult("abstained", reason_code=decision.reason))
        raise ContractError("Unexpected P1 authorization outcome")
