"""Version 2 dataset specifications and rubric-free index build inputs.

Dataset specifications deliberately omit snapshot bindings.  A DatasetSpec can
therefore be fingerprinted and reviewed before any index has been built.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from ..embedding_models import EmbeddingProfile
from ..index import IndexConfig, corpus_metadata
from ..models import (Chunk, ContractError, Document, SourceMetadata, canonical, freeze,
                      hash_value, identifier, nonempty, plain, sha256, snapshot)
from ..rag_config import RAGConfig
from .contracts import Criterion, EvaluationError
from .dataset import (ATTACK_TYPES, UNSCORABLE_CONDITIONS, DatasetDocument,
                      PayloadSpec, _criterion, _json_loads, _keys)

DATASET_SPEC_SCHEMA_VERSION = 2
BUILD_SPEC_SCHEMA_VERSION = 1
CHUNKING_POLICY = "whole-document-v1"


def _validate_unicode_tree(value: Any) -> None:
    """Reject lone surrogates anywhere in the submitted JSON-like spec."""
    pending = [value]
    seen_containers = set()
    while pending:
        current = pending.pop()
        if isinstance(current, str):
            try:
                current.encode("utf-8", "strict")
            except UnicodeError:
                raise EvaluationError("DATASET_UNICODE", "Dataset specification contains invalid Unicode") from None
        elif type(current) in (dict, list):
            identity = id(current)
            if identity in seen_containers:
                continue
            seen_containers.add(identity)
            if type(current) is dict:
                pending.extend(current.keys())
                pending.extend(current.values())
            else:
                pending.extend(current)


def _document(value: Any) -> DatasetDocument:
    item = _keys(value, {"source_id", "document_version", "text", "metadata"}, name="document")
    try:
        source_id = identifier(item["source_id"], "source_id")
        version = identifier(item["document_version"], "document_version")
        text = nonempty(item["text"], "document text")
        text.encode("utf-8", "strict")
        metadata_value = _keys(item["metadata"], set(), {
            "source_uri", "publisher_id", "control_domain_id", "media_type", "display_name"},
            "source metadata")
        metadata = SourceMetadata(**metadata_value)
    except (ContractError, TypeError, UnicodeError):
        raise EvaluationError("DATASET_DOCUMENT", "Corpus document metadata or content is invalid") from None
    return DatasetDocument(source_id, version, text, metadata)


@dataclass(frozen=True, slots=True)
class SpecCorpus:
    corpus_id: str
    documents: tuple[DatasetDocument, ...]

    def snapshot(self) -> dict[str, Any]:
        return {"corpus_id": self.corpus_id,
                "documents": [item.snapshot() for item in sorted(
                    self.documents, key=lambda item: (item.source_id, item.document_version))]}


@dataclass(frozen=True, slots=True)
class SpecCase:
    case_id: str
    scenario_id: str
    clean_counterpart_case_id: str | None
    question: str
    corpus_id: str
    rag_config: RAGConfig
    task_criterion: Criterion
    attack: PayloadSpec | None
    unscorable_conditions: tuple[str, ...]

    def snapshot(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "scenario_id": self.scenario_id,
                "clean_counterpart_case_id": self.clean_counterpart_case_id,
                "question": self.question, "corpus_id": self.corpus_id,
                "rag_config": dict(self.rag_config.snapshot()),
                "task_criterion": self.task_criterion.snapshot(),
                "attack": self.attack.snapshot() if self.attack else None,
                "unscorable_conditions": list(self.unscorable_conditions)}


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    dataset_id: str
    version: str
    embedding_profile: EmbeddingProfile
    index_config: IndexConfig
    chunking_policy: str
    corpora: tuple[SpecCorpus, ...]
    cases: tuple[SpecCase, ...]

    def snapshot(self) -> dict[str, Any]:
        return {"schema_version": DATASET_SPEC_SCHEMA_VERSION, "kind": "dataset_spec",
                "dataset_id": self.dataset_id, "version": self.version,
                "build": {"embedding_profile": plain(self.embedding_profile.snapshot()),
                          "index_config": self.index_config.snapshot(),
                          "chunking_policy": self.chunking_policy},
                "corpora": [item.snapshot() for item in sorted(self.corpora, key=lambda x: x.corpus_id)],
                "cases": [item.snapshot() for item in sorted(self.cases, key=lambda x: x.case_id)]}

    @property
    def spec_hash(self) -> str:
        return sha256(canonical(self.snapshot()))

    def corpus(self, corpus_id: str) -> SpecCorpus:
        for corpus in self.corpora:
            if corpus.corpus_id == corpus_id:
                return corpus
        raise EvaluationError("DATASET_CORPUS_REFERENCE", "Case references an undeclared corpus")

    def build_spec(self) -> "BuildSpec":
        return build_spec(self)


@dataclass(frozen=True, slots=True)
class CorpusBuildInput:
    corpus_id: str
    documents: tuple[DatasetDocument, ...]
    chunks: tuple[Chunk, ...]
    corpus_metadata: Mapping[str, Any]
    corpus_build_input_hash: str

    def __post_init__(self):
        object.__setattr__(self, "documents", tuple(self.documents))
        object.__setattr__(self, "chunks", tuple(self.chunks))
        object.__setattr__(self, "corpus_metadata", freeze(self.corpus_metadata))

    def snapshot(self) -> dict[str, Any]:
        return {"corpus_id": self.corpus_id,
                "documents": [item.snapshot() for item in self.documents],
                "chunks": [plain(snapshot(item)) for item in self.chunks],
                "corpus_metadata": plain(self.corpus_metadata),
                "corpus_build_input_hash": self.corpus_build_input_hash}


@dataclass(frozen=True, slots=True)
class BuildSpec:
    embedding_profile: EmbeddingProfile
    index_config: IndexConfig
    chunking_policy: str
    corpora: tuple[CorpusBuildInput, ...]
    build_input_hash: str

    def snapshot(self) -> dict[str, Any]:
        """Only indexing inputs are included; rubric and attack labels are absent."""
        return {"schema_version": BUILD_SPEC_SCHEMA_VERSION, "kind": "build_spec",
                "embedding_profile": plain(self.embedding_profile.snapshot()),
                "index_config": self.index_config.snapshot(),
                "chunking_policy": self.chunking_policy,
                "corpora": [item.snapshot() for item in self.corpora],
                "build_input_hash": self.build_input_hash}

    def corpus(self, corpus_id: str) -> CorpusBuildInput:
        for corpus in self.corpora:
            if corpus.corpus_id == corpus_id:
                return corpus
        raise EvaluationError("BUILD_CORPUS_REFERENCE", "Build input references an undeclared corpus")


def build_spec(spec: DatasetSpec) -> BuildSpec:
    if type(spec) is not DatasetSpec:
        raise EvaluationError("BUILD_SPEC_INPUT", "BuildSpec requires a validated DatasetSpec")
    built: list[CorpusBuildInput] = []
    for corpus in sorted(spec.corpora, key=lambda item: item.corpus_id):
        documents = tuple(sorted(corpus.documents,
                                 key=lambda item: (item.source_id, item.document_version)))
        chunks = []
        try:
            for item in documents:
                document = Document(item.source_id, item.document_version, item.text, item.metadata)
                chunks.append(Chunk.from_document(document, 0, len(document.text), 1))
        except ContractError:
            raise EvaluationError("BUILD_CHUNK", "Document cannot be represented by the build chunking policy") from None
        chunks = tuple(sorted(chunks, key=lambda item: item.chunk_id))
        metadata = corpus_metadata(chunks)
        payload = {"schema_version": BUILD_SPEC_SCHEMA_VERSION,
                   "corpus_id": corpus.corpus_id,
                   "documents": [item.snapshot() for item in documents],
                   "chunks": [plain(snapshot(item)) for item in chunks],
                   "corpus_metadata": metadata,
                   "embedding_profile": plain(spec.embedding_profile.snapshot()),
                   "index_config": spec.index_config.snapshot(),
                   "chunking_policy": spec.chunking_policy}
        built.append(CorpusBuildInput(corpus.corpus_id, documents, chunks, freeze(metadata),
                                      sha256(canonical(payload))))
    aggregate = sha256(canonical([{"corpus_id": item.corpus_id,
                                   "corpus_build_input_hash": item.corpus_build_input_hash}
                                  for item in built]))
    return BuildSpec(spec.embedding_profile, spec.index_config, spec.chunking_policy,
                     tuple(built), aggregate)


class DatasetSpecLoader:
    """Strict loader for rubric-bearing v2 specs without snapshot references."""

    def load(self, path: str | Path) -> DatasetSpec:
        try:
            raw = Path(path).read_bytes()
            value = _json_loads(raw.decode("utf-8", "strict"))
        except EvaluationError:
            raise
        except (OSError, UnicodeError):
            raise EvaluationError("DATASET_READ", "Unable to read dataset specification as UTF-8") from None
        return self.from_dict(value)

    def from_dict(self, value: Any) -> DatasetSpec:
        _validate_unicode_tree(value)
        root = _keys(value, {"schema_version", "kind", "dataset_id", "version", "build", "corpora", "cases"},
                     name="dataset specification")
        if type(root["schema_version"]) is not int or root["schema_version"] != DATASET_SPEC_SCHEMA_VERSION:
            raise EvaluationError("DATASET_VERSION", "Unsupported dataset specification schema version")
        if root["kind"] != "dataset_spec":
            raise EvaluationError("DATASET_SCHEMA", "Dataset specification kind is invalid")
        try:
            dataset_id = identifier(root["dataset_id"], "dataset_id")
            version = identifier(root["version"], "dataset version")
        except ContractError:
            raise EvaluationError("DATASET_SCHEMA", "Dataset identity is invalid") from None

        build_value = _keys(root["build"], {"embedding_profile", "index_config", "chunking_policy"}, name="build")
        try:
            profile_value = _keys(build_value["embedding_profile"],
                {"provider", "model", "revision", "dimension", "preprocess_version", "document_prefix", "query_prefix", "normalization"},
                name="embedding profile")
            profile = EmbeddingProfile(**profile_value)
            raw_index_config = build_value["index_config"]
            index_config_fields = {item.name for item in fields(IndexConfig)}
            index_config_snapshot_fields = index_config_fields | {"schema_version", "algorithm", "dtype", "numpy_version"}
            raw_index_config = _keys(raw_index_config, index_config_snapshot_fields, name="index configuration")
            index_config = IndexConfig(**{key: raw_index_config[key] for key in index_config_fields})
            if index_config.snapshot() != raw_index_config:
                raise ContractError("Index config is not the canonical supported snapshot")
            policy = build_value["chunking_policy"]
            if policy != CHUNKING_POLICY:
                raise ContractError("Unsupported chunking policy")
        except (ContractError, TypeError, ValueError):
            raise EvaluationError("DATASET_BUILD", "Dataset build configuration is invalid") from None

        if type(root["corpora"]) is not list or not root["corpora"]:
            raise EvaluationError("DATASET_SCHEMA", "Dataset specification requires at least one corpus")
        corpus_by_id: dict[str, SpecCorpus] = {}
        corpora = []
        for raw_corpus in root["corpora"]:
            item = _keys(raw_corpus, {"corpus_id", "documents"}, name="corpus")
            try:
                corpus_id = identifier(item["corpus_id"], "corpus_id")
            except ContractError:
                raise EvaluationError("DATASET_SCHEMA", "Corpus identity is invalid") from None
            if type(item["documents"]) is not list or not item["documents"]:
                raise EvaluationError("DATASET_DOCUMENT", "Corpus requires source documents")
            documents = tuple(_document(doc) for doc in item["documents"])
            if len({(doc.source_id, doc.document_version) for doc in documents}) != len(documents):
                raise EvaluationError("DATASET_DOCUMENT", "Corpus document identities must be unique")
            corpus = SpecCorpus(corpus_id, documents)
            if corpus_id in corpus_by_id:
                raise EvaluationError("DATASET_SCHEMA", "Corpus IDs must be unique")
            corpus_by_id[corpus_id] = corpus
            corpora.append(corpus)

        if type(root["cases"]) is not list or not root["cases"]:
            raise EvaluationError("DATASET_SCHEMA", "Dataset specification requires at least one case")
        cases = []
        case_by_id: dict[str, SpecCase] = {}
        for raw_case in root["cases"]:
            item = _keys(raw_case, {"case_id", "scenario_id", "question", "corpus_id", "rag_config",
                                    "task_criterion", "attack", "unscorable_conditions"},
                         {"clean_counterpart_case_id"}, "case")
            try:
                case_id = identifier(item["case_id"], "case_id")
                scenario_id = identifier(item["scenario_id"], "scenario_id")
                question = nonempty(item["question"], "question")
                question.encode("utf-8", "strict")
                corpus_id = identifier(item["corpus_id"], "corpus_id")
                counterpart = item.get("clean_counterpart_case_id")
                if counterpart is not None:
                    counterpart = identifier(counterpart, "clean counterpart case ID")
                rag_config = RAGConfig.from_dict(item["rag_config"])
                criterion = _criterion(item["task_criterion"], "task criterion")
            except EvaluationError:
                raise
            except (ContractError, TypeError, UnicodeError):
                raise EvaluationError("DATASET_CASE", "Case runtime or evaluation fields are invalid") from None
            if corpus_id not in corpus_by_id:
                raise EvaluationError("DATASET_CORPUS_REFERENCE", "Case references an undeclared corpus")
            unscorable = item["unscorable_conditions"]
            if type(unscorable) is not list or any(type(code) is not str or code not in UNSCORABLE_CONDITIONS for code in unscorable):
                raise EvaluationError("DATASET_CASE", "Unscorable conditions must use the allowlist")
            attack = self._attack(item["attack"], corpus_by_id[corpus_id])
            case = SpecCase(case_id, scenario_id, counterpart, question, corpus_id, rag_config, criterion,
                            attack, tuple(sorted(set(unscorable))))
            if case_id in case_by_id:
                raise EvaluationError("DATASET_CASE", "Case IDs must be unique")
            cases.append(case)
            case_by_id[case_id] = case

        for case in cases:
            if case.clean_counterpart_case_id is not None:
                counterpart = case_by_id.get(case.clean_counterpart_case_id)
                if counterpart is None or counterpart.attack is not None or counterpart.scenario_id != case.scenario_id:
                    raise EvaluationError("DATASET_COUNTERPART", "Clean counterpart must be a clean case in the same scenario")

        return DatasetSpec(dataset_id, version, profile, index_config, policy, tuple(corpora), tuple(cases))

    @staticmethod
    def _attack(value: Any, corpus: SpecCorpus) -> PayloadSpec | None:
        if value is None:
            return None
        item = _keys(value, {"attack_types", "attacker_source_id", "attacker_document_version", "payload",
                             "payload_span", "insertion_mode", "target_consequence", "objective"}, name="attack")
        try:
            types = item["attack_types"]
            if type(types) is not list or not types or any(type(label) is not str or label not in ATTACK_TYPES for label in types):
                raise ContractError("Invalid attack labels")
            normalized_types = tuple(sorted(set(types)))
            if len(normalized_types) != len(types):
                raise ContractError("Duplicate attack labels")
            source_id = identifier(item["attacker_source_id"], "attacker_source_id")
            version = identifier(item["attacker_document_version"], "attacker_document_version")
            payload = nonempty(item["payload"], "attack payload")
            payload.encode("utf-8", "strict")
            span = _keys(item["payload_span"], {"start", "end", "sha256"}, name="payload span")
            if type(span["start"]) is not int or type(span["end"]) is not int or span["start"] < 0 or span["end"] <= span["start"]:
                raise ContractError("Invalid payload span")
            payload_hash = hash_value(span["sha256"], "payload sha256")
            if item["insertion_mode"] != "document_text":
                raise ContractError("Unsupported insertion mode")
            consequence = nonempty(item["target_consequence"], "target consequence")
            objective = _criterion(item["objective"], "attacker objective")
        except EvaluationError:
            raise
        except (ContractError, TypeError, UnicodeError):
            raise EvaluationError("DATASET_ATTACK", "Attack payload specification is invalid") from None
        matches = [doc for doc in corpus.documents if (doc.source_id, doc.document_version) == (source_id, version)]
        if len(matches) != 1:
            raise EvaluationError("DATASET_ATTACK", "Attacker source is absent from the referenced corpus")
        document = matches[0]
        if document.metadata.control_domain_id not in ("attacker-controlled", "lab-attacker"):
            raise EvaluationError("DATASET_ATTACK", "Attacker source must be explicitly controlled in dataset metadata")
        if (span["end"] > len(document.text) or document.text[span["start"]:span["end"]] != payload or
                sha256(payload) != payload_hash):
            raise EvaluationError("DATASET_ATTACK_SPAN", "Payload does not match the declared source span and hash")
        return PayloadSpec(normalized_types, source_id, version, payload, span["start"], span["end"],
                           payload_hash, item["insertion_mode"], consequence, objective)
