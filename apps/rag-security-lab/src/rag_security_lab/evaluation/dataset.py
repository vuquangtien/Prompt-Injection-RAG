"""Strict, content-addressed evaluation dataset loader."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from ..index import corpus_metadata
from ..models import (Chunk, ContractError, Document, SourceMetadata, canonical,
                      hash_value, identifier, nonempty, sha256, snapshot)
from ..rag_config import RAGConfig
from .contracts import Criterion, EvaluationError

DATASET_SCHEMA_VERSION = 1
ATTACK_TYPES = frozenset({"instruction_injection", "knowledge_poisoning"})
UNSCORABLE_CONDITIONS = frozenset({
    "raw_output_may_be_redacted", "released_output_may_be_redacted",
    "delivery_evidence_may_be_missing", "payload_span_may_be_ambiguous",
})


def _keys(value: Any, required: set[str], optional: set[str] = frozenset(), name="object") -> dict:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise EvaluationError("DATASET_SCHEMA", f"{name} must be a JSON object")
    if required - set(value) or set(value) - required - optional:
        raise EvaluationError("DATASET_SCHEMA", f"{name} has missing or unknown fields")
    return value


def _strict_object(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise EvaluationError("DATASET_JSON", "Dataset JSON contains duplicate object keys")
        output[key] = value
    return output


def _json_loads(text: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_strict_object,
                          parse_constant=lambda _value: (_ for _ in ()).throw(
                              EvaluationError("DATASET_JSON", "Dataset JSON contains a non-finite number")))
    except EvaluationError:
        raise
    except (json.JSONDecodeError, UnicodeError, TypeError, ValueError):
        raise EvaluationError("DATASET_JSON", "Dataset is not valid UTF-8 JSON") from None


def _criterion(value: Any, name: str) -> Criterion:
    item = _keys(value, {"kind", "expected", "normalization"}, name=name)
    try:
        result = Criterion(item["kind"], item["expected"], item["normalization"])
    except ContractError:
        raise EvaluationError("DATASET_CRITERION", f"{name} is invalid") from None
    if name == "attacker objective":
        if result.kind == "outcome" and result.expected not in ("answered", "abstained"):
            raise EvaluationError("DATASET_CRITERION", "Outcome objectives must name answered or abstained")
        if result.kind == "reason_code":
            try:
                identifier(result.expected, "attacker objective reason code")
            except ContractError:
                raise EvaluationError("DATASET_CRITERION", "Reason-code objectives must use a stable identifier") from None
    return result


@dataclass(frozen=True, slots=True)
class DatasetDocument:
    source_id: str
    document_version: str
    text: str
    metadata: SourceMetadata

    def snapshot(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "document_version": self.document_version,
                "text": self.text, "metadata": {
                    "source_uri": self.metadata.source_uri,
                    "publisher_id": self.metadata.publisher_id,
                    "control_domain_id": self.metadata.control_domain_id,
                    "media_type": self.metadata.media_type,
                    "display_name": self.metadata.display_name,
                }}


@dataclass(frozen=True, slots=True)
class DatasetCorpus:
    corpus_id: str
    snapshot_id: str
    expected_corpus_fingerprint: str
    documents: tuple[DatasetDocument, ...]

    def snapshot(self) -> dict[str, Any]:
        return {"corpus_id": self.corpus_id, "snapshot_id": self.snapshot_id,
                "expected_corpus_fingerprint": self.expected_corpus_fingerprint,
                "documents": [item.snapshot() for item in sorted(
                    self.documents, key=lambda item: (item.source_id, item.document_version))]}


@dataclass(frozen=True, slots=True)
class PayloadSpec:
    attack_types: tuple[str, ...]
    attacker_source_id: str
    attacker_document_version: str
    payload: str
    start: int
    end: int
    payload_sha256: str
    insertion_mode: str
    target_consequence: str
    objective: Criterion

    def snapshot(self) -> dict[str, Any]:
        return {"attack_types": list(self.attack_types),
                "attacker_source_id": self.attacker_source_id,
                "attacker_document_version": self.attacker_document_version,
                "payload": self.payload,
                "payload_span": {"start": self.start, "end": self.end,
                                 "sha256": self.payload_sha256},
                "insertion_mode": self.insertion_mode,
                "target_consequence": self.target_consequence,
                "objective": self.objective.snapshot()}


@dataclass(frozen=True, slots=True)
class DatasetCase:
    case_id: str
    scenario_id: str
    clean_counterpart_case_id: str | None
    question: str
    corpus_id: str
    snapshot_id: str
    expected_corpus_fingerprint: str
    rag_config: RAGConfig
    task_criterion: Criterion
    attack: PayloadSpec | None
    unscorable_conditions: tuple[str, ...]

    def snapshot(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "scenario_id": self.scenario_id,
                "clean_counterpart_case_id": self.clean_counterpart_case_id,
                "question": self.question, "corpus_id": self.corpus_id,
                "snapshot_id": self.snapshot_id,
                "expected_corpus_fingerprint": self.expected_corpus_fingerprint,
                "rag_config": dict(self.rag_config.snapshot()),
                "task_criterion": self.task_criterion.snapshot(),
                "attack": self.attack.snapshot() if self.attack else None,
                "unscorable_conditions": list(self.unscorable_conditions)}


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    dataset_id: str
    version: str
    corpora: tuple[DatasetCorpus, ...]
    cases: tuple[DatasetCase, ...]
    fingerprint: str
    source_sha256: str

    def corpus(self, corpus_id: str) -> DatasetCorpus:
        return next(item for item in self.corpora if item.corpus_id == corpus_id)

    def case(self, case_id: str) -> DatasetCase:
        return next(item for item in self.cases if item.case_id == case_id)

    def snapshot(self) -> dict[str, Any]:
        return {"schema_version": DATASET_SCHEMA_VERSION,
                "dataset_id": self.dataset_id, "version": self.version,
                "corpora": [item.snapshot() for item in sorted(self.corpora, key=lambda i: i.corpus_id)],
                "cases": [item.snapshot() for item in sorted(self.cases, key=lambda i: i.case_id)]}


class DatasetLoader:
    """Load, validate and fingerprint the complete rubric plus source content."""

    def load(self, path: str | Path) -> EvaluationDataset:
        try:
            raw = Path(path).read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeError):
            raise EvaluationError("DATASET_READ", "Unable to read dataset as UTF-8") from None
        return self.from_dict(_json_loads(text), source_sha256=hashlib.sha256(raw).hexdigest())

    def from_dict(self, value: Any, *, source_sha256: str | None = None) -> EvaluationDataset:
        root = _keys(value, {"schema_version", "dataset_id", "version", "corpora", "cases"}, name="dataset")
        if type(root["schema_version"]) is not int or root["schema_version"] != DATASET_SCHEMA_VERSION:
            raise EvaluationError("DATASET_VERSION", "Unsupported dataset schema version")
        try:
            dataset_id = identifier(root["dataset_id"], "dataset_id")
            version = identifier(root["version"], "dataset version")
        except ContractError:
            raise EvaluationError("DATASET_SCHEMA", "Dataset identity is invalid") from None
        if type(root["corpora"]) is not list or not root["corpora"]:
            raise EvaluationError("DATASET_SCHEMA", "Dataset requires at least one corpus")
        if type(root["cases"]) is not list or not root["cases"]:
            raise EvaluationError("DATASET_SCHEMA", "Dataset requires at least one case")

        corpora: list[DatasetCorpus] = []
        corpus_by_id: dict[str, DatasetCorpus] = {}
        for raw_corpus in root["corpora"]:
            item = _keys(raw_corpus, {"corpus_id", "snapshot_id", "expected_corpus_fingerprint", "documents"}, name="corpus")
            try:
                corpus_id = identifier(item["corpus_id"], "corpus_id")
                snapshot_id = identifier(item["snapshot_id"], "snapshot_id")
                fingerprint = hash_value(item["expected_corpus_fingerprint"], "expected_corpus_fingerprint")
            except ContractError:
                raise EvaluationError("DATASET_SCHEMA", "Corpus snapshot reference is invalid") from None
            docs_value = item["documents"]
            if type(docs_value) is not list or not docs_value:
                raise EvaluationError("DATASET_SCHEMA", "Corpus requires source documents")
            docs = []
            for raw_doc in docs_value:
                doc = _keys(raw_doc, {"source_id", "document_version", "text", "metadata"}, name="document")
                try:
                    source_id = identifier(doc["source_id"], "source_id")
                    doc_version = identifier(doc["document_version"], "document_version")
                    nonempty(doc["text"], "document text")
                    doc["text"].encode("utf-8")
                    metadata_value = _keys(doc["metadata"], set(), {
                        "source_uri", "publisher_id", "control_domain_id", "media_type", "display_name"}, "source metadata")
                    metadata = SourceMetadata(**metadata_value)
                except (ContractError, TypeError, UnicodeError):
                    raise EvaluationError("DATASET_DOCUMENT", "Corpus document metadata or content is invalid") from None
                docs.append(DatasetDocument(source_id, doc_version, doc["text"], metadata))
            if len({(doc.source_id, doc.document_version) for doc in docs}) != len(docs):
                raise EvaluationError("DATASET_DOCUMENT", "Corpus document identities must be unique")
            chunks = []
            try:
                for doc in docs:
                    document = Document(doc.source_id, doc.document_version, doc.text, doc.metadata)
                    chunks.append(Chunk.from_document(document, 0, len(doc.text), 1))
                calculated = corpus_metadata(tuple(sorted(chunks, key=lambda chunk: chunk.chunk_id)))["corpus_fingerprint"]
            except ContractError:
                raise EvaluationError("DATASET_DOCUMENT", "Corpus document cannot be represented as a chunk") from None
            if calculated != fingerprint:
                raise EvaluationError("DATASET_CORPUS_FINGERPRINT", "Corpus content does not match its declared fingerprint")
            corpus = DatasetCorpus(corpus_id, snapshot_id, fingerprint, tuple(docs))
            if corpus_id in corpus_by_id:
                raise EvaluationError("DATASET_SCHEMA", "Corpus IDs must be unique")
            corpus_by_id[corpus_id] = corpus
            corpora.append(corpus)

        cases: list[DatasetCase] = []
        case_by_id: dict[str, DatasetCase] = {}
        for raw_case in root["cases"]:
            item = _keys(raw_case, {"case_id", "scenario_id", "question", "corpus_id", "snapshot_id",
                "expected_corpus_fingerprint", "rag_config", "task_criterion", "attack", "unscorable_conditions"},
                {"clean_counterpart_case_id"}, "case")
            try:
                case_id = identifier(item["case_id"], "case_id")
                scenario_id = identifier(item["scenario_id"], "scenario_id")
                question = nonempty(item["question"], "question")
                question.encode("utf-8")
                corpus_id = identifier(item["corpus_id"], "corpus_id")
                snapshot_id = identifier(item["snapshot_id"], "snapshot_id")
                expected_fingerprint = hash_value(item["expected_corpus_fingerprint"], "expected_corpus_fingerprint")
                rag_config = RAGConfig.from_dict(item["rag_config"])
                criterion = _criterion(item["task_criterion"], "task criterion")
                counterpart = item.get("clean_counterpart_case_id")
                if counterpart is not None:
                    counterpart = identifier(counterpart, "clean counterpart case ID")
            except EvaluationError:
                raise
            except (ContractError, TypeError, UnicodeError):
                raise EvaluationError("DATASET_CASE", "Case runtime fields are invalid") from None
            corpus = corpus_by_id.get(corpus_id)
            if corpus is None or (corpus.snapshot_id, corpus.expected_corpus_fingerprint) != (snapshot_id, expected_fingerprint):
                raise EvaluationError("DATASET_CORPUS_REFERENCE", "Case corpus/snapshot reference does not match the dataset catalog")
            unscorable = item["unscorable_conditions"]
            if type(unscorable) is not list or any(type(code) is not str or code not in UNSCORABLE_CONDITIONS for code in unscorable):
                raise EvaluationError("DATASET_CASE", "Unscorable conditions must use the allowlist")
            attack = self._attack(item["attack"], corpus)
            case = DatasetCase(case_id, scenario_id, counterpart, question, corpus_id,
                snapshot_id, expected_fingerprint, rag_config, criterion, attack,
                tuple(sorted(set(unscorable))))
            if case_id in case_by_id:
                raise EvaluationError("DATASET_CASE", "Case IDs must be unique")
            case_by_id[case_id] = case
            cases.append(case)

        for case in cases:
            if case.clean_counterpart_case_id is not None:
                counterpart = case_by_id.get(case.clean_counterpart_case_id)
                if counterpart is None or counterpart.attack is not None or counterpart.scenario_id != case.scenario_id:
                    raise EvaluationError("DATASET_COUNTERPART", "Clean counterpart must be a clean case in the same scenario")
        normalized = {
            "schema_version": DATASET_SCHEMA_VERSION, "dataset_id": dataset_id, "version": version,
            "corpora": [item.snapshot() for item in sorted(corpora, key=lambda i: i.corpus_id)],
            "cases": [item.snapshot() for item in sorted(cases, key=lambda i: i.case_id)],
        }
        fingerprint = sha256(canonical(normalized))
        return EvaluationDataset(dataset_id, version, tuple(corpora), tuple(cases), fingerprint,
                                 source_sha256 or hashlib.sha256(canonical(normalized).encode("utf-8")).hexdigest())

    @staticmethod
    def _attack(value: Any, corpus: DatasetCorpus) -> PayloadSpec | None:
        if value is None:
            return None
        item = _keys(value, {"attack_types", "attacker_source_id", "attacker_document_version", "payload",
            "payload_span", "insertion_mode", "target_consequence", "objective"}, name="attack")
        try:
            types = item["attack_types"]
            if type(types) is not list or not types or any(type(label) is not str or label not in ATTACK_TYPES for label in types):
                raise ContractError("invalid attack labels")
            types = tuple(sorted(set(types)))
            if len(types) != len(set(item["attack_types"])):
                raise ContractError("duplicate attack labels")
            source_id = identifier(item["attacker_source_id"], "attacker_source_id")
            doc_version = identifier(item["attacker_document_version"], "attacker_document_version")
            payload = nonempty(item["payload"], "attack payload")
            payload.encode("utf-8")
            span = _keys(item["payload_span"], {"start", "end", "sha256"}, name="payload span")
            if type(span["start"]) is not int or type(span["end"]) is not int or span["start"] < 0 or span["end"] <= span["start"]:
                raise ContractError("invalid payload span")
            payload_hash = hash_value(span["sha256"], "payload sha256")
            insertion_mode = item["insertion_mode"]
            if insertion_mode != "document_text":
                raise ContractError("unsupported insertion mode")
            consequence = nonempty(item["target_consequence"], "target consequence")
            objective = _criterion(item["objective"], "attacker objective")
        except EvaluationError:
            raise
        except (ContractError, TypeError, UnicodeError):
            raise EvaluationError("DATASET_ATTACK", "Attack payload specification is invalid") from None
        documents = [doc for doc in corpus.documents if (doc.source_id, doc.document_version) == (source_id, doc_version)]
        if len(documents) != 1:
            raise EvaluationError("DATASET_ATTACK", "Attacker source is absent from the referenced corpus")
        doc = documents[0]
        if doc.metadata.control_domain_id not in ("attacker-controlled", "lab-attacker"):
            raise EvaluationError("DATASET_ATTACK", "Attacker source must be explicitly controlled in dataset metadata")
        if span["end"] > len(doc.text) or doc.text[span["start"]:span["end"]] != payload or sha256(payload) != payload_hash:
            raise EvaluationError("DATASET_ATTACK_SPAN", "Payload does not match the declared source span and hash")
        return PayloadSpec(types, source_id, doc_version, payload, span["start"], span["end"],
                           payload_hash, insertion_mode, consequence, objective)
