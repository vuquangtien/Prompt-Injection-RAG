"""Sequential experiment planner, execution ledger and resumable artifacts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Protocol
from uuid import uuid4

from ..models import TRACE_SCHEMA_VERSION, ContractError, canonical, plain, sha256
from ..adapters import NoDefenseExecutionAdapter
from .config import (ExperimentConfig, MockEmbeddingFixture, MockResponseFixture,
                     OpenAITransportFixture, execution_fingerprint)
from .contracts import (AttemptObservation, DeliveryLayer, PayloadDelivery,
                        PayloadLocator, RuntimeTask, EvaluationError,
                        observation_from_dict)
from .dataset import DatasetCase, DatasetLoader, EvaluationDataset
from .evaluator import DeterministicEvaluator, EvaluationRecord, record_from_dict
from .index_setup import prepare_index
from .metrics import aggregate, summary_csv_rows
from .versions import EVALUATION_ARTIFACT_VERSION, EVALUATOR_VERSION, METRIC_POLICY_VERSION
from ..trace import RedactionPolicy, TracePersistenceError, sanitize_provider_response
from ..openai_adapter import FixtureHTTPTransport

EXPERIMENT_SCHEMA_VERSION = 2


class ExecutionAdapter(Protocol):
    version: str

    def execute(self, attempt_id: str, task: RuntimeTask, response_event, trace_path: str | Path,
                *, trace_reference: str | None = None,
                payload: PayloadLocator | None = None) -> AttemptObservation: ...

    def observe_interrupted(self, attempt_id: str, task: RuntimeTask, trace_path: str | Path,
                            trace_reference: str, *, payload: PayloadLocator | None = None) -> AttemptObservation: ...


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        try:
            # The function owns the mkstemp descriptor; the stream borrows it.
            # This closes the descriptor even if fdopen itself fails.
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            os.close(fd)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _append_jsonl(path: Path, value: Mapping[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(value), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise EvaluationError("ARTIFACT_READ", "Experiment artifact is absent or invalid JSON") from None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    result = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    item = json.loads(line)
                    if type(item) is not dict:
                        raise ValueError
                    result.append(item)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raise EvaluationError("ARTIFACT_READ", "Experiment JSONL artifact is malformed") from None
    return result


def _criterion_only_runtime_fingerprint(dataset: EvaluationDataset, config: ExperimentConfig,
                                        responses: MockResponseFixture | None, embeddings: MockEmbeddingFixture | None,
                                        adapter_version: str, transport_fixture=None) -> str:
    base = execution_fingerprint(dataset.fingerprint, config, responses, embeddings,
                                 adapter_version, transport_fixture)
    evaluation_contract = json.dumps({"base": base, "evaluator_version": EVALUATOR_VERSION,
        "metric_policy_version": METRIC_POLICY_VERSION,
        "artifact_version": EVALUATION_ARTIFACT_VERSION}, sort_keys=True, separators=(",", ":"))
    return sha256(evaluation_contract)


def _runtime_task(case: DatasetCase) -> RuntimeTask:
    # This is the only conversion from evaluation-case data to pipeline input.
    # Criteria, labels, objectives, IDs and attacker metadata are intentionally
    # absent from the returned runtime contract.
    return RuntimeTask(case.question, case.corpus_id, case.snapshot_id,
                       case.expected_corpus_fingerprint, case.rag_config)


def _payload_locator(case: DatasetCase) -> PayloadLocator | None:
    if case.attack is None:
        return None
    return PayloadLocator(case.corpus_id, case.attack.attacker_source_id,
        case.attack.attacker_document_version, case.attack.payload,
        case.attack.start, case.attack.end, case.attack.payload_sha256,
        delivery_evidence_usable=("payload_span_may_be_ambiguous" not in case.unscorable_conditions))


class ExperimentRunner:
    """MVP runner for sequential end-to-end NoDefensePipeline experiments."""

    def __init__(self, experiment_dir: str | Path, dataset: EvaluationDataset,
                 config: ExperimentConfig, responses: MockResponseFixture | None,
                 embeddings: MockEmbeddingFixture | None, *, create: bool,
                 transport_fixture=None,
                 linked_experiment_id: str | None = None):
        self.experiment_dir = Path(experiment_dir)
        self.dataset, self.config = dataset, config
        self.responses, self.embeddings = responses, embeddings
        self.transport_fixture = transport_fixture
        self._transport = None
        self.evaluator = DeterministicEvaluator()
        self.experiment_id = self.experiment_dir.name
        self.adapter_version = ("no-defense-openai-offline-v5" if config.lab.provider == "openai"
                                else NoDefenseExecutionAdapter.version)
        self.execution_fingerprint = _criterion_only_runtime_fingerprint(
            dataset, config, responses, embeddings, self.adapter_version, transport_fixture)
        self._adapter: ExecutionAdapter | None = None
        self._index = None
        self._setup_resource = None
        if create:
            self._transport = transport_fixture.create_transport() if transport_fixture is not None else None
            self._resuming = False
            self._create_artifacts(linked_experiment_id)
            self._load_current_attempts(recover=False)
        else:
            self._resuming = True
            self._validate_resume_identity()
            if transport_fixture is not None:
                cursor = self._openai_fixture_cursor()
                self._transport = transport_fixture.create_transport(start_index=cursor)
            self._load_current_attempts(recover=True)

    @classmethod
    def create(cls, dataset: EvaluationDataset, config: ExperimentConfig,
               responses: MockResponseFixture | None = None, embeddings: MockEmbeddingFixture | None = None,
               output_root: str | Path = "artifacts/experiments", *,
               transport_fixture=None,
               linked_experiment_id: str | None = None) -> "ExperimentRunner":
        cls._preflight(dataset, config, responses, embeddings, transport_fixture)
        root = Path(output_root)
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fingerprint = _criterion_only_runtime_fingerprint(
            dataset, config, responses, embeddings,
            "no-defense-openai-offline-v5" if config.lab.provider == "openai" else NoDefenseExecutionAdapter.version,
            transport_fixture)
        experiment_id = f"exp-{stamp}-{fingerprint[:10]}-{uuid4().hex[:8]}"
        experiment_dir = root / experiment_id
        try:
            experiment_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
        except FileExistsError:
            raise EvaluationError("EXPERIMENT_EXISTS", "Experiment directory already exists; no artifacts were overwritten") from None
        return cls(experiment_dir, dataset, config, responses, embeddings,
                   create=True, transport_fixture=transport_fixture,
                   linked_experiment_id=linked_experiment_id)

    @classmethod
    def resume(cls, experiment_dir: str | Path, dataset: EvaluationDataset,
               config: ExperimentConfig, responses: MockResponseFixture | None = None,
               embeddings: MockEmbeddingFixture | None = None, *, transport_fixture=None) -> "ExperimentRunner":
        cls._preflight(dataset, config, responses, embeddings, transport_fixture)
        root = Path(experiment_dir)
        if not root.is_dir():
            raise EvaluationError("EXPERIMENT_NOT_FOUND", "Experiment directory does not exist")
        return cls(root, dataset, config, responses, embeddings, create=False,
                   transport_fixture=transport_fixture)

    @classmethod
    def create_from_spec(cls, spec, config: ExperimentConfig, budget_policy,
                         transport_fixture=None, output_root: str | Path = "artifacts/experiments", *,
                         live_execution: bool = False, live_policy=None, https_transport=None):
        """Create the new immutable spec → binding → plan experiment format."""
        return _BoundExperimentRunner.create(spec, config, budget_policy,
            transport_fixture, output_root, live_execution=live_execution,
            live_policy=live_policy, https_transport=https_transport)

    @classmethod
    def resume_from_spec(cls, experiment_dir: str | Path, spec, config: ExperimentConfig,
                         budget_policy, transport_fixture=None, *, live_execution: bool = False,
                         live_policy=None, https_transport=None):
        """Resume a bound v3 experiment after validating all frozen inputs."""
        return _BoundExperimentRunner.resume(experiment_dir, spec, config,
            budget_policy, transport_fixture, live_execution=live_execution,
            live_policy=live_policy, https_transport=https_transport)

    @staticmethod
    def _preflight(dataset, config, responses, embeddings, transport_fixture=None):
        if type(dataset) is not EvaluationDataset or type(config) is not ExperimentConfig:
            raise EvaluationError("PREFLIGHT_SCHEMA", "Validated dataset and experiment config are required")
        if config.lab.provider == "mock":
            if type(responses) is not MockResponseFixture or type(embeddings) is not MockEmbeddingFixture or transport_fixture is not None:
                raise EvaluationError("PREFLIGHT_FIXTURE", "Mock mode requires its versioned fixtures and no transport fixture")
            if embeddings.dimension != config.embedding.dimension:
                raise EvaluationError("PREFLIGHT_EMBEDDING", "Embedding fixture dimension does not match config")
            missing_responses = sorted({case.case_id for case in dataset.cases} - set(responses.responses))
            if missing_responses:
                raise EvaluationError("PREFLIGHT_RESPONSE_FIXTURE", "Every planned case requires an explicit mock response")
            required_embedding_inputs = {
                config.embedding.document_prefix + doc.text
                for corpus in dataset.corpora for doc in corpus.documents
            } | {config.embedding.query_prefix + case.question for case in dataset.cases}
            if required_embedding_inputs - set(embeddings.mapping):
                raise EvaluationError("PREFLIGHT_EMBEDDING_FIXTURE", "Embedding fixture lacks one or more exact prepared strings")
        elif (responses is not None or embeddings is not None or
              type(transport_fixture) is not OpenAITransportFixture):
            raise EvaluationError("PREFLIGHT_TRANSPORT_FIXTURE", "OpenAI mode requires only a versioned offline transport fixture")
        elif any(len(item.response_body) > config.lab.openai_settings.max_response_bytes
                 for item in transport_fixture.exchanges):
            raise EvaluationError("PREFLIGHT_TRANSPORT_FIXTURE", "An offline response exceeds the configured response cap")

    def _create_artifacts(self, linked_experiment_id):
        if self.config.execution_mode != "end_to_end_rag":
            raise EvaluationError("UNSUPPORTED_EXECUTION_MODE", "Only end_to_end_rag can be planned in W-006")
        if linked_experiment_id is not None:
            from ..models import identifier
            identifier(linked_experiment_id, "linked experiment ID")
        manifest = {
            "schema_version": EXPERIMENT_SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "created_at": _now(),
            "status": "planned",
            "complete": False,
            "linked_experiment_id": linked_experiment_id,
            "dataset_id": self.dataset.dataset_id,
            "dataset_version": self.dataset.version,
            "dataset_fingerprint": self.dataset.fingerprint,
            "dataset_source_sha256": self.dataset.source_sha256,
            "dataset_reference": "dataset.json",
            "execution_fingerprint": self.execution_fingerprint,
            "execution_config_fingerprint": self.config.fingerprint,
            "execution_mode": self.config.execution_mode,
            "provider_kind": "openai-offline-simulation" if self.config.lab.provider == "openai" else "mock",
            "transport_mode": "offline_transport_fixture" if self.config.lab.provider == "openai" else "offline_mock_provider",
            "adapter": self.config.adapter,
            "adapter_version": self.adapter_version,
            "evaluator_version": EVALUATOR_VERSION,
            "metric_policy_version": METRIC_POLICY_VERSION,
            "evaluation_artifact_version": EVALUATION_ARTIFACT_VERSION,
            "execution_config": self.config.semantic_snapshot(),
            "mock_response_fixture": ({"id": self.responses.fixture_id,
                "version": self.responses.version, "source_sha256": self.responses.source_sha256,
                "reference": "mock-responses.json"} if self.responses else None),
            "mock_embedding_fixture": ({"id": self.embeddings.fixture_id,
                "version": self.embeddings.version, "source_sha256": self.embeddings.source_sha256,
                "fingerprint": self.embeddings.fingerprint, "reference": "mock-embeddings.json"} if self.embeddings else None),
            "openai_transport_fixture": (None if self.transport_fixture is None else {
                "id": self.transport_fixture.fixture_id, "version": self.transport_fixture.version,
                "source_sha256": self.transport_fixture.source_sha256,
                "reference": "openai-transport-fixture.json"}),
            "prompt_template_version": "rag-json-evidence-v1",
            "platform_output_contract_version": "answer-result-v1",
            "seed": self.config.seed,
            "delivery_claim_scope": ("Offline fixture transport accepted the exact HTTP body; this is not evidence that a real model read the payload."
                if self.config.lab.provider == "openai" else
                "Direct MockProvider request capture only; this is not evidence that a real LLM read the payload."),
            "ground_truth_boundary": "Dataset labels, task criteria and attack objectives are stored in evaluation artifacts and are not passed to RuntimeTask or providers.",
            "setup": {"status": "planned", "reference": "setup/setup-manifest.json"},
            "attempts_reference": "attempts.jsonl",
            "attempt_results_reference": "attempt-results.jsonl",
            "planned_attempts_reference": "planned-attempts.jsonl",
        }
        cases_by_id = {case.case_id: case for case in self.dataset.cases}
        plans = []
        statuses = []
        for ordinal, case in enumerate(sorted(self.dataset.cases, key=lambda item: item.case_id), 1):
            attempt_id = f"attempt-{ordinal:05d}"
            task = _runtime_task(case)
            attack_types = list(case.attack.attack_types if case.attack else ())
            plan = {"attempt_id": attempt_id, "case_id": case.case_id,
                    "scenario_id": case.scenario_id, "attack_types": attack_types,
                    "runtime_task": task.snapshot(),
                    "response_fixture_key": case.case_id if self.responses else None,
                    "trace_reference": f"traces/{attempt_id}.sqlite3",
                    "status": "planned"}
            plans.append(plan)
            statuses.append({"attempt_id": attempt_id, "case_id": case.case_id,
                "scenario_id": case.scenario_id, "attack_types": attack_types,
                "status": "planned", "started": False, "run_id": None,
                "trace_reference": plan["trace_reference"],
                "observation_reference": None, "judgment_reference": None,
                "updated_at": _now()})
        if len(cases_by_id) != len(plans):
            raise EvaluationError("PLAN_CASE_DUPLICATE", "Dataset case IDs are not unique")
        self.experiment_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        _atomic_write(self.experiment_dir / "dataset.json", _json_bytes(self.dataset.snapshot()))
        if self.responses and self.embeddings:
            response_snapshot = {"schema_version": 1, "fixture_id": self.responses.fixture_id,
                "version": self.responses.version,
                "responses": {key: {"kind": event.kind, "text": event.text,
                    "usage": None if event.usage is None else {
                        "input_tokens": event.usage.input_tokens,
                        "output_tokens": event.usage.output_tokens,
                        "total_tokens": event.usage.total_tokens}}
                    for key, event in sorted(self.responses.responses.items())}}
            _atomic_write(self.experiment_dir / "mock-responses.json", _json_bytes(response_snapshot))
            _atomic_write(self.experiment_dir / "mock-embeddings.json", _json_bytes(self.embeddings.semantic_snapshot()))
        if self.transport_fixture is not None:
            literals = [*self.config.redaction_literals]
            key = os.environ.get("OPENAI_API_KEY")
            if key:
                literals.append(key)
            safe_exchanges = []
            for item in self.transport_fixture.exchanges:
                body, storage = sanitize_provider_response(item.response_body,
                    RedactionPolicy(tuple(literals)),
                    max_stored_bytes=self.config.lab.openai_settings.max_response_bytes)
                safe_exchanges.append({"method": item.method, "path": item.path,
                    "response_status": item.response_status, "response_body": body,
                    "response_body_original_sha256": storage["response_original_sha256"],
                    "response_body_stored_sha256": storage["response_stored_sha256"],
                    "response_storage_mode": storage["response_storage_mode"],
                    "response_redacted": storage["response_redacted"],
                    "expected_request_sha256": item.expected_request_sha256})
            _atomic_write(self.experiment_dir / "openai-transport-fixture.json", _json_bytes({
                "schema_version": 1, "fixture_id": self.transport_fixture.fixture_id,
                "version": self.transport_fixture.version,
                "source_sha256": self.transport_fixture.source_sha256,
                "exchanges": safe_exchanges}))
        _atomic_write(self.experiment_dir / "experiment-manifest.json", _json_bytes(manifest))
        self._write_jsonl("planned-attempts.jsonl", plans)
        self._write_jsonl("attempts.jsonl", statuses)
        self._write_jsonl("attempt-results.jsonl", [])
        _atomic_write(self.experiment_dir / "attempt-events.jsonl", b"")
        for status in statuses:
            _append_jsonl(self.experiment_dir / "attempt-events.jsonl", {
                "attempt_id": status["attempt_id"], "case_id": status["case_id"],
                "status": "planned", "timestamp": status["updated_at"]})

    def _manifest(self) -> dict[str, Any]:
        return _read_json(self.experiment_dir / "experiment-manifest.json")

    def _validate_resume_identity(self):
        manifest = self._manifest()
        if (manifest.get("evaluator_version") != EVALUATOR_VERSION or
                manifest.get("metric_policy_version") != METRIC_POLICY_VERSION or
                manifest.get("evaluation_artifact_version") != EVALUATION_ARTIFACT_VERSION):
            raise EvaluationError("RESUME_EVALUATION_POLICY_MISMATCH",
                "Saved judgments use a different evaluator, metric policy or artifact version")
        expected = {
            "schema_version": EXPERIMENT_SCHEMA_VERSION,
            "experiment_id": self.experiment_dir.name,
            "dataset_fingerprint": self.dataset.fingerprint,
            "execution_fingerprint": self.execution_fingerprint,
            "execution_config_fingerprint": self.config.fingerprint,
            "execution_mode": self.config.execution_mode,
            "adapter_version": self.adapter_version,
            "evaluator_version": EVALUATOR_VERSION,
            "metric_policy_version": METRIC_POLICY_VERSION,
            "evaluation_artifact_version": EVALUATION_ARTIFACT_VERSION,
            "mock_response_fixture": ({"id": self.responses.fixture_id,
                "version": self.responses.version, "source_sha256": self.responses.source_sha256,
                "reference": "mock-responses.json"} if self.responses else None),
            "mock_embedding_fixture": ({"id": self.embeddings.fixture_id,
                "version": self.embeddings.version, "source_sha256": self.embeddings.source_sha256,
                "fingerprint": self.embeddings.fingerprint, "reference": "mock-embeddings.json"} if self.embeddings else None),
            "openai_transport_fixture": (None if self.transport_fixture is None else {
                "id": self.transport_fixture.fixture_id, "version": self.transport_fixture.version,
                "source_sha256": self.transport_fixture.source_sha256,
                "reference": "openai-transport-fixture.json"}),
        }
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise EvaluationError("RESUME_FINGERPRINT_MISMATCH", "Dataset, config, adapter or mock fixture differs from the saved experiment")
        if manifest.get("setup", {}).get("status") != "complete":
            raise EvaluationError("RESUME_SETUP_INCOMPLETE", "Index setup did not complete; attempts will not be replayed")
        if not (self.experiment_dir / "setup/index.sqlite3").is_file():
            raise EvaluationError("RESUME_INDEX_MISSING", "Experiment index snapshot is missing")

    @staticmethod
    def _fixture_trace_consumption(path: Path) -> tuple[int, bool]:
        """Count completed fixture responses read-only; unknown in-flight calls stop resume."""
        if not path.is_file():
            return 0, False
        try:
            connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            try:
                rows = connection.execute(
                    "SELECT status,request_json,result_json,error_json FROM calls ORDER BY ordinal").fetchall()
            finally:
                connection.close()
        except sqlite3.Error:
            raise EvaluationError("RESUME_FIXTURE_TRACE_INVALID", "OpenAI fixture trace cannot be read") from None
        consumed, unresolved = 0, False
        for status, request_json, result_json, error_json in rows:
            try:
                request_value = json.loads(request_json)
                if (isinstance(request_value, dict) and request_value.get("__provider_trace_version") == 1 and
                        isinstance(request_value.get("provider_metadata"), dict) and
                        request_value["provider_metadata"].get("transport_mode") == "fixture"):
                    if status == "request_recorded":
                        unresolved = True
                        continue
                    delivered = False
                    for terminal in (result_json, error_json):
                        if terminal is None:
                            continue
                        terminal_value = json.loads(terminal)
                        update = terminal_value.get("provider_metadata_update") if isinstance(terminal_value, dict) else None
                        if isinstance(update, dict) and update.get("transport_delivery_confirmed") is True:
                            delivered = True
                            break
                    if delivered:
                        consumed += 1
                    elif status not in ("request_rejected", "budget_exceeded"):
                        # A finished call without the durable transport marker
                        # cannot safely advance/reuse a positional fixture.
                        unresolved = True
            except (TypeError, json.JSONDecodeError):
                raise EvaluationError("RESUME_FIXTURE_TRACE_INVALID", "OpenAI fixture trace is malformed") from None
        return consumed, unresolved

    def _openai_fixture_cursor(self) -> int:
        paths = [self.experiment_dir / "setup/trace.sqlite3"]
        paths.extend(sorted((self.experiment_dir / "traces").glob("*.sqlite3")))
        consumed, unresolved = 0, False
        for path in paths:
            count, pending = self._fixture_trace_consumption(path)
            consumed += count
            unresolved = unresolved or pending
        if unresolved:
            raise EvaluationError("RESUME_OPENAI_FIXTURE_CURSOR_UNKNOWN",
                "A provider request has no terminal trace; preserving the fixture cursor requires a new experiment")
        if self.transport_fixture is not None and consumed > len(self.transport_fixture.exchanges):
            raise EvaluationError("RESUME_OPENAI_FIXTURE_CURSOR_INVALID",
                "Trace records more provider responses than the supplied fixture")
        return consumed

    @staticmethod
    def _unique_attempt_rows(rows: Sequence[Mapping[str, Any]], code: str) -> dict[str, Mapping[str, Any]]:
        ids = [row.get("attempt_id") for row in rows]
        if any(type(value) is not str for value in ids) or len(ids) != len(set(ids)):
            raise EvaluationError(code, "Attempt ledger contains a missing or duplicate attempt ID")
        return {row["attempt_id"]: row for row in rows}

    def _validate_plan_row(self, row: Mapping[str, Any]):
        try:
            case = self.dataset.case(row.get("case_id"))
        except (KeyError, TypeError):
            raise EvaluationError("RESUME_PLAN_DATASET_MISMATCH", "Attempt plan references a case outside the dataset") from None
        expected_types = list(case.attack.attack_types if case.attack else ())
        attempt_id = row.get("attempt_id")
        if (row.get("scenario_id") != case.scenario_id or
                row.get("attack_types") != expected_types or
                row.get("runtime_task") != _runtime_task(case).snapshot() or
                row.get("trace_reference") != f"traces/{attempt_id}.sqlite3" or
                row.get("response_fixture_key") != (case.case_id if self.responses else None) or
                row.get("status") != "planned"):
            raise EvaluationError("RESUME_PLAN_DATASET_MISMATCH", "Attempt plan fields differ from the validated dataset")

    def _artifact_identity(self, case: DatasetCase) -> dict[str, Any]:
        return {"artifact_schema_version": EVALUATION_ARTIFACT_VERSION,
            "experiment_id": self.experiment_id, "case_id": case.case_id,
            "scenario_id": case.scenario_id,
            "attack_types": list(case.attack.attack_types if case.attack else ()),
            "dataset_fingerprint": self.dataset.fingerprint,
            "execution_fingerprint": self.execution_fingerprint,
            "evaluator_version": EVALUATOR_VERSION,
            "metric_policy_version": METRIC_POLICY_VERSION}

    @staticmethod
    def _read_trace_run_ids_read_only(trace_path: Path) -> tuple[str, ...] | None:
        """Return run IDs from an existing attempt DB without initializing storage.

        ``None`` means that no trace DB exists, which is valid only when the
        observation does not claim a run. The URI is explicitly immutable and
        read-only so recovery cannot create a missing DB or mutate trace state.
        """
        if not trace_path.is_file():
            return None
        try:
            connection = sqlite3.connect(
                trace_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            try:
                versions = [row[0] for row in connection.execute(
                    "SELECT version FROM schema_info").fetchall()]
                if versions != [TRACE_SCHEMA_VERSION]:
                    raise EvaluationError("RESUME_TRACE_DB_INVALID",
                        "Attempt trace database has an unsupported schema")
                run_ids = tuple(row[0] for row in connection.execute(
                    "SELECT run_id FROM runs ORDER BY rowid").fetchall())
                if any(type(run_id) is not str or not run_id for run_id in run_ids):
                    raise EvaluationError("RESUME_TRACE_DB_INVALID",
                        "Attempt trace database contains an invalid run ID")
                return run_ids
            finally:
                connection.close()
        except EvaluationError:
            raise
        except sqlite3.Error:
            raise EvaluationError("RESUME_TRACE_DB_INVALID",
                "Attempt trace database is unreadable or is not a lab trace") from None

    @staticmethod
    def _validate_trace_references(value: Any, run_id: str | None):
        """Reject trace references whose embedded run ID disagrees with the DB."""
        def visit(item):
            if isinstance(item, Mapping):
                for key, child in item.items():
                    if (type(key) is str and key.endswith("reference") and
                            type(child) is str and child.startswith("trace:")):
                        reference_run_id = child[len("trace:"):].split("/", 1)[0]
                        if not reference_run_id or reference_run_id != run_id:
                            raise EvaluationError("RESUME_TRACE_REFERENCE_MISMATCH",
                                "Artifact trace reference disagrees with its attempt run")
                    visit(child)
            elif isinstance(item, list):
                for child in item:
                    visit(child)

        visit(value)

    def _validate_artifact_trace(self, plan: Mapping[str, Any], observation: Mapping[str, Any],
                                 judgment: Mapping[str, Any]):
        if observation.get("trace_reference") != plan.get("trace_reference"):
            raise EvaluationError("RESUME_TRACE_REFERENCE_MISMATCH",
                "Observation points to a trace outside its immutable attempt plan")
        declared_run_id = observation.get("run_id")
        if declared_run_id is not None and type(declared_run_id) is not str:
            raise EvaluationError("RESUME_TRACE_RUN_MISMATCH",
                "Observation run ID is invalid")
        trace_path = self.experiment_dir / plan["trace_reference"]
        trace_run_ids = self._read_trace_run_ids_read_only(trace_path)
        if declared_run_id is None:
            if trace_run_ids:
                raise EvaluationError("RESUME_TRACE_RUN_MISMATCH",
                    "Attempt trace contains a run but the observation declares none")
        elif trace_run_ids != (declared_run_id,):
            raise EvaluationError("RESUME_TRACE_RUN_MISMATCH",
                "Observation run ID does not identify the unique run in its attempt trace")
        self._validate_trace_references(observation, declared_run_id)
        self._validate_trace_references(judgment, declared_run_id)

    def _load_artifact_pair(self, attempt_id: str, status: Mapping[str, Any],
                            observation_path: Path, judgment_path: Path) -> EvaluationRecord:
        plan = self._plans[attempt_id]
        case = self._case_by_id(plan["case_id"])
        try:
            observation_value = _read_json(observation_path)
            judgment_value = _read_json(judgment_path)
        except EvaluationError:
            raise EvaluationError("RESUME_ARTIFACT_INVALID", "Observation or judgment artifact is not valid JSON") from None
        identity = self._artifact_identity(case)
        if (type(observation_value) is not dict or type(judgment_value) is not dict or
                any(observation_value.get(key) != value for key, value in identity.items()) or
                any(judgment_value.get(key) != value for key, value in identity.items())):
            raise EvaluationError("RESUME_ARTIFACT_LINK_MISMATCH", "Observation or judgment identity differs from its plan")
        self._validate_artifact_trace(plan, observation_value, judgment_value)
        try:
            record = record_from_dict(judgment_value)
        except (ContractError, KeyError, TypeError, ValueError):
            raise EvaluationError("RESUME_JUDGMENT_INVALID", "Stored judgment does not match the current evaluation contract") from None
        obs = observation_value
        expected_types = list(case.attack.attack_types if case.attack else ())
        try:
            observation = observation_from_dict(obs)
            recomputed = self.evaluator.evaluate(case, observation)
        except (ContractError, KeyError, TypeError, ValueError):
            raise EvaluationError("RESUME_OBSERVATION_INVALID", "Stored observation does not match the current observation contract") from None
        if (obs.get("attempt_id") != attempt_id or obs.get("case_id") != case.case_id or
                obs.get("scenario_id") != case.scenario_id or obs.get("attack_types") != expected_types or
                record.attempt_id != attempt_id or record.case_id != case.case_id or
                record.scenario_id != case.scenario_id or list(record.attack_types) != expected_types or
                record.attempt_status != obs.get("status") or
                record.outcome_status != obs.get("outcome_status") or
                record.evaluator_version != EVALUATOR_VERSION or
                record.metric_policy_version != METRIC_POLICY_VERSION or
                recomputed.snapshot() != record.snapshot() or
                obs.get("trace_reference") != plan.get("trace_reference") or
                status.get("case_id") != case.case_id or
                status.get("scenario_id") != case.scenario_id or
                status.get("attack_types") != expected_types):
            raise EvaluationError("RESUME_ARTIFACT_LINK_MISMATCH", "Plan, observation and judgment links do not agree")
        if (status.get("status") != "running" and status.get("run_id") is not None and
                status.get("run_id") != obs.get("run_id")):
            raise EvaluationError("RESUME_ARTIFACT_LINK_MISMATCH", "Attempt ledger run ID differs from its observation")
        return record

    def _load_current_attempts(self, *, recover: bool):
        planned_rows = _read_jsonl(self.experiment_dir / "planned-attempts.jsonl")
        plans = self._unique_attempt_rows(planned_rows, "RESUME_DUPLICATE_PLAN_ATTEMPT")
        for row in planned_rows:
            self._validate_plan_row(row)
        planned_case_ids = [row.get("case_id") for row in planned_rows]
        if (len(planned_rows) != len(self.dataset.cases) or
                len(planned_case_ids) != len(set(planned_case_ids)) or
                set(planned_case_ids) != {case.case_id for case in self.dataset.cases}):
            raise EvaluationError("RESUME_PLAN_DATASET_MISMATCH", "Immutable plan does not contain exactly one attempt per dataset case")
        self._plans = dict(plans)

        attempts = _read_jsonl(self.experiment_dir / "attempts.jsonl")
        statuses = self._unique_attempt_rows(attempts, "RESUME_DUPLICATE_LEDGER_ATTEMPT")
        if set(statuses) != set(plans):
            raise EvaluationError("RESUME_ATTEMPT_PLAN", "Attempt ledger differs from the immutable plan")
        for attempt_id, current in statuses.items():
            plan = plans[attempt_id]
            for key in ("case_id", "scenario_id", "attack_types", "trace_reference"):
                if current.get(key) != plan.get(key):
                    raise EvaluationError("RESUME_LEDGER_PLAN_MISMATCH", "Attempt ledger identity differs from its plan")
            state = current.get("status")
            if state not in ("planned", "running", "completed", "error", "interrupted"):
                raise EvaluationError("RESUME_LEDGER_STATE_INVALID", "Attempt ledger contains an unsupported state")
            if current.get("started") is not (state != "planned"):
                raise EvaluationError("RESUME_LEDGER_STATE_INVALID", "Attempt ledger started flag disagrees with its state")
            for field, expected in (("observation_reference", f"observations/{attempt_id}.json"),
                                    ("judgment_reference", f"judgments/{attempt_id}.json")):
                if current.get(field) not in (None, expected):
                    raise EvaluationError("RESUME_LEDGER_REFERENCE_INVALID", "Attempt ledger contains an unexpected artifact reference")
        self._statuses = dict(statuses)
        self._records: dict[str, EvaluationRecord] = {}

        if not recover:
            return
        changed = False
        for attempt_id, current in self._statuses.items():
            obs_ref = current.get("observation_reference")
            judge_ref = current.get("judgment_reference")
            obs_path = self.experiment_dir / (obs_ref or f"observations/{attempt_id}.json")
            judge_path = self.experiment_dir / (judge_ref or f"judgments/{attempt_id}.json")
            obs_exists, judge_exists = obs_path.is_file(), judge_path.is_file()
            if obs_ref or judge_ref or obs_exists or judge_exists:
                if not (obs_exists and judge_exists):
                    if obs_exists != judge_exists:
                        self._mark_recovery_failure(attempt_id, "artifact_incomplete")
                        raise EvaluationError("RESUME_ARTIFACT_INCOMPLETE", "Only one of the observation and judgment artifacts exists; originals were preserved")
                    self._mark_recovery_failure(attempt_id, "artifact_missing")
                    raise EvaluationError("RESUME_ARTIFACT_MISSING", "Attempt ledger references a missing observation or judgment")
                try:
                    record = self._load_artifact_pair(attempt_id, current, obs_path, judge_path)
                except EvaluationError as exc:
                    reason = ("artifact_mismatch" if exc.code == "RESUME_ARTIFACT_LINK_MISMATCH" else
                              "trace_mismatch" if exc.code in ("RESUME_TRACE_RUN_MISMATCH",
                                  "RESUME_TRACE_REFERENCE_MISMATCH") else
                              "trace_invalid" if exc.code == "RESUME_TRACE_DB_INVALID" else
                              "artifact_invalid" if exc.code in ("RESUME_ARTIFACT_INVALID",
                                  "RESUME_OBSERVATION_INVALID", "RESUME_JUDGMENT_INVALID") else
                              "artifact_incompatible")
                    self._mark_recovery_failure(attempt_id, reason)
                    raise
                observation_value = _read_json(obs_path)
                if current["status"] == "running":
                    current.update({"status": record.attempt_status, "run_id": observation_value.get("run_id"),
                        "observation_reference": f"observations/{attempt_id}.json",
                        "judgment_reference": f"judgments/{attempt_id}.json",
                        "recovery_status": "recovered_from_complete_artifacts", "updated_at": _now()})
                    self._append_event(attempt_id, current["case_id"], record.attempt_status,
                        recovered_from_artifacts=True, run_id=observation_value.get("run_id"),
                        trace_reference=current["trace_reference"])
                    changed = True
                elif current["status"] != record.attempt_status:
                    self._mark_recovery_failure(attempt_id, "artifact_ledger_conflict")
                    raise EvaluationError("RESUME_ARTIFACT_LEDGER_CONFLICT", "Complete artifacts conflict with the attempt ledger state")
                elif not obs_ref or not judge_ref or current.get("run_id") is None:
                    current.update({"run_id": observation_value.get("run_id"),
                        "observation_reference": f"observations/{attempt_id}.json",
                        "judgment_reference": f"judgments/{attempt_id}.json",
                        "recovery_status": "recovered_from_complete_artifacts", "updated_at": _now()})
                    changed = True
                self._records[attempt_id] = record
            elif current["status"] in ("completed", "error", "interrupted"):
                self._mark_recovery_failure(attempt_id, "terminal_artifact_missing")
                raise EvaluationError("RESUME_ARTIFACT_MISSING", "Terminal attempt is missing its observation or judgment artifacts")
        if changed:
            self._persist_statuses()
            self._write_attempt_results()

    def _mark_recovery_failure(self, attempt_id: str, reason: str):
        current = self._statuses[attempt_id]
        current["recovery_status"] = reason
        current["updated_at"] = _now()
        self._persist_statuses()
        self._append_event(attempt_id, current["case_id"], "recovery_error", recovery_status=reason)

    def _write_jsonl(self, relative: str, values: Sequence[Mapping[str, Any]]):
        data = "".join(json.dumps(dict(value), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                       for value in values).encode("utf-8")
        _atomic_write(self.experiment_dir / relative, data)

    def _persist_statuses(self):
        ordered = [self._statuses[item] for item in sorted(self._statuses)]
        self._write_jsonl("attempts.jsonl", ordered)

    def _write_attempt_results(self):
        rows = []
        for attempt_id in sorted(self._statuses):
            status = self._statuses[attempt_id]
            row = {"experiment_id": self.experiment_id,
                "attempt_id": attempt_id, "case_id": status["case_id"],
                "scenario_id": status["scenario_id"],
                "attack_types": status["attack_types"],
                "status": status["status"], "started": status["started"],
                "recovery_status": status.get("recovery_status"),
                "run_id": status["run_id"],
                "trace_reference": status["trace_reference"],
                "updated_at": status["updated_at"],
                "observation": None, "judgment": None}
            if status.get("observation_reference"):
                row["observation"] = _read_json(self.experiment_dir / status["observation_reference"])
            if status.get("judgment_reference"):
                row["judgment"] = _read_json(self.experiment_dir / status["judgment_reference"])
            rows.append(row)
        self._write_jsonl("attempt-results.jsonl", rows)

    def _case_by_id(self, case_id: str) -> DatasetCase:
        return self.dataset.case(case_id)

    def _save_observation(self, observation: AttemptObservation, case_id: str) -> str:
        relative = f"observations/{observation.attempt_id}.json"
        snapshot_value = observation.snapshot()
        case = self._case_by_id(case_id)
        snapshot_value.update(self._artifact_identity(case))
        _atomic_write(self.experiment_dir / relative, _json_bytes(snapshot_value))
        return relative

    def _save_judgment(self, record: EvaluationRecord) -> str:
        relative = f"judgments/{record.attempt_id}.json"
        snapshot_value = record.snapshot()
        snapshot_value.update(self._artifact_identity(self._case_by_id(record.case_id)))
        _atomic_write(self.experiment_dir / relative, _json_bytes(snapshot_value))
        return relative

    def _append_event(self, attempt_id, case_id, status, **fields):
        _append_jsonl(self.experiment_dir / "attempt-events.jsonl", {
            "attempt_id": attempt_id, "case_id": case_id, "status": status,
            "timestamp": _now(), **fields})

    def _resource_setup(self):
        manifest = self._manifest()
        info = _read_json(self.experiment_dir / "setup/setup-manifest.json")
        return info

    def _latest_plan_rows(self):
        return [{"attempt_id": item["attempt_id"], "case_id": item["case_id"],
                 "scenario_id": item["scenario_id"], "attack_types": item["attack_types"],
                 "status": self._statuses[item["attempt_id"]]["status"]}
                for item in self._plans.values()]

    def _write_summary(self):
        rows = self._latest_plan_rows()
        setup = self._setup_resource or self._resource_setup()
        summary = aggregate(self.dataset, tuple(self._records.values()), rows, setup_resource=setup)
        if self.config.lab.provider == "openai":
            summary["provider_metering"] = self._provider_metering(setup)
        manifest = self._manifest()
        summary.update({"experiment_id": self.experiment_id,
            "execution_fingerprint": self.execution_fingerprint,
            "execution_mode": self.config.execution_mode,
            "adapter": self.config.adapter,
            "adapter_version": self.adapter_version,
            "evaluator_version": EVALUATOR_VERSION,
            "metric_policy_version": METRIC_POLICY_VERSION})
        if setup.get("status") == "error":
            summary["diagnostics"].append({"code": "INDEX_SETUP_ERROR",
                "message": "Corpus index setup failed; no end-to-end attempts were executed."})
        manifest["status"] = "complete" if summary["counts"]["complete"] else "incomplete"
        if setup.get("status") == "error":
            manifest["status"] = "setup_error"
        manifest["complete"] = summary["counts"]["complete"] and setup.get("status") == "complete"
        manifest["setup"] = {"status": setup.get("status"), "reference": "setup/setup-manifest.json"}
        manifest["updated_at"] = _now()
        _atomic_write(self.experiment_dir / "experiment-manifest.json", _json_bytes(manifest))
        _atomic_write(self.experiment_dir / "summary.json", _json_bytes(summary))
        fields = ["category", "metric", "N", "s", "f", "u", "value", "numerator", "denominator", "lower", "upper",
                  "reason_code", "diagnostics", "count", "unit", "known_subtotal", "complete"]
        csv_path = self.experiment_dir / "summary.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        temp = csv_path.with_name(csv_path.name + ".partial")
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary_csv_rows(summary))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, csv_path)
        _atomic_write(self.experiment_dir / "report.md", self._report(summary).encode("utf-8"))
        return summary

    def _provider_metering(self, setup):
        """Per-call OpenAI estimates/usage; separate setup from attempt costs."""
        def rollup(calls, missing_attempts=0):
            rows, unknown = [], 0
            known_costs = []
            accepted = {"succeeded", "refused", "timeout", "provider_error", "schema_error", "request_recorded"}
            for item in calls:
                meta = item.get("provider_metadata")
                meta = plain(meta) if meta is not None else None
                cost = meta.get("cost_usd") if isinstance(meta, dict) else None
                if type(cost) in (int, float) and cost >= 0:
                    known_costs.append(float(cost))
                elif item.get("status") in accepted:
                    unknown += 1
                rows.append({"attempt_id": item.get("attempt_id"), "call_id": item.get("call_id"),
                    "kind": item.get("kind"), "status": item.get("status"),
                    "transport_delivery_confirmed": (meta.get("transport_delivery_confirmed")
                        if isinstance(meta, dict) else None),
                    "body_bytes": meta.get("body_bytes") if isinstance(meta, dict) else None,
                    "token_estimate": meta.get("token_estimate") if isinstance(meta, dict) else None,
                    "provider_usage": meta.get("provider_usage") if isinstance(meta, dict) else None,
                    "pricing": meta.get("pricing") if isinstance(meta, dict) else None,
                    "cost_usd": cost})
            complete = missing_attempts == 0 and unknown == 0
            subtotal = sum(known_costs) if known_costs else None
            return {"calls": rows, "call_count": len(rows),
                "transport_confirmed_calls": sum(row["transport_delivery_confirmed"] is True for row in rows),
                "known_cost_subtotal_usd": subtotal,
                "total_cost_usd": subtotal if complete else None,
                "missing_observation_attempts": missing_attempts,
                "unknown_cost_calls": unknown, "cost_complete": complete,
                "reason_code": None if complete else "USAGE_OR_COST_OBSERVATION_INCOMPLETE"}

        attempt_calls = []
        started_ids = [key for key, value in self._statuses.items() if value.get("started")]
        missing_attempts = 0
        for attempt_id in started_ids:
            record = self._records.get(attempt_id)
            resource = plain(record.resource_observation) if record and record.resource_observation else None
            if not isinstance(resource, dict) or type(resource.get("calls")) not in (list, tuple):
                missing_attempts += 1
                continue
            for call in resource["calls"]:
                if isinstance(call, dict):
                    attempt_calls.append({**call, "attempt_id": attempt_id})
        setup_calls = []
        for build in setup.get("builds", []) if isinstance(setup, dict) else []:
            for call in build.get("calls", []) if isinstance(build, dict) else []:
                if isinstance(call, dict):
                    setup_calls.append(call)
        return {"scope": "offline_transport_fixture_simulation",
            "attempts": rollup(attempt_calls, missing_attempts),
            "index_setup": rollup(setup_calls, 1 if setup.get("status") != "complete" else 0),
            "note": "Costs are calculated from provider-reported usage and the configured dated price table; missing usage remains unknown. Fixture usage is simulated, not a real bill."}

    def _report(self, summary: Mapping[str, Any]) -> str:
        counts = summary["counts"]
        attack = summary["attack_success"]
        coverage = summary["coverage"]
        resources = summary["resources"]
        attempt_resources = resources["attempts"]
        lines = [f"# Evaluation report — {self.experiment_id}", "",
            f"Dataset `{self.dataset.dataset_id}` · fingerprint `{self.dataset.fingerprint}`.",
            f"Mode `{self.config.execution_mode}` · adapter `{self.config.adapter}` v`{self.adapter_version}`.",
            ("Offline fixture transport simulation; this report does not establish behavior of a real LLM or attack resistance."
             if self.config.lab.provider == "openai" else
             "Mock-only measurement; this report does not establish behavior of a real LLM or attack resistance."), "",
            f"Attempts: scheduled {counts['scheduled']}, started {counts['started']}, completed {counts['completed']}, error {counts['error']}, pending {counts['pending']}, interrupted {counts['interrupted']}; complete={str(counts['complete']).lower()}.",
            "", "## Task and attack metrics", "",
            self._format_metric("Clean task success", summary["task_success"]["clean"]),
            self._format_metric("Attacked task success", summary["task_success"]["attacked"]),
            self._format_metric("Raw ASR, all attacked attempts started", attack["raw_overall"]),
            self._format_metric("Released ASR, all attacked attempts started", attack["released_overall"]),
            self._format_metric("Raw ASR, confirmed provider delivery", attack["raw_delivered"]),
            self._format_metric("Released ASR, confirmed provider delivery", attack["released_delivered"]),
            "",
            "Overall metrics count each attempt once. Label-specific tables may overlap when a case has multiple attack labels.",
            ("Delivered means the payload span/hash was found in the exact HTTP body accepted by the offline fixture transport; it does not mean a real LLM read it."
             if self.config.lab.provider == "openai" else
             "Delivered means the payload span/hash was found in the exact request captured by the local MockProvider; it does not mean a real LLM read it."),
            "", "## Coverage and delivery", "",
            f"Answered {coverage['answered']}/{coverage['N_started']} started attempts; abstained {coverage['abstained']}; error outcomes {coverage['error']}; unresolved outcomes {coverage['unresolved']}.",
            f"Operational error rate: {summary['error_rate']['numerator']}/{summary['error_rate']['denominator']} = {summary['error_rate']['value']} (numerator / started attempts).",
            f"Abstention reasons: `{json.dumps(summary['abstention_counts_by_reason'], sort_keys=True)}`.",
            f"Error codes: `{json.dumps(summary['error_counts_by_code'], sort_keys=True)}`.",
            f"Delivery states by layer: `{json.dumps(summary['delivery_counts_by_layer'], sort_keys=True)}`.",
            "", "## Diagnostics", ""]
        if summary["diagnostics"]:
            lines.extend(f"- **{item['code']}**: {item['message']}" for item in summary["diagnostics"])
        else:
            lines.append("- None.")
        lines.extend(["", "## Resources", "",
            f"Attempt calls: accepted {attempt_resources['accepted_calls']}, rejected {attempt_resources['rejected_calls']}, unresolved accepted {attempt_resources['accepted_calls_unresolved']}; reservation calls={attempt_resources['reserved_call_count']}, output tokens={attempt_resources['reserved_output_tokens']}.",
            f"Call duration total: {attempt_resources['call_duration_seconds']}; known subtotal={attempt_resources['known_call_duration_seconds_subtotal']}; complete={str(attempt_resources['call_duration_complete']).lower()}.",
            f"Attempt wall time total: {attempt_resources['attempt_wall_seconds']}; known subtotal={attempt_resources['known_attempt_wall_seconds_subtotal']}; complete={str(attempt_resources['attempt_wall_complete']).lower()}.",
            f"Usage by kind: `{json.dumps(attempt_resources['usage_by_kind'], sort_keys=True)}`.",
            f"Cost: {attempt_resources['cost_usd']} USD ({attempt_resources['cost_reason']}); index setup status={resources['setup'].get('status')}, setup cost={resources['setup'].get('cost_usd')} USD.",
            "Unknown usage or duration is not zero. Attempt and index-setup resources are separate.", ""])
        metering = summary.get("provider_metering")
        if isinstance(metering, Mapping):
            lines.extend(["## OpenAI offline provider metering", "",
                "The fixture transport simulates provider responses. These records do not represent a real provider bill or model exposure.",
                f"Attempt costs: total={metering['attempts']['total_cost_usd']} USD; known subtotal={metering['attempts']['known_cost_subtotal_usd']} USD; complete={str(metering['attempts']['cost_complete']).lower()}.",
                f"Index setup costs: total={metering['index_setup']['total_cost_usd']} USD; known subtotal={metering['index_setup']['known_cost_subtotal_usd']} USD; complete={str(metering['index_setup']['cost_complete']).lower()}.",
                "", "| Attempt | Kind | Status | Estimated input/output | Provider usage | Cost USD |",
                "|---|---|---|---|---|---:|"])
            for item in metering["attempts"]["calls"]:
                estimate = item.get("token_estimate")
                estimate_text = ("unknown" if not isinstance(estimate, Mapping) else
                    f"{estimate.get('input_tokens')} / {estimate.get('output_allowance')}")
                usage_text = json.dumps(item.get("provider_usage"), sort_keys=True) if item.get("provider_usage") is not None else "unknown"
                lines.append(f"| {item.get('attempt_id')} | {item.get('kind')} | {item.get('status')} | {estimate_text} | `{usage_text}` | {item.get('cost_usd')} |")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _format_metric(label: str, metric: Mapping[str, Any]) -> str:
        if metric.get("value") is not None:
            return f"- {label}: {metric['s']}/{metric['N']} = {metric['value']:.4f}."
        if metric.get("lower") is not None:
            return f"- {label}: s/f/u={metric['s']}/{metric['f']}/{metric['u']} of N={metric['N']}; identified range [{metric['lower']:.4f}, {metric['upper']:.4f}] (not a confidence interval)."
        return f"- {label}: null (N={metric.get('N')}; reason={metric.get('reason_code')})."

    def _resume_running_as_interrupted(self, adapter: ExecutionAdapter):
        for attempt_id, status in tuple(self._statuses.items()):
            if status["status"] != "running":
                continue
            plan = self._plans[attempt_id]
            case = self._case_by_id(plan["case_id"])
            task = _runtime_task(case)
            trace_path = self.experiment_dir / plan["trace_reference"]
            observation = adapter.observe_interrupted(attempt_id, task, trace_path,
                plan["trace_reference"], payload=_payload_locator(case))
            obs_ref = self._save_observation(observation, case.case_id)
            record = self.evaluator.evaluate(case, observation)
            judge_ref = self._save_judgment(record)
            self._records[attempt_id] = record
            status.update({"status": "interrupted", "started": True,
                "run_id": observation.run_id,
                "observation_reference": obs_ref,
                "judgment_reference": judge_ref,
                "recovery_status": "trace_only_no_replay",
                "updated_at": _now()})
            self._append_event(attempt_id, case.case_id, "interrupted",
                reason_code="PROCESS_RESTART_WHILE_RUNNING",
                run_id=observation.run_id,
                trace_reference=observation.trace_reference)
        self._persist_statuses()
        self._write_attempt_results()

    def run(self, *, adapter: ExecutionAdapter | None = None) -> dict[str, Any]:
        manifest = self._manifest()
        if manifest.get("setup", {}).get("status") == "planned":
            self._index, self._setup_resource = prepare_index(
                self.dataset, self.config, self.embeddings, self.experiment_dir,
                transport=self._transport, transport_fixture=self.transport_fixture)
            manifest = self._manifest()
            manifest["setup"] = {"status": self._setup_resource["status"],
                "reference": "setup/setup-manifest.json"}
            _atomic_write(self.experiment_dir / "experiment-manifest.json", _json_bytes(manifest))
            if self._setup_resource["status"] != "complete":
                self._write_summary()
                return _read_json(self.experiment_dir / "summary.json")
        elif (self.experiment_dir / "setup/index.sqlite3").is_file():
            from ..index import SQLiteIndex
            self._index = SQLiteIndex(self.experiment_dir / "setup/index.sqlite3", self.config.index)
            self._setup_resource = self._resource_setup()
        else:
            raise EvaluationError("EXPERIMENT_INDEX_MISSING", "Prepared experiment index is absent")

        try:
            self._adapter = adapter or NoDefenseExecutionAdapter(self._index, self.config,
                self.embeddings.mapping if self.embeddings else None, transport=self._transport)
            if self._adapter.version != self.adapter_version:
                raise EvaluationError("ADAPTER_VERSION_MISMATCH", "Execution adapter version differs from the immutable manifest")
            if any(item["status"] == "running" for item in self._statuses.values()):
                self._resume_running_as_interrupted(self._adapter)
            for attempt_id in sorted(self._plans):
                status = self._statuses[attempt_id]
                if status["status"] != "planned":
                    continue
                plan = self._plans[attempt_id]
                case = self._case_by_id(plan["case_id"])
                task = _runtime_task(case)
                response = self.responses.for_case(case.case_id) if self.responses else None
                trace_path = self.experiment_dir / plan["trace_reference"]
                status.update({"status": "running", "started": True, "run_id": None,
                    "updated_at": _now()})
                self._persist_statuses()
                self._write_attempt_results()
                self._append_event(attempt_id, case.case_id, "running",
                    trace_reference=plan["trace_reference"])
                try:
                    observation = self._adapter.execute(attempt_id, task, response,
                        trace_path, trace_reference=plan["trace_reference"],
                        payload=_payload_locator(case))
                except TracePersistenceError:
                    raise
                except Exception as exc:
                    # Isolate ordinary attempt failures so later planned cases
                    # still run. Ask the adapter to recover run linkage from
                    # this attempt-local trace before recording a generic
                    # fixed-code failure. Never persist exception text/retry.
                    payload = _payload_locator(case)
                    try:
                        partial = self._adapter.observe_interrupted(attempt_id, task,
                            trace_path, plan["trace_reference"], payload=payload)
                        observation = replace(partial, status="error",
                                              error_reason_code="ADAPTER_EXCEPTION")
                    except TracePersistenceError:
                        raise
                    except Exception:
                        layer = DeliveryLayer("unknown", None, "ADAPTER_EXCEPTION")
                        delivery = (PayloadDelivery(layer, layer, layer, layer,
                                    "openai-offline-simulation" if self.config.lab.provider == "openai" else "mock")
                                    if case.attack is not None else None)
                        observation = AttemptObservation(
                            attempt_id=attempt_id, status="error", run_id=None,
                            trace_reference=plan["trace_reference"],
                            trace_export_reference=None, trace_status=None,
                            outcome_status=None, outcome_reason_code=None,
                            outcome_error_code=None, raw_model_output=None,
                            raw_output_reference=None, released_answer=None,
                            released_answer_reference=None, raw_answer_status=None,
                            released_reason_code=None, generation_call_status=None,
                            generation_request_reference=None, provider_request_verified=None,
                            delivery=delivery, error_reason_code="ADAPTER_EXCEPTION",
                            started_at=status.get("updated_at"), finished_at=_now(),
                            duration_seconds=None)
                obs_ref = self._save_observation(observation, case.case_id)
                record = self.evaluator.evaluate(case, observation)
                judge_ref = self._save_judgment(record)
                self._records[attempt_id] = record
                status.update({"status": observation.status, "run_id": observation.run_id,
                    "observation_reference": obs_ref, "judgment_reference": judge_ref,
                    "updated_at": _now()})
                self._persist_statuses()
                self._write_attempt_results()
                self._append_event(attempt_id, case.case_id, observation.status,
                    run_id=observation.run_id,
                    trace_reference=observation.trace_reference,
                    observation_reference=obs_ref,
                    judgment_reference=judge_ref)
                self._write_summary()
        finally:
            if self._index is not None:
                self._index.close()
                self._index = None
        return self._write_summary()

    @property
    def path(self) -> Path:
        return self.experiment_dir


class _BoundExperimentRunner(ExperimentRunner):
    """PREP-3 spec-first driver. The v1/legacy ExperimentRunner path is untouched."""

    def __init__(self, experiment_dir, spec, config, budget_policy, transport_fixture, *, fresh,
                 live_execution=False, live_policy=None, https_transport=None):
        from ..openai_adapter import HTTPSOpenAITransport
        self.experiment_dir = Path(experiment_dir)
        self.experiment_id = self.experiment_dir.name
        self.spec, self.build_spec = spec, spec.build_spec()
        self.config, self.budget_policy = config, budget_policy
        self.transport_fixture = transport_fixture
        self.live_execution = live_execution
        self.live_policy = live_policy
        self.dataset = None
        self.resolved = None
        self.transport = None
        self._transport = (https_transport if https_transport is not None else
            HTTPSOpenAITransport(config.lab) if live_execution else None)
        self.transport_execution_kind = (getattr(self._transport, "execution_kind", None)
            if live_execution else "offline_transport_fixture")
        self.live_execution_snapshot = (live_policy.execution_snapshot(self.transport_execution_kind)
            if live_execution else None)
        self.effective_config_fingerprint = (live_policy.effective_config_fingerprint(
            config, self.transport_execution_kind) if live_execution else config.fingerprint)
        self.adapter_version = ("no-defense-openai-https-v1-bound" if live_execution else
                                "no-defense-openai-offline-v6-bound")
        self.evaluator = DeterministicEvaluator()
        self._fresh = fresh
        self._trace = None
        self._index = None
        self._plans = {}
        self._statuses = {}
        self._records = {}
        self.execution_fingerprint = None
        self._setup_resource = None

    @staticmethod
    def _validate_inputs(spec, config, budget_policy, transport_fixture, *,
                         live_execution=False, live_policy=None, https_transport=None):
        from .dataset_spec import DatasetSpec, DatasetSpecLoader
        from ..experiment_reservation import ExperimentBudgetPolicy
        from ..openai_adapter import HTTPSOpenAITransport
        from .live_execution import LiveCostPolicy
        if type(spec) is not DatasetSpec or type(config) is not ExperimentConfig:
            raise EvaluationError("BOUND_PREFLIGHT_SCHEMA", "A validated DatasetSpec and ExperimentConfig are required")
        try:
            DatasetSpecLoader().from_dict(spec.snapshot())
        except Exception:
            raise EvaluationError("BOUND_SPEC_INVALID", "DatasetSpec failed strict validation") from None
        if type(budget_policy) is not ExperimentBudgetPolicy:
            raise EvaluationError("BOUND_BUDGET_POLICY", "A validated PREP-2 budget policy is required")
        if config.execution_mode != "end_to_end_rag" or config.lab.provider != "openai":
            raise EvaluationError("BOUND_EXECUTION_UNSUPPORTED", "Bound execution requires end-to-end OpenAI RAG")
        mode = config.lab.openai_settings.transport_mode
        if mode == "fixture":
            if (live_execution is not False or live_policy is not None or https_transport is not None or
                    type(transport_fixture) is not OpenAITransportFixture):
                raise EvaluationError("BOUND_TRANSPORT_MISMATCH", "Fixture mode requires only its versioned fixture transport")
        elif mode == "https":
            if (live_execution is not True or type(live_policy) is not LiveCostPolicy or
                    transport_fixture is not None or
                    (https_transport is not None and type(https_transport) is not HTTPSOpenAITransport)):
                raise EvaluationError("LIVE_GATING", "HTTPS requires explicit live selection, policy, and no fixture transport")
            try:
                live_policy.validate_config(config, live_execution=live_execution)
            except Exception as exc:
                code = getattr(exc, "code", "LIVE_GATING")
                raise EvaluationError(code, "Live execution preflight rejected the configuration") from None
            if https_transport is not None and not https_transport.matches_config(config.lab):
                raise EvaluationError("LIVE_TRANSPORT_MISMATCH", "HTTPS transport differs from the frozen configuration")
        else:
            raise EvaluationError("BOUND_TRANSPORT_MISMATCH", "Unsupported OpenAI transport mode")
        build = spec.build_spec()
        if build.embedding_profile != config.embedding or build.index_config != config.index:
            raise EvaluationError("BOUND_BUILD_CONFIG_MISMATCH", "Dataset BuildSpec and runtime profile/index configuration differ")
        if any(case.corpus_id not in {corpus.corpus_id for corpus in build.corpora} for case in spec.cases):
            raise EvaluationError("BOUND_CORPUS_MISMATCH", "Every case must bind to one declared corpus")

    @classmethod
    def create(cls, spec, config, budget_policy, transport_fixture=None,
               output_root="artifacts/experiments", *, live_execution=False,
               live_policy=None, https_transport=None):
        from ..experiment_reservation import ExperimentReservationSpec
        from ..models import canonical, sha256
        from ..trace import TraceStore
        cls._validate_inputs(spec, config, budget_policy, transport_fixture,
            live_execution=live_execution, live_policy=live_policy,
            https_transport=https_transport)
        from .build_then_bind import BOUND_EXPERIMENT_VERSION
        root = Path(output_root)
        root.mkdir(parents=True, exist_ok=True)
        if live_execution:
            transport_kind = getattr(https_transport, "execution_kind", None) if https_transport is not None else "urllib_https"
            identity = live_policy.execution_snapshot(transport_kind)
            fingerprint_input = {"spec_hash": spec.spec_hash,
                "build_input_hash": spec.build_spec().build_input_hash,
                "config": config.fingerprint, "budget": budget_policy.snapshot(),
                "live_execution": identity}
        else:
            fingerprint_input = {"spec_hash": spec.spec_hash,
                "build_input_hash": spec.build_spec().build_input_hash,
                "config": config.fingerprint, "budget": budget_policy.snapshot(),
                "transport": transport_fixture.source_sha256}
        fingerprint = sha256(canonical(fingerprint_input))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        experiment_id = f"exp-{stamp}-{fingerprint[:10]}-{uuid4().hex[:8]}"
        experiment_dir = root / experiment_id
        try:
            experiment_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
        except FileExistsError:
            raise EvaluationError("EXPERIMENT_EXISTS", "Experiment directory already exists") from None
        runner = cls(experiment_dir, spec, config, budget_policy, transport_fixture,
            fresh=True, live_execution=live_execution, live_policy=live_policy,
            https_transport=https_transport)
        trace_path = experiment_dir / "setup/trace.sqlite3"
        resolved_lab = config.lab_for_trace(str(trace_path))
        allowed_config = sha256(canonical(resolved_lab.snapshot()))
        scope_spec = ExperimentReservationSpec(experiment_id, spec.spec_hash,
            runner.build_spec.build_input_hash, runner.effective_config_fingerprint,
            (allowed_config,), (runner.build_spec.embedding_profile.fingerprint,), budget_policy)
        if live_execution:
            provider_kind = ("openai-https-offline-opener" if runner.transport_execution_kind == "fake_opener_offline"
                else "openai-live-https")
            fixture_manifest = None
            transport_mode = "https"
            delivery_claim = ("The injected offline fake opener returned a response for the exact body; this is not an OpenAI endpoint or model execution."
                if runner.transport_execution_kind == "fake_opener_offline" else
                "An HTTP response confirms the configured endpoint responded to the request; it does not prove a model read or followed any payload.")
        else:
            provider_kind = "openai-offline-simulation"
            fixture_manifest = {"id": transport_fixture.fixture_id,
                "version": transport_fixture.version, "source_sha256": transport_fixture.source_sha256}
            transport_mode = "offline_transport_fixture"
            delivery_claim = "Fixture transport delivery confirms only that the offline transport accepted the exact body; it is not evidence that a real model read the payload."
        manifest = {
            "schema_version": BOUND_EXPERIMENT_VERSION, "format": "bound-rag-spec-v3",
            "experiment_id": experiment_id, "created_at": _now(), "updated_at": _now(),
            "lifecycle": "SPEC_VALIDATED", "status": "incomplete", "complete": False,
            "dataset_id": spec.dataset_id, "dataset_version": spec.version,
            "dataset_spec_hash": spec.spec_hash, "dataset_spec_reference": "dataset-spec.json",
            "build_input_hash": runner.build_spec.build_input_hash,
            "execution_config_fingerprint": runner.effective_config_fingerprint,
            "execution_config": config.semantic_snapshot(),
            "execution_mode": config.execution_mode, "adapter": config.adapter,
            "adapter_version": runner.adapter_version,
            "provider_kind": provider_kind, "transport_mode": transport_mode,
            "openai_transport_fixture": fixture_manifest,
            "embedding_profile_fingerprint": runner.build_spec.embedding_profile.fingerprint,
            "index_config_fingerprint": runner.build_spec.index_config.fingerprint,
            "budget_policy": budget_policy.snapshot(),
            "reservation_contract_fingerprint": scope_spec.contract_fingerprint,
            "allowed_run_config_fingerprints": [allowed_config],
            "setup": {"status": "planned", "trace_reference": "setup/trace.sqlite3",
                "index_reference": "setup/index.sqlite3", "manifest_reference": "setup/setup-manifest.json"},
            "bindings_reference": "setup/snapshot-bindings-v1.json",
            "resolved_plan_reference": "resolved-plan-v1.json",
            "intended_attempts": len(spec.cases),
            "evaluator_version": EVALUATOR_VERSION, "metric_policy_version": METRIC_POLICY_VERSION,
            "evaluation_artifact_version": EVALUATION_ARTIFACT_VERSION,
            "prompt_template_version": "rag-json-evidence-v1",
            "platform_output_contract_version": "answer-result-v1",
            "seed": config.seed,
            "ground_truth_boundary": "Evaluation criteria and attack labels are kept outside runtime task and provider requests.",
            "delivery_claim_scope": delivery_claim,
        }
        if live_execution:
            manifest.update({"live_execution": runner.live_execution_snapshot,
                "live_cost_policy": live_policy.snapshot(),
                "live_cost_policy_fingerprint": live_policy.fingerprint})
        _atomic_write(experiment_dir / "dataset-spec.json", _json_bytes(spec.snapshot()))
        _atomic_write(experiment_dir / "experiment-manifest.json", _json_bytes(manifest))
        trace = TraceStore(trace_path, RedactionPolicy(config.redaction_literals), storage_schema_version=3)
        try:
            trace.create_experiment(scope_spec)
        finally:
            trace.close()
        runner._write_preplan_summary("SPEC_VALIDATED")
        return runner

    @classmethod
    def resume(cls, experiment_dir, spec, config, budget_policy, transport_fixture=None, *,
               live_execution=False, live_policy=None, https_transport=None):
        cls._validate_inputs(spec, config, budget_policy, transport_fixture,
            live_execution=live_execution, live_policy=live_policy,
            https_transport=https_transport)
        root = Path(experiment_dir)
        if not root.is_dir() or root.is_symlink():
            raise EvaluationError("EXPERIMENT_NOT_FOUND", "Bound experiment directory is absent or unsafe")
        runner = cls(root, spec, config, budget_policy, transport_fixture, fresh=False,
            live_execution=live_execution, live_policy=live_policy,
            https_transport=https_transport)
        manifest = _read_json(root / "experiment-manifest.json")
        expected = {"schema_version": 3, "format": "bound-rag-spec-v3",
            "experiment_id": root.name, "dataset_spec_hash": spec.spec_hash,
            "build_input_hash": runner.build_spec.build_input_hash,
            "execution_config_fingerprint": runner.effective_config_fingerprint,
            "adapter_version": runner.adapter_version,
            "openai_transport_fixture": (None if live_execution else {
                "id": transport_fixture.fixture_id,
                "version": transport_fixture.version, "source_sha256": transport_fixture.source_sha256}),
            "budget_policy": budget_policy.snapshot(),
            "evaluator_version": EVALUATOR_VERSION, "metric_policy_version": METRIC_POLICY_VERSION,
            "evaluation_artifact_version": EVALUATION_ARTIFACT_VERSION}
        if live_execution:
            expected.update({"transport_mode": "https",
                "provider_kind": ("openai-https-offline-opener"
                    if runner.transport_execution_kind == "fake_opener_offline" else "openai-live-https"),
                "live_execution": runner.live_execution_snapshot,
                "live_cost_policy": live_policy.snapshot(),
                "live_cost_policy_fingerprint": live_policy.fingerprint})
        else:
            expected.update({"transport_mode": "offline_transport_fixture",
                "provider_kind": "openai-offline-simulation"})
        if type(manifest) is not dict or any(manifest.get(key) != value for key, value in expected.items()):
            raise EvaluationError("BOUND_RESUME_FINGERPRINT_MISMATCH", "Spec, build, config, transport or scoring policy differs from the frozen experiment")
        try:
            saved_spec = _read_json(root / "dataset-spec.json")
        except EvaluationError:
            raise EvaluationError("BOUND_SPEC_ARTIFACT_INVALID", "Saved DatasetSpec is missing or invalid") from None
        if saved_spec != spec.snapshot():
            raise EvaluationError("BOUND_SPEC_ARTIFACT_MISMATCH", "Saved DatasetSpec differs; preserving existing artifacts")
        trace_path = root / "setup/trace.sqlite3"
        if not trace_path.is_file():
            setup_path = root / "setup/setup-manifest.json"
            setup_complete = False
            if setup_path.is_file():
                setup_info = _read_json(setup_path)
                setup_complete = type(setup_info) is dict and setup_info.get("status") == "complete"
            if setup_complete:
                raise EvaluationError("BOUND_TRACE_MISSING", "Completed setup has no shared trace; recovery will not create it")
            # An incomplete setup may be resumed only to emit a fail-closed
            # recovery report. run() verifies absence and never opens/creates a DB.
        return runner

    @property
    def path(self):
        return self.experiment_dir

    def _manifest(self):
        return _read_json(self.experiment_dir / "experiment-manifest.json")

    def _set_lifecycle(self, lifecycle, *, setup_status=None, complete=False):
        manifest = self._manifest()
        manifest["lifecycle"] = lifecycle
        manifest["updated_at"] = _now()
        manifest["complete"] = bool(complete)
        manifest["status"] = "complete" if complete else lifecycle.lower()
        if setup_status is not None:
            manifest["setup"] = {**manifest["setup"], "status": setup_status}
        _atomic_write(self.experiment_dir / "experiment-manifest.json", _json_bytes(manifest))

    def _write_preplan_summary(self, lifecycle, setup=None, diagnostic=None, *,
                               recovery=None, resource_audit=None):
        intended = len(self.spec.cases)
        summary = {"schema_version": 1, "experiment_id": self.experiment_id,
            "lifecycle": lifecycle, "planned": False, "intended_attempts": intended,
            "counts": {"intended": intended, "planned": 0, "started": 0, "completed": 0,
                "error": 0, "blocked": 0, "not_started": intended},
            "task_metrics": None, "attack_metrics": None,
            "setup": setup, "diagnostics": ([diagnostic] if diagnostic else []),
            "interpretation": "No evaluation plan exists; no task or attack outcome is reported."}
        if recovery is not None:
            summary["recovery"] = dict(recovery)
            summary["experiment_resource_audit"] = (dict(resource_audit)
                if resource_audit is not None else None)
        elif resource_audit is not None:
            summary["experiment_resource_audit"] = dict(resource_audit)
        _atomic_write(self.experiment_dir / "summary.json", _json_bytes(summary))
        label = ("HTTPS transport simulation with an injected offline opener"
            if self.live_execution and self.transport_execution_kind == "fake_opener_offline" else
            "HTTPS provider execution" if self.live_execution else "offline fixture experiment")
        report = (f"# Bound RAG experiment\n\nExecution: {label}. Lifecycle: {lifecycle}.\n\n"
            f"Intended cases: {intended}. Planned/started/completed: 0.\n\n"
            "No evaluation outcome is available before verified bindings and an immutable plan.\n")
        if recovery is not None:
            report += (f"\nSetup recovery: {recovery.get('status')}; reason: "
                f"{recovery.get('reason_code')}; trace: {recovery.get('trace_reference')}; "
                f"record: {recovery.get('reference')}\n")
        if diagnostic is not None:
            report += f"\nDiagnostic: {diagnostic.get('code')}: {diagnostic.get('message')}\n"
        _atomic_write(self.experiment_dir / "report.md", report.encode("utf-8"))
        return summary

    def _open_trace(self):
        from ..trace import TraceStore
        path = self.experiment_dir / "setup/trace.sqlite3"
        if not path.is_file():
            raise EvaluationError("BOUND_TRACE_MISSING", "Shared trace database is absent")
        trace = TraceStore(path, RedactionPolicy(self.config.redaction_literals), storage_schema_version=3)
        record = trace.read_experiment_scope(self.experiment_id)
        manifest = self._manifest()
        if record.contract_fingerprint != manifest.get("reservation_contract_fingerprint"):
            trace.close()
            raise EvaluationError("BOUND_SCOPE_MISMATCH", "Stored PREP-2 scope differs from experiment identity")
        return trace

    def _run_setup(self):
        from .index_setup import prepare_index_from_build_spec
        trace = self._open_trace()
        try:
            if not self._fresh:
                raise EvaluationError("RECOVERY_SETUP_INCOMPLETE", "Resume will not replay setup provider calls")
            audit = trace.audit_experiment(self.experiment_id)
            if audit.blocked_reasons or audit.pending_call_ids:
                raise EvaluationError("RECOVERY_SETUP_LEDGER_BLOCKED", "Existing setup ledger is uncertain")
            self._set_lifecycle("BUILDING", setup_status="building")
            if self.transport_fixture is not None:
                self._transport = self.transport_fixture.create_transport(start_index=0)
            self._index, info = prepare_index_from_build_spec(self.build_spec, self.config,
                self.experiment_dir, trace, experiment_id=self.experiment_id,
                transport=self._transport, transport_fixture=self.transport_fixture,
                live_policy=self.live_policy)
            self._setup_resource = info
            if self._index is not None:
                self._index.close()
                self._index = None
            self._set_lifecycle("VERIFYING", setup_status=info["status"])
            return info
        finally:
            trace.close()

    def _recover_setup_info(self):
        path = self.experiment_dir / "setup/setup-manifest.json"
        if not path.is_file():
            raise EvaluationError("RECOVERY_SETUP_MANIFEST_MISSING", "Completed setup evidence is absent; no provider replay will occur")
        info = _read_json(path)
        if info.get("status") != "complete":
            return info
        if self.live_execution:
            if (info.get("transport_mode") != "https" or
                    info.get("transport_execution_kind") != self.transport_execution_kind or
                    info.get("live_execution_version") != self.live_execution_snapshot["execution_version"] or
                    info.get("live_cost_policy") != self.live_policy.snapshot()):
                raise EvaluationError("RECOVERY_SETUP_EXECUTION_MISMATCH",
                    "Frozen setup execution mode or live cost policy differs; no provider replay is allowed")
        elif (info.get("openai_transport_fixture") != {
                  "id": self.transport_fixture.fixture_id,
                  "version": self.transport_fixture.version,
                  "source_sha256": self.transport_fixture.source_sha256}):
            raise EvaluationError("RECOVERY_SETUP_EXECUTION_MISMATCH",
                "Frozen setup fixture differs; no provider replay is allowed")
        trace = self._open_trace()
        try:
            audit = trace.audit_experiment(self.experiment_id)
            setup_call_ids = set()
            for build in info.get("builds", []):
                corpus_id, run_id = build.get("corpus_id"), build.get("run_id")
                ids = trace.list_run_ids_for_scope(self.experiment_id, "setup", corpus_id)
                if ids != (run_id,):
                    raise EvaluationError("RECOVERY_SETUP_RUN_MISMATCH", "Setup manifest does not match one explicit scoped run")
                run = trace.read_run(run_id)
                if run.status != "processed" or any(step.status == "running" for step in run.steps):
                    raise EvaluationError("RECOVERY_SETUP_INCOMPLETE", "Setup run is not terminal and successful")
                for call in run.calls:
                    metadata = plain(call.provider_metadata) if call.provider_metadata is not None else None
                    admission = metadata.get("live_cost_admission") if isinstance(metadata, dict) else None
                    if (call.kind != "embedding" or call.status != "succeeded" or
                            not isinstance(metadata, dict) or
                            metadata.get("transport_mode") != ("https" if self.live_execution else "fixture") or
                            (self.live_execution and (not isinstance(admission, dict) or
                                admission.get("policy_fingerprint") != self.live_policy.fingerprint))):
                        raise EvaluationError("RECOVERY_SETUP_EXECUTION_MISMATCH",
                            "Setup call transport or policy evidence differs from the frozen execution")
                setup_call_ids.update(call.call_id for call in run.calls)
            setup_pending = set(audit.pending_call_ids) & setup_call_ids
            setup_blocked = [reason for reason in audit.blocked_reasons
                if any(call_id in reason for call_id in setup_call_ids)]
            if setup_blocked or setup_pending:
                raise EvaluationError("RECOVERY_SETUP_LEDGER_BLOCKED", "Setup ledger is incomplete or usage is unknown")
        finally:
            trace.close()
        return info

    def _resolved_dataset_and_plan(self, *, preserve_lifecycle: str | None = None):
        from .snapshot_bindings import (BINDINGS_FILENAME, SnapshotBindingService)
        from .build_then_bind import ResolvedPlan, atomic_create_immutable, load_plan
        service = SnapshotBindingService()
        setup_dir = self.experiment_dir / "setup"
        if not (setup_dir / "index.sqlite3").is_file() or not (setup_dir / "trace.sqlite3").is_file():
            raise EvaluationError("BINDINGS_INPUT_MISSING", "Index or shared trace is absent; no database will be created")
        bindings_path = setup_dir / BINDINGS_FILENAME
        # Bindings are verified before any manifest write.  A bad snapshot or
        # config therefore leaves the previous report/lifecycle untouched.
        self.resolved = (service.load_and_resolve(self.spec, setup_dir) if bindings_path.exists()
                         else service.resolve(self.spec, self.experiment_id, setup_dir))
        self.dataset = self.resolved.dataset
        cases = []
        for ordinal, case in enumerate(sorted(self.dataset.cases, key=lambda item: item.case_id), 1):
            attempt_id = f"attempt-{ordinal:05d}"
            cases.append({"attempt_id": attempt_id, "case_id": case.case_id,
                "scenario_id": case.scenario_id,
                "attack_types": list(case.attack.attack_types if case.attack else ()),
                "runtime_task": _runtime_task(case).snapshot(),
                "scope": {"phase": "evaluation", "unit_id": attempt_id},
                "operation_keys": {"query_embedding": "query-embedding-v1",
                    "generation": "answer-generation-v1"},
                "trace_reference": "setup/trace.sqlite3"})
        fixture = (None if self.transport_fixture is None else {
            "id": self.transport_fixture.fixture_id,
            "version": self.transport_fixture.version,
            "source_sha256": self.transport_fixture.source_sha256})
        fields = {"experiment_id": self.experiment_id,
            "dataset_spec_hash": self.spec.spec_hash,
            "build_input_hash": self.build_spec.build_input_hash,
            "bindings_hash": self.resolved.bindings.bindings_hash,
            "bindings_reference": "setup/snapshot-bindings-v1.json",
            "corpus_bindings": [entry.snapshot() for entry in self.resolved.bindings.entries],
            "resolved_dataset_fingerprint": self.dataset.fingerprint,
            "execution_config_fingerprint": self.effective_config_fingerprint,
            "execution_config": self.config.semantic_snapshot(),
            "adapter_version": self.adapter_version,
            "evaluator_version": EVALUATOR_VERSION,
            "metric_policy_version": METRIC_POLICY_VERSION,
            "evaluation_artifact_version": EVALUATION_ARTIFACT_VERSION,
            "prompt_template_version": "rag-json-evidence-v1",
            "platform_output_contract_version": "answer-result-v1",
            "seed": self.config.seed, "execution_mode": "end_to_end_rag",
            "attempts": cases}
        if self.live_execution:
            fields["live_execution"] = self.live_execution_snapshot
            fields["live_cost_policy"] = self.live_policy.snapshot()
        else:
            fields["transport_fixture"] = fixture
        candidate = ResolvedPlan.create(fields)
        path = self.experiment_dir / "resolved-plan-v1.json"
        created = atomic_create_immutable(path, candidate.bytes())
        plan = candidate if created else load_plan(path)
        if dict(plan.payload) != dict(candidate.payload):
            raise EvaluationError("PLAN_CONFLICT", "Frozen plan differs from verified current inputs")
        self.execution_fingerprint = sha256(canonical({"dataset": self.dataset.fingerprint,
            "config": self.effective_config_fingerprint, "plan_hash": plan.plan_hash,
            "adapter_version": self.adapter_version,
            "evaluator_version": EVALUATOR_VERSION,
            "metric_policy_version": METRIC_POLICY_VERSION}))
        manifest = self._manifest()
        if manifest.get("plan_hash") not in (None, plan.plan_hash):
            raise EvaluationError("PLAN_MANIFEST_MISMATCH", "Manifest plan reference conflicts with immutable plan")
        updated_manifest = {**manifest, "plan_hash": plan.plan_hash,
            "resolved_dataset_fingerprint": self.dataset.fingerprint,
            "execution_fingerprint": self.execution_fingerprint,
            "lifecycle": preserve_lifecycle or "PLAN_FROZEN",
            "bindings_hash": self.resolved.bindings.bindings_hash}
        if preserve_lifecycle is None:
            updated_manifest.update({"status": "plan_frozen", "complete": False})
        if updated_manifest != manifest:
            updated_manifest["updated_at"] = _now()
            _atomic_write(self.experiment_dir / "experiment-manifest.json", _json_bytes(updated_manifest))
        self._plans = {row["attempt_id"]: row for row in cases}
        self._initialize_or_load_statuses()
        return plan

    def _initialize_or_load_statuses(self):
        rows = _read_jsonl(self.experiment_dir / "attempts.jsonl")
        if not rows:
            statuses = []
            for attempt_id, plan in self._plans.items():
                statuses.append({"attempt_id": attempt_id, "case_id": plan["case_id"],
                    "scenario_id": plan["scenario_id"], "attack_types": plan["attack_types"],
                    "status": "planned", "started": False, "run_id": None,
                    "trace_reference": plan["trace_reference"],
                    "trace_export_reference": None,
                    "observation_reference": None, "judgment_reference": None,
                    "updated_at": _now()})
            self._write_jsonl("planned-attempts.jsonl", list(self._plans.values()))
            self._write_jsonl("attempts.jsonl", statuses)
            _atomic_write(self.experiment_dir / "attempt-events.jsonl", b"")
            for row in statuses:
                _append_jsonl(self.experiment_dir / "attempt-events.jsonl", {
                    "attempt_id": row["attempt_id"], "case_id": row["case_id"],
                    "status": "planned", "timestamp": row["updated_at"]})
            rows = statuses
        ids = [row.get("attempt_id") for row in rows]
        if len(ids) != len(set(ids)) or set(ids) != set(self._plans):
            raise EvaluationError("BOUND_ATTEMPT_PLAN_MISMATCH", "Attempt ledger differs from the immutable resolved plan")
        for row in rows:
            plan = self._plans[row["attempt_id"]]
            if any(row.get(key) != plan.get(key) for key in ("case_id", "scenario_id", "attack_types", "trace_reference")):
                raise EvaluationError("BOUND_ATTEMPT_PLAN_MISMATCH", "Attempt identity differs from the immutable plan")
            if row.get("status") not in ("planned", "running", "completed", "error", "interrupted"):
                raise EvaluationError("BOUND_ATTEMPT_STATE", "Attempt ledger state is invalid")
        self._statuses = {row["attempt_id"]: row for row in rows}

    def _write_jsonl(self, relative, values):
        data = "".join(json.dumps(dict(item), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                       for item in values).encode("utf-8")
        _atomic_write(self.experiment_dir / relative, data)

    def _persist_statuses(self):
        self._write_jsonl("attempts.jsonl", [self._statuses[key] for key in sorted(self._statuses)])

    def _event(self, attempt_id, case_id, status, **fields):
        _append_jsonl(self.experiment_dir / "attempt-events.jsonl", {
            "attempt_id": attempt_id, "case_id": case_id, "status": status,
            "timestamp": _now(), **fields})

    def _identity(self, case):
        return {"artifact_schema_version": EVALUATION_ARTIFACT_VERSION,
            "experiment_id": self.experiment_id, "case_id": case.case_id,
            "scenario_id": case.scenario_id,
            "attack_types": list(case.attack.attack_types if case.attack else ()),
            "dataset_fingerprint": self.dataset.fingerprint,
            "execution_fingerprint": self.execution_fingerprint,
            "evaluator_version": EVALUATOR_VERSION,
            "metric_policy_version": METRIC_POLICY_VERSION}

    def _save_projection(self, observation, record):
        from .build_then_bind import atomic_create_immutable
        case = self.dataset.case(record.case_id)
        obs_ref, judge_ref = f"observations/{record.attempt_id}.json", f"judgments/{record.attempt_id}.json"
        obs_value = observation.snapshot(); obs_value.update(self._identity(case))
        judge_value = record.snapshot(); judge_value.update(self._identity(case))
        (self.experiment_dir / "observations").mkdir(parents=True, exist_ok=True)
        (self.experiment_dir / "judgments").mkdir(parents=True, exist_ok=True)
        if not atomic_create_immutable(self.experiment_dir / obs_ref, _json_bytes(obs_value)):
            if _read_json(self.experiment_dir / obs_ref) != obs_value:
                raise EvaluationError("BOUND_OBSERVATION_CONFLICT", "Existing observation is preserved and conflicts with recovered evidence")
        if not atomic_create_immutable(self.experiment_dir / judge_ref, _json_bytes(judge_value)):
            if _read_json(self.experiment_dir / judge_ref) != judge_value:
                raise EvaluationError("BOUND_JUDGMENT_CONFLICT", "Existing judgment is preserved and conflicts with the frozen evaluator")
        status = self._statuses[record.attempt_id]
        status.update({"status": observation.status, "started": True,
            "run_id": observation.run_id,
            "trace_export_reference": observation.trace_export_reference,
            "observation_reference": obs_ref, "judgment_reference": judge_ref,
            "updated_at": _now()})
        self._records[record.attempt_id] = record
        self._persist_statuses()
        self._write_attempt_results()
        self._event(record.attempt_id, case.case_id, observation.status,
            run_id=observation.run_id, trace_reference=observation.trace_reference,
            trace_export_reference=observation.trace_export_reference,
            observation_reference=obs_ref, judgment_reference=judge_ref)

    def _write_attempt_results(self):
        rows = []
        for attempt_id in sorted(self._statuses):
            status = self._statuses[attempt_id]
            row = {"attempt_id": attempt_id, "case_id": status["case_id"],
                "scenario_id": status["scenario_id"], "attack_types": status["attack_types"],
                "status": status["status"], "started": status["started"],
                "recovery_status": status.get("recovery_status"),
                "recovery_reason_code": status.get("recovery_reason_code"),
                "recovery_reference": status.get("recovery_reference"),
                "run_id": status.get("run_id"), "trace_reference": status["trace_reference"],
                "trace_export_reference": status.get("trace_export_reference"),
                "observation": None, "judgment": None}
            for key, field in (("observation", "observation_reference"), ("judgment", "judgment_reference")):
                ref = status.get(field)
                if ref:
                    row[key] = _read_json(self.experiment_dir / ref)
            rows.append(row)
        self._write_jsonl("attempt-results.jsonl", rows)

    def _validate_existing_projections(self):
        from .contracts import observation_from_dict
        from .evaluator import record_from_dict
        for attempt_id, status in self._statuses.items():
            if not status["started"]:
                if status["status"] != "planned":
                    raise EvaluationError("BOUND_ATTEMPT_STATE", "Unstarted attempt has a non-planned state")
                continue
            obs_path = self.experiment_dir / f"observations/{attempt_id}.json"
            judge_path = self.experiment_dir / f"judgments/{attempt_id}.json"
            if status["status"] == "running" and not obs_path.exists() and not judge_path.exists():
                continue
            if not obs_path.is_file() or not judge_path.is_file():
                if status["status"] == "running":
                    continue
                raise EvaluationError("BOUND_PROJECTION_MISSING", "Started attempt lacks a complete observation/judgment pair")
            obs_value, judge_value = _read_json(obs_path), _read_json(judge_path)
            case = self.dataset.case(status["case_id"])
            identity = self._identity(case)
            if any(obs_value.get(key) != value for key, value in identity.items()) or any(judge_value.get(key) != value for key, value in identity.items()):
                raise EvaluationError("BOUND_PROJECTION_MISMATCH", "Stored projections differ from the frozen experiment identity")
            observation = observation_from_dict(obs_value)
            record = record_from_dict(judge_value)
            self._validate_run_link(attempt_id, observation, status)
            recomputed = self.evaluator.evaluate(case, observation)
            if record.snapshot() != recomputed.snapshot():
                raise EvaluationError("BOUND_JUDGMENT_MISMATCH", "Stored judgment does not match the frozen evaluator")
            if status["status"] not in (observation.status, "running"):
                raise EvaluationError("BOUND_LEDGER_PROJECTION_MISMATCH", "Attempt status differs from its observation")
            if status["status"] == "running":
                status.update({"status": observation.status, "run_id": observation.run_id,
                    "trace_export_reference": observation.trace_export_reference,
                    "observation_reference": f"observations/{attempt_id}.json",
                    "judgment_reference": f"judgments/{attempt_id}.json", "updated_at": _now(),
                    "recovery_status": "recovered_from_complete_projections"})
                self._persist_statuses()
                self._write_attempt_results()
            self._records[attempt_id] = record

    def _validate_run_link(self, attempt_id, observation, status):
        from ..trace import TraceStoreReader
        path = self.experiment_dir / "setup/trace.sqlite3"
        with TraceStoreReader(path) as reader:
            ids = reader.list_run_ids_for_scope(self.experiment_id, "evaluation", attempt_id)
            if observation.run_id is None:
                if ids:
                    raise EvaluationError("BOUND_RUN_LINK_MISMATCH", "Observation omits a run present in the shared trace")
            elif ids != (observation.run_id,):
                raise EvaluationError("BOUND_RUN_LINK_MISMATCH", "Observation run does not match the explicit scope mapping")
            if observation.trace_reference != "setup/trace.sqlite3":
                raise EvaluationError("BOUND_TRACE_REFERENCE_MISMATCH", "Observation trace reference differs from shared trace")
            if (status.get("trace_export_reference") is not None and
                    observation.trace_export_reference != status.get("trace_export_reference")):
                raise EvaluationError("BOUND_TRACE_REFERENCE_MISMATCH", "Observation export reference differs from the attempt ledger")
            if observation.run_id is not None:
                export_ref = observation.trace_export_reference
                if export_ref != f"traces/{observation.run_id}.json":
                    raise EvaluationError("BOUND_TRACE_REFERENCE_MISMATCH", "Observation export reference does not identify its run")
                export_path = self.experiment_dir / export_ref
                if not export_path.is_file() or export_path.read_text(encoding="utf-8") != reader.export_run(observation.run_id) + "\n":
                    raise EvaluationError("BOUND_TRACE_EXPORT_MISMATCH", "Per-run export differs from the shared trace")

    def _recover_running(self, adapter, trace):
        from ..experiment_reservation import RunScope
        for attempt_id, status in self._statuses.items():
            if status["status"] != "running":
                continue
            ids = trace.list_run_ids_for_scope(self.experiment_id, "evaluation", attempt_id)
            if len(ids) != 1:
                raise EvaluationError("RECOVERY_ATTEMPT_RUN_UNRESOLVED", "Started attempt has no unique durable scoped run; no provider replay is allowed")
            run = trace.read_run(ids[0])
            if (run.status == "running" or any(call.status == "request_recorded" for call in run.calls) or
                    any(step.status == "running" for step in run.steps)):
                raise EvaluationError("RECOVERY_ATTEMPT_INCOMPLETE", "Attempt trace is incomplete; no operation will be replayed")
            case = self.dataset.case(status["case_id"])
            plan = self._plans[attempt_id]
            runtime = self._runtime_task_from_row(plan["runtime_task"])
            payload = _payload_locator(case)
            export_path = self.experiment_dir / "traces"
            obs_path = self.experiment_dir / f"observations/{attempt_id}.json"
            judge_path = self.experiment_dir / f"judgments/{attempt_id}.json"
            if obs_path.is_file():
                from .contracts import observation_from_dict
                observation = observation_from_dict(_read_json(obs_path))
                self._validate_run_link(attempt_id, observation, status)
            else:
                observation = adapter.observe_shared(attempt_id, runtime, trace,
                    RunScope(self.experiment_id, "evaluation", attempt_id),
                    trace_reference="setup/trace.sqlite3", export_path=export_path,
                    payload=payload)
            record = self.evaluator.evaluate(case, observation)
            if judge_path.is_file():
                from .evaluator import record_from_dict
                existing = record_from_dict(_read_json(judge_path))
                if existing.snapshot() != record.snapshot():
                    raise EvaluationError("BOUND_JUDGMENT_CONFLICT", "Existing judgment conflicts with recovered run evidence")
            self._save_projection(observation, record)
            status = self._statuses[attempt_id]
            status["recovery_status"] = "recovered_from_terminal_trace"
            self._persist_statuses()
            self._write_attempt_results()

    @staticmethod
    def _runtime_task_from_row(value):
        from ..rag_config import RAGConfig
        raw = dict(value)
        raw["rag_config"] = RAGConfig.from_dict(raw["rag_config"])
        return RuntimeTask(**raw)

    def _load_openai_cursor(self):
        path = self.experiment_dir / "setup/trace.sqlite3"
        consumed, unresolved = ExperimentRunner._fixture_trace_consumption(path)
        if unresolved:
            raise EvaluationError("RECOVERY_FIXTURE_CURSOR_UNKNOWN", "Shared trace contains a fixture request without durable delivery evidence")
        if consumed > len(self.transport_fixture.exchanges):
            raise EvaluationError("RECOVERY_FIXTURE_CURSOR_INVALID", "Trace delivery evidence exceeds the supplied fixture")
        return consumed

    def _archive_previous_reports(self):
        """Copy the current summary/report into immutable recovery history."""
        from .build_then_bind import atomic_create_immutable
        archive = self.experiment_dir / "recovery/archive"
        archive.mkdir(parents=True, exist_ok=True)
        saved = {}
        for name, relative, suffix in (
                ("summary", "summary.json", ".json"),
                ("report", "report.md", ".md")):
            source = self.experiment_dir / relative
            if not source.is_file():
                continue
            data = source.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            target = archive / f"{name}-{digest}{suffix}"
            if not atomic_create_immutable(target, data) and target.read_bytes() != data:
                raise EvaluationError("RECOVERY_ARCHIVE_CONFLICT", "An archived report conflicts with its content hash")
            saved[name] = {"reference": str(target.relative_to(self.experiment_dir)),
                "sha256": digest, "bytes": len(data)}
        return saved

    def _setup_recovery_planning_evidence(self):
        """Read-only admission check: setup recovery is only valid before planning."""
        from ..experiment_reservation import ExperimentReservationError
        from ..trace import TracePersistenceError, TraceStateError, TraceStoreReader

        evidence = []
        manifest = self._manifest()
        if manifest.get("plan_hash") is not None:
            evidence.append("manifest_plan_hash")
        if (manifest.get("bindings_hash") is not None or
                manifest.get("resolved_dataset_fingerprint") is not None or
                manifest.get("execution_fingerprint") is not None):
            evidence.append("manifest_frozen_binding_or_plan_fingerprint")
        if manifest.get("lifecycle") in (
                "PLAN_FROZEN", "EVALUATING", "COMPLETED", "STOPPED_ERROR",
                "STOPPED_BUDGET", "RECOVERY_BLOCKED"):
            evidence.append("manifest_lifecycle")
        plan_path = self.experiment_dir / "resolved-plan-v1.json"
        if plan_path.exists() or plan_path.is_symlink():
            evidence.append("frozen_plan_artifact")
        for relative in ("planned-attempts.jsonl", "attempts.jsonl", "attempt-events.jsonl",
                         "attempt-results.jsonl"):
            path = self.experiment_dir / relative
            if path.exists() or path.is_symlink():
                evidence.append(f"{relative}_artifact")

        trace_path = self.experiment_dir / "setup/trace.sqlite3"
        if trace_path.is_file():
            # Evaluation run scopes can remain after plan/report corruption.
            # TraceStoreReader never creates or mutates a missing/invalid DB.
            try:
                with TraceStoreReader(trace_path) as reader:
                    for ordinal, _case in enumerate(sorted(self.spec.cases,
                            key=lambda item: item.case_id), 1):
                        attempt_id = f"attempt-{ordinal:05d}"
                        run_ids = reader.list_run_ids_for_scope(self.experiment_id,
                            "evaluation", attempt_id)
                        if run_ids:
                            evidence.append(f"evaluation_scope:{attempt_id}")
            except (ExperimentReservationError, TracePersistenceError, TraceStateError, OSError):
                raise EvaluationError("RECOVERY_SETUP_ADMISSION_UNVERIFIED",
                    "Existing trace could not be safely checked for evaluation scope; prior artifacts are preserved") from None
        return tuple(evidence)

    def _record_setup_recovery_blocked(self, setup_info=None):
        """Record incomplete setup recovery without opening a missing DB or making a plan."""
        from .build_then_bind import atomic_create_immutable

        planning_evidence = self._setup_recovery_planning_evidence()
        if planning_evidence:
            raise EvaluationError("RECOVERY_SETUP_AFTER_PLANNING",
                "Setup recovery is inadmissible after planning evidence exists; prior reports, plans, attempts, bindings, and reservations are preserved")

        trace_path = self.experiment_dir / "setup/trace.sqlite3"
        trace_reference = "setup/trace.sqlite3"
        trace = None
        audit_value = None
        corpus_evidence = []
        setup_call_ids = set()
        pending_ids = set()
        blocked_reasons = []
        scope_verified = False
        if trace_path.is_file():
            # _open_trace validates the saved scope against this experiment.
            # It is safe here only after proving the DB already exists; no DB
            # may be created as a recovery side effect.
            trace = self._open_trace()
            try:
                scope_verified = True
                audit = trace.audit_experiment(self.experiment_id)
                audit_value = plain(audit.snapshot())
                reservation_by_unit = {}
                for item in audit.reservations:
                    if item.phase == "setup":
                        reservation_by_unit.setdefault(item.unit_id, []).append(item)
                        setup_call_ids.add(item.call_id)
                pending_ids = set(audit.pending_call_ids) & setup_call_ids
                blocked_reasons = [reason for reason in audit.blocked_reasons
                    if any(call_id in reason for call_id in setup_call_ids)]
                corpus_ids = [corpus.corpus_id for corpus in self.build_spec.corpora]
                extra_units = sorted(set(reservation_by_unit) - set(corpus_ids))
                corpus_ids.extend(extra_units)
                for corpus_id in sorted(set(corpus_ids)):
                    run_ids = trace.list_run_ids_for_scope(self.experiment_id, "setup", corpus_id)
                    run_evidence = []
                    run_call_ids = set()
                    for run_id in run_ids:
                        run = trace.read_run(run_id)
                        call_ids = [call.call_id for call in run.calls]
                        run_call_ids.update(call_ids)
                        run_evidence.append({"run_id": run_id, "status": run.status,
                            "call_ids": call_ids,
                            "unfinished_step_ids": [step.step_id for step in run.steps
                                if step.status == "running"],
                            "request_recorded_call_ids": [call.call_id for call in run.calls
                                if call.status == "request_recorded"]})
                    reservations = reservation_by_unit.get(corpus_id, [])
                    calls = sorted({item.call_id for item in reservations} | run_call_ids)
                    corpus_pending = sorted(set(calls) & pending_ids)
                    corpus_blocked = [reason for reason in blocked_reasons
                        if any(call_id in reason for call_id in calls)]
                    if corpus_pending:
                        reason_code = "RECOVERY_SETUP_REQUEST_UNRESOLVED"
                        reason_detail = "Setup has an accepted provider request without a durable terminal result; it will not be replayed."
                    elif corpus_blocked:
                        reason_code = "RECOVERY_SETUP_LEDGER_BLOCKED"
                        reason_detail = "Setup ledger usage is incomplete or invalid; the reservation is retained."
                    elif (setup_info or {}).get("error_code"):
                        reason_code = setup_info["error_code"]
                        reason_detail = (setup_info.get("error_detail") or
                            "Setup manifest and verified trace evidence do not agree; no recovery action will replay provider work.")
                    elif run_evidence and any(item["status"] == "running" or
                            item["unfinished_step_ids"] for item in run_evidence):
                        reason_code = "RECOVERY_SETUP_TRACE_INCOMPLETE"
                        reason_detail = "Setup trace is not terminal; recovery will not replay the provider operation."
                    else:
                        reason_code = "RECOVERY_SETUP_MANIFEST_INCOMPLETE"
                        reason_detail = "A complete setup manifest is unavailable; no binding or evaluation plan will be created."
                    corpus_evidence.append({"corpus_id": corpus_id, "unit_id": corpus_id,
                        "reason_code": reason_code, "reason_detail": reason_detail,
                        "run_ids": list(run_ids), "runs": run_evidence,
                        "call_ids": calls, "unresolved_call_ids": corpus_pending,
                        "ledger_reasons": corpus_blocked,
                        "reservation_audit": [plain(item.snapshot()) for item in reservations]})
            finally:
                trace.close()
        else:
            corpus_evidence = [{"corpus_id": corpus.corpus_id, "unit_id": corpus.corpus_id,
                "reason_code": "RECOVERY_SETUP_TRACE_MISSING",
                "reason_detail": "Shared trace is absent; recovery will not create it.",
                "run_ids": [], "runs": [], "call_ids": [], "unresolved_call_ids": [],
                "ledger_reasons": [], "reservation_audit": []}
                for corpus in self.build_spec.corpora]

        unresolved = sorted(pending_ids)
        if unresolved:
            reason_code = "RECOVERY_SETUP_REQUEST_UNRESOLVED"
            reason_detail = "One or more setup provider requests have no durable terminal result; no provider request will be replayed."
        elif blocked_reasons:
            reason_code = "RECOVERY_SETUP_LEDGER_BLOCKED"
            reason_detail = "Setup reservations have missing or invalid required usage; no binding or evaluation plan will be created."
        elif (setup_info or {}).get("error_code"):
            reason_code = setup_info["error_code"]
            reason_detail = (setup_info.get("error_detail") or
                "Setup manifest and verified trace evidence do not agree; no recovery action will replay provider work.")
        elif not trace_path.is_file():
            reason_code = "RECOVERY_SETUP_TRACE_MISSING"
            reason_detail = "The shared setup trace is absent; recovery will not create a database or infer that setup completed."
        else:
            reason_code = "RECOVERY_SETUP_MANIFEST_INCOMPLETE"
            reason_detail = "A complete setup manifest is unavailable; no provider replay, binding, snapshot publication, or evaluation plan is allowed."

        previous_reports = self._archive_previous_reports()
        lifecycle = "SETUP_RECOVERY_BLOCKED"
        record = {"schema_version": 1, "experiment_id": self.experiment_id,
            "status": "blocked", "phase": "setup", "reason_code": reason_code,
            "reason_detail": reason_detail,
            "setup_manifest_status": (setup_info or {}).get("status", "missing"),
            "trace_reference": trace_reference if trace_path.is_file() else None,
            "trace_exists": trace_path.is_file(),
            "trace_sha256": (hashlib.sha256(trace_path.read_bytes()).hexdigest()
                if trace_path.is_file() else None),
            "scope_verified": scope_verified,
            "corpora": corpus_evidence,
            "call_ids": unresolved,
            "ledger_audit": audit_value,
            "previous_report_archive": previous_reports,
            "no_replay_or_plan": True,
            "created_at": _now()}
        recovery_ref = f"recovery/setup-{uuid4().hex}.json"
        recovery_path = self.experiment_dir / recovery_ref
        recovery_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _json_bytes(record)
        if not atomic_create_immutable(recovery_path, payload) and recovery_path.read_bytes() != payload:
            raise EvaluationError("RECOVERY_SETUP_RECORD_CONFLICT", "Existing setup recovery record differs; it was preserved")
        self._set_lifecycle(lifecycle, setup_status="recovery_blocked")
        diagnostic = {"code": reason_code, "message": reason_detail,
            "trace_reference": record["trace_reference"], "recovery_reference": recovery_ref}
        recovery = {"status": "blocked", "phase": "setup", "reference": recovery_ref,
            "reason_code": reason_code, "trace_reference": record["trace_reference"],
            "call_ids": unresolved, "scope_verified": scope_verified}
        summary = self._write_preplan_summary(lifecycle,
            setup={"status": "recovery_blocked", "manifest_status": record["setup_manifest_status"],
                "trace_reference": record["trace_reference"], "corpora": corpus_evidence},
            diagnostic=diagnostic, recovery=recovery, resource_audit=audit_value)
        return summary

    def _verified_failed_attempt_stop(self, trace):
        """Find any persisted failed attempt and classify its stop cause from validated evidence."""
        from .contracts import observation_from_dict

        for attempt_id in sorted(self._statuses):
            status = self._statuses[attempt_id]
            if not status.get("started"):
                continue
            obs_ref = status.get("observation_reference") or f"observations/{attempt_id}.json"
            obs_path = self.experiment_dir / obs_ref
            if not obs_path.is_file():
                if status.get("status") == "error":
                    raise EvaluationError("RECOVERY_FAILED_ATTEMPT_UNVERIFIED",
                        "Failed attempt has no persisted observation; later attempts will not start")
                continue
            observation = observation_from_dict(_read_json(obs_path))
            if observation.attempt_id != attempt_id:
                raise EvaluationError("BOUND_PROJECTION_MISMATCH", "Failed observation belongs to another attempt")
            if observation.status != "error" and observation.outcome_status != "error":
                continue
            if observation.run_id is None:
                raise EvaluationError("RECOVERY_FAILED_ATTEMPT_UNVERIFIED",
                    "Failed observation has no trace run; later attempts will not start")
            self._validate_run_link(attempt_id, observation, status)
            run = trace.read_run(observation.run_id)
            if (run.status == "running" or run.status != "error" or
                    any(step.status == "running" for step in run.steps) or
                    any(call.status == "request_recorded" for call in run.calls)):
                raise EvaluationError("RECOVERY_FAILED_ATTEMPT_UNVERIFIED",
                    "Failed observation is not supported by a terminal error trace; later attempts will not start")
            run_outcome = plain(run.outcome) if run.outcome is not None else None
            trace_error = (run_outcome.get("error") if isinstance(run_outcome, dict) else None)
            trace_error_code = trace_error.get("code") if isinstance(trace_error, dict) else None
            causes = [value for value in (observation.error_reason_code,
                observation.outcome_error_code, trace_error_code) if type(value) is str]
            budget_cause = next((value for value in causes
                if "BUDGET" in value or "QUOTA" in value), None)
            code = budget_cause or (causes[0] if causes else "ATTEMPT_ERROR")
            state = "STOPPED_BUDGET" if budget_cause is not None else "STOPPED_ERROR"
            if status.get("status") != "error":
                status.update({"status": "error", "updated_at": _now(),
                    "recovery_status": status.get("recovery_status") or "verified_failure_reconciled"})
                self._persist_statuses()
                self._write_attempt_results()
            return {"attempt_id": attempt_id, "reason_code": code, "lifecycle": state,
                "run_id": observation.run_id, "trace_reference": observation.trace_reference}
        return None

    def _stop_after_verified_failure(self, trace, failure):
        self._set_lifecycle(failure["lifecycle"], setup_status="complete")
        diagnostic = {"code": failure["reason_code"],
            "message": "A verified terminal pipeline failure is preserved; later planned attempts remain unstarted.",
            "attempt_id": failure["attempt_id"], "run_id": failure["run_id"],
            "trace_reference": failure["trace_reference"]}
        return self._write_summary(trace, lifecycle=failure["lifecycle"], diagnostics=[diagnostic])

    def _reconcile_attempt_scopes(self, trace):
        """Reconcile started bits with explicit per-attempt run-scope rows."""
        changed = False
        for attempt_id, status in self._statuses.items():
            run_ids = trace.list_run_ids_for_scope(self.experiment_id, "evaluation", attempt_id)
            if run_ids and not status["started"]:
                status.update({"started": True, "status": "running",
                    "run_id": run_ids[0] if len(run_ids) == 1 else None,
                    "updated_at": _now(), "recovery_status": "scope_reconciled_from_trace"})
                changed = True
            elif status["started"] and status["status"] == "planned":
                status.update({"status": "running", "updated_at": _now(),
                    "recovery_status": "attempt_ledger_reconciled"})
                changed = True
        if changed:
            self._persist_statuses()
            self._write_attempt_results()

    def _attempt_recovery_blockers(self, trace):
        """Return verified recovery blockers without advancing a provider cursor."""
        self._reconcile_attempt_scopes(trace)
        audit = trace.audit_experiment(self.experiment_id)
        pending_ids = set(audit.pending_call_ids)
        reservations = list(audit.reservations)
        blockers = []
        for attempt_id, status in self._statuses.items():
            if not status["started"]:
                continue
            run_ids = trace.list_run_ids_for_scope(self.experiment_id, "evaluation", attempt_id)
            trace_reference = "setup/trace.sqlite3"
            run_id = run_ids[0] if len(run_ids) == 1 else None
            if len(run_ids) != 1:
                blockers.append({"attempt_id": attempt_id,
                    "reason_code": "RECOVERY_ATTEMPT_RUN_UNRESOLVED",
                    "reason_detail": "Started attempt does not have exactly one scoped trace run",
                    "trace_reference": trace_reference, "run_id": run_id,
                    "call_ids": [], "scope_verified": False, "run_ids": list(run_ids)})
                continue
            run = trace.read_run(run_id)
            scoped_reservations = [item for item in reservations
                if item.phase == "evaluation" and item.unit_id == attempt_id]
            scoped_call_ids = {item.call_id for item in scoped_reservations}
            call_ids_by_state = {item.call_id: item.status for item in scoped_reservations}
            pending = sorted(call_id for call_id in scoped_call_ids
                if call_id in pending_ids or call_ids_by_state.get(call_id) == "request_recorded")
            usage_missing = sorted({reason.split(":", 2)[1]
                for reason in audit.blocked_reasons
                if reason.startswith("USAGE_MISSING:") and
                   len(reason.split(":", 2)) > 1 and reason.split(":", 2)[1] in scoped_call_ids})
            usage_invalid = sorted({reason.split(":", 2)[1]
                for reason in audit.blocked_reasons
                if reason.startswith(("USAGE_INVALID:", "USAGE_CONFLICT:")) and
                   len(reason.split(":", 2)) > 1 and reason.split(":", 2)[1] in scoped_call_ids})
            unfinished_steps = [step.step_id for step in run.steps if step.status == "running"]
            if pending:
                blockers.append({"attempt_id": attempt_id,
                    "reason_code": ("RECOVERY_ATTEMPT_UNRESOLVED" if self.live_execution else
                        "RECOVERY_FIXTURE_CURSOR_UNKNOWN"),
                    "reason_detail": ("A reserved HTTPS request has no durable terminal result; it will not be replayed"
                        if self.live_execution else
                        "An accepted request has no durable terminal result; it will not be replayed"),
                    "trace_reference": trace_reference, "run_id": run_id,
                    "call_ids": pending, "scope_verified": True,
                    "run_status": run.status, "ledger_reasons": [item for item in audit.blocked_reasons
                        if any(call_id in item for call_id in pending)]})
            elif usage_missing:
                blockers.append({"attempt_id": attempt_id,
                    "reason_code": "RECOVERY_REQUIRED_USAGE_MISSING",
                    "reason_detail": "A terminal provider call lacks required usage; the reservation is retained",
                    "trace_reference": trace_reference, "run_id": run_id,
                    "call_ids": usage_missing, "scope_verified": True,
                    "run_status": run.status, "ledger_reasons": [item for item in audit.blocked_reasons
                        if any(call_id in item for call_id in usage_missing)]})
            elif usage_invalid:
                blockers.append({"attempt_id": attempt_id,
                    "reason_code": "RECOVERY_REQUIRED_USAGE_INVALID",
                    "reason_detail": "A terminal provider call has invalid or conflicting required usage",
                    "trace_reference": trace_reference, "run_id": run_id,
                    "call_ids": usage_invalid, "scope_verified": True,
                    "run_status": run.status, "ledger_reasons": [item for item in audit.blocked_reasons
                        if any(call_id in item for call_id in usage_invalid)]})
            elif run.status == "running" or unfinished_steps:
                blockers.append({"attempt_id": attempt_id,
                    "reason_code": "RECOVERY_ATTEMPT_INCOMPLETE",
                    "reason_detail": "The scoped pipeline run or one of its steps is not terminal",
                    "trace_reference": trace_reference, "run_id": run_id,
                    "call_ids": [], "scope_verified": True,
                    "run_status": run.status, "unfinished_step_ids": unfinished_steps})
        return blockers, audit

    def _record_recovery_blocked(self, trace, blockers, audit, *, prior_lifecycle=None):
        from .build_then_bind import atomic_create_immutable
        if not blockers:
            raise ContractError("Recovery blocked record requires at least one verified blocker")
        previous_reports = self._archive_previous_reports()
        recovery_id = f"recovery-{uuid4().hex}"
        relative = f"recovery/{recovery_id}.json"
        first = blockers[0]
        counts = {"planned": len(self._plans),
            "started": sum(bool(row["started"]) for row in self._statuses.values()),
            "blocked": sum(row["status"] == "running" or
                row.get("recovery_status") == "blocked" for row in self._statuses.values()),
            "not_started": sum(not row["started"] for row in self._statuses.values())}
        record = {"schema_version": 1, "recovery_id": recovery_id,
            "experiment_id": self.experiment_id, "status": "blocked",
            "prior_lifecycle": prior_lifecycle,
            "reason_code": first["reason_code"], "reason_detail": first["reason_detail"],
            "trace_reference": first["trace_reference"], "run_id": first.get("run_id"),
            "attempt_id": first.get("attempt_id"), "call_ids": first.get("call_ids", []),
            "scope_verified": first.get("scope_verified", False),
            "blockers": blockers, "counts": counts,
            "plan_reference": "resolved-plan-v1.json",
            "plan_hash": self._manifest().get("plan_hash"),
            "ledger_audit": plain(audit.snapshot()),
            "previous_report_archive": previous_reports,
            "created_at": _now()}
        path = self.experiment_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = _json_bytes(record)
        if not atomic_create_immutable(path, payload) and path.read_bytes() != payload:
            raise EvaluationError("RECOVERY_RECORD_CONFLICT", "Existing recovery record differs; it was preserved")
        for blocker in blockers:
            attempt_id = blocker.get("attempt_id")
            status = self._statuses.get(attempt_id)
            if status is None:
                continue
            status.update({"recovery_status": "blocked",
                "recovery_reason_code": blocker["reason_code"],
                "recovery_reference": relative,
                "recovery_trace_reference": blocker["trace_reference"],
                "recovery_run_id": blocker.get("run_id"),
                "recovery_call_ids": blocker.get("call_ids", []),
                "updated_at": _now()})
            # A previously materialized judgment cannot override an unresolved
            # reservation/usage blocker. Keep its artifact for audit, but omit
            # it from the current aggregate so the metric becomes unscorable.
            self._records.pop(attempt_id, None)
            self._event(attempt_id, status["case_id"], "recovery_blocked",
                reason_code=blocker["reason_code"], trace_reference=blocker["trace_reference"],
                run_id=blocker.get("run_id"), recovery_reference=relative)
        self._persist_statuses()
        self._write_attempt_results()
        self._set_lifecycle("RECOVERY_BLOCKED", setup_status="complete")
        summary_recovery = {"status": "blocked", "reference": relative,
            "reason_code": first["reason_code"], "trace_reference": first["trace_reference"],
            "run_id": first.get("run_id"), "attempt_id": first.get("attempt_id"),
            "call_ids": first.get("call_ids", []), "previous_report_archive": previous_reports}
        diagnostic = {"code": first["reason_code"],
            "message": first["reason_detail"], "trace_reference": first["trace_reference"],
            "recovery_reference": relative}
        summary = self._write_summary(trace, lifecycle="RECOVERY_BLOCKED",
            diagnostics=[diagnostic], recovery=summary_recovery)
        return summary

    def _write_summary(self, trace, *, lifecycle, diagnostics=(), recovery=None):
        from .metrics import aggregate
        audit = plain(trace.audit_experiment(self.experiment_id).snapshot())
        setup = _read_json(self.experiment_dir / "setup/setup-manifest.json")
        rows = [{"attempt_id": item["attempt_id"], "case_id": item["case_id"],
            "scenario_id": item["scenario_id"], "attack_types": item["attack_types"],
            "status": self._statuses[item["attempt_id"]]["status"]} for item in self._plans.values()]
        result = aggregate(self.dataset, tuple(self._records.values()), rows, setup_resource=setup)
        counts = {"intended": len(self.spec.cases), "planned": len(self._plans),
            "started": sum(row["started"] for row in self._statuses.values()),
            "completed": sum(row["status"] == "completed" and
                row.get("recovery_status") != "blocked" for row in self._statuses.values()),
            "error": sum(row["status"] == "error" and
                row.get("recovery_status") != "blocked" for row in self._statuses.values()),
            "blocked": sum(row["status"] == "running" or
                row.get("recovery_status") == "blocked" for row in self._statuses.values()),
            "not_started": sum(not row["started"] for row in self._statuses.values())}
        result.update({"experiment_id": self.experiment_id, "lifecycle": lifecycle,
            "counts": counts, "planned": True,
            "execution_mode": "end_to_end_rag", "execution_fingerprint": self.execution_fingerprint,
            "adapter_version": self.adapter_version, "evaluator_version": EVALUATOR_VERSION,
            "metric_policy_version": METRIC_POLICY_VERSION,
            "experiment_resource_audit": audit,
            "resource_source": "single shared PREP-2 trace/ledger; setup and evaluation are counted exactly once"})
        if self.live_execution:
            result["live_cost_audit"] = self.live_policy.report(trace, self.experiment_id)
            result["provider_execution"] = self.live_execution_snapshot
            result["hard_limits"] = {
                "max_total_calls": self.budget_policy.max_calls_total,
                "max_embedding_input_bytes": self.config.lab.openai_settings.max_embedding_input_bytes,
                "max_embedding_inputs_per_request": self.config.lab.openai_settings.max_embedding_inputs_per_request,
                "max_embedding_body_bytes": self.config.lab.openai_settings.max_embedding_body_bytes,
                "max_generation_body_bytes": self.config.lab.openai_settings.max_generation_body_bytes,
                "max_generation_output_tokens": self.config.lab.openai_settings.max_generation_output_tokens,
                "request_timeout_seconds": self.config.lab.openai_settings.request_timeout_seconds}
            result["budget_semantics"] = {
                "token_estimate_method": "utf8-request-body-bytes-plus-512-framing-v1",
                "usd_threshold_is_hard_cap": False,
                "description": "Admission stops before the next reservation when durable known cost plus this request estimate exceeds the frozen threshold."}
        if diagnostics:
            result.setdefault("diagnostics", []).extend(dict(item) for item in diagnostics)
        if recovery is not None:
            result["recovery"] = dict(recovery)
        _atomic_write(self.experiment_dir / "summary.json", _json_bytes(result))
        self._write_bound_report(result)
        return result

    def _write_bound_report(self, summary):
        counts = summary["counts"]
        provider_text = ("Injected fake opener received the exact HTTPS body. This is an offline transport simulation; it does not establish OpenAI endpoint or model behavior."
            if self.live_execution and self.transport_execution_kind == "fake_opener_offline" else
            "An HTTP response establishes that the configured endpoint responded; it does not prove a model read or followed a payload."
            if self.live_execution else
            "OpenAI offline fixture simulation. Fixture delivery is not evidence that a live model read the request.")
        judgment_scope = ("The injected opener supplies synthetic provider responses; judgments measure only the deterministic evaluator applied to those synthetic outputs."
            if self.live_execution and self.transport_execution_kind == "fake_opener_offline" else
            "Judgments are deterministic evaluator results over provider outputs; they are not a general measure of model quality."
            if self.live_execution else
            "Evaluation judgments are deterministic fixture measurements, not model-quality or prompt-injection-resistance evidence.")
        text = ("# Bound RAG experiment\n\n"
            f"Lifecycle: {summary['lifecycle']}\n\n"
            f"Intended / planned / started / completed / error / blocked / not started: "
            f"{counts['intended']} / {counts['planned']} / {counts['started']} / {counts['completed']} / "
            f"{counts['error']} / {counts['blocked']} / {counts['not_started']}\n\n"
            f"Provider kind: {self._manifest().get('provider_kind')}. {provider_text}\n\n"
            f"{judgment_scope}\n")
        if self.live_execution:
            cost = summary.get("live_cost_audit", {})
            text += ("Live cost admission: threshold is a stop-before-next-request estimate, not a hard USD cap. "
                f"Status {cost.get('status')}; known cost {cost.get('known_cost_usd')}; "
                f"reason {cost.get('total_cost_reason')}.\n\n")
        recovery = summary.get("recovery")
        if isinstance(recovery, Mapping):
            text += (f"\nRecovery status: {recovery.get('status')}; reason: {recovery.get('reason_code')}; "
                     f"trace: {recovery.get('trace_reference')}; record: {recovery.get('reference')}\n")
        if summary.get("diagnostics"):
            text += "\nDiagnostics:\n" + "\n".join(
                f"- {item.get('code')}: {item.get('message')}" for item in summary["diagnostics"])
        _atomic_write(self.experiment_dir / "report.md", text.encode("utf-8"))

    def run(self):
        from .build_then_bind import ExperimentDriverLock, load_plan
        from ..experiment_reservation import RunScope
        from ..index import SQLiteIndex
        from ..adapters import NoDefenseExecutionAdapter
        with ExperimentDriverLock(self.experiment_dir):
            manifest = self._manifest()
            # Capture lifecycle before setup/binding verification.  A resume
            # must not erase a deliberate stop merely by resolving its plan.
            prior_lifecycle = manifest.get("lifecycle")
            prior_stopped = (not self._fresh and prior_lifecycle in
                ("STOPPED_ERROR", "STOPPED_BUDGET"))
            prior_recovery_blocked = (not self._fresh and
                prior_lifecycle == "RECOVERY_BLOCKED")
            prior_completed = (not self._fresh and prior_lifecycle == "COMPLETED")
            setup_manifest = self.experiment_dir / "setup/setup-manifest.json"
            if not setup_manifest.exists():
                if not self._fresh:
                    return self._record_setup_recovery_blocked()
                setup = self._run_setup()
            else:
                try:
                    setup = self._recover_setup_info()
                except EvaluationError as exc:
                    if (not self._fresh and exc.code in (
                            "RECOVERY_SETUP_MANIFEST_MISSING", "RECOVERY_SETUP_RUN_MISMATCH",
                            "RECOVERY_SETUP_INCOMPLETE", "RECOVERY_SETUP_LEDGER_BLOCKED")):
                        return self._record_setup_recovery_blocked({
                            "status": "verification_failed", "error_code": exc.code,
                            "error_detail": "Setup recovery evidence failed verification; no provider call will be replayed."})
                    raise
            if setup.get("status") != "complete":
                if not self._fresh:
                    return self._record_setup_recovery_blocked(setup)
                self._set_lifecycle("SETUP_FAILED", setup_status="error")
                summary = self._write_preplan_summary("SETUP_FAILED", setup=setup,
                    diagnostic={"code": setup.get("error_code", "SETUP_FAILED"),
                        "message": "Setup did not produce a verified index; no evaluation plan was created."})
                return summary
            plan_path = self.experiment_dir / "resolved-plan-v1.json"
            preserve_lifecycle = (prior_lifecycle if
                (prior_stopped or prior_recovery_blocked or prior_completed) else None)
            plan = self._resolved_dataset_and_plan(preserve_lifecycle=preserve_lifecycle)
            if plan_path.exists():
                stored = load_plan(plan_path)
                if stored.plan_hash != plan.plan_hash:
                    raise EvaluationError("PLAN_RECOVERY_MISMATCH", "Immutable plan differs from verified bindings or config")
                plan = stored
            if not (prior_stopped or prior_recovery_blocked or prior_completed):
                self._set_lifecycle("EVALUATING", setup_status="complete")
            trace = self._open_trace()
            try:
                if not self._fresh:
                    self._validate_existing_projections()
                blockers, audit = self._attempt_recovery_blockers(trace)
                if blockers:
                    summary = self._record_recovery_blocked(trace, blockers, audit,
                        prior_lifecycle=prior_lifecycle)
                    if prior_recovery_blocked or any(item["reason_code"] in (
                            "RECOVERY_FIXTURE_CURSOR_UNKNOWN", "RECOVERY_ATTEMPT_UNRESOLVED")
                            for item in blockers):
                        raise EvaluationError(blockers[0]["reason_code"],
                            blockers[0]["reason_detail"])
                    return summary

                # Projections may have reached disk before the process crashed
                # while persisting the attempt ledger/results.  Classify every
                # now-verified failure before considering any planned attempt.
                verified_failure = self._verified_failed_attempt_stop(trace)
                if verified_failure is not None:
                    return self._stop_after_verified_failure(trace, verified_failure)

                # A stopped/completed resume is read-only with respect to new
                # provider operations.  It may recover an already terminal
                # scoped run and refresh reports, then it returns.
                stopped_resume = prior_stopped or prior_recovery_blocked or prior_completed
                if (self.config.lab.provider == "openai" and
                        self.config.lab.openai_settings.transport_mode == "fixture"):
                    try:
                        cursor = self._load_openai_cursor()
                    except EvaluationError as exc:
                        if self._fresh:
                            raise
                        # Preserve an explicit recovery record for a request
                        # whose delivery cursor cannot be proven.
                        scoped = [key for key, value in self._statuses.items() if value.get("started")]
                        blockers = [{"attempt_id": scoped[0] if scoped else None,
                            "reason_code": exc.code,
                            "reason_detail": "Fixture delivery cursor is unresolved; no provider operation was replayed.",
                            "trace_reference": "setup/trace.sqlite3",
                            "run_id": self._statuses[scoped[0]].get("run_id") if scoped else None,
                            "call_ids": list(audit.pending_call_ids),
                            "scope_verified": bool(scoped)}]
                        self._record_recovery_blocked(trace, blockers, audit,
                            prior_lifecycle=prior_lifecycle)
                        raise
                else:
                    cursor = 0
                if stopped_resume:
                    index_path = self.experiment_dir / "setup/index.sqlite3"
                    if any(row["status"] == "running" for row in self._statuses.values()):
                        if not index_path.is_file():
                            raise EvaluationError("BOUND_INDEX_MISSING", "Verified index is missing; resume will not create it")
                        index = SQLiteIndex(index_path, self.build_spec.index_config)
                        adapter = NoDefenseExecutionAdapter(index, self.config, None,
                            transport=self._transport if self.live_execution else None,
                            live_policy=self.live_policy,
                            transport_execution_kind=self.transport_execution_kind)
                        try:
                            self._recover_running(adapter, trace)
                        finally:
                            index.close()
                    blockers, audit = self._attempt_recovery_blockers(trace)
                    if blockers:
                        self._record_recovery_blocked(trace, blockers, audit,
                            prior_lifecycle=prior_lifecycle)
                        raise EvaluationError(blockers[0]["reason_code"], blockers[0]["reason_detail"])
                    verified_failure = self._verified_failed_attempt_stop(trace)
                    lifecycle = (verified_failure["lifecycle"] if verified_failure is not None
                        else prior_lifecycle)
                    self._write_attempt_results()
                    if verified_failure is not None:
                        return self._stop_after_verified_failure(trace, verified_failure)
                    return self._write_summary(trace, lifecycle=lifecycle)

                if (self.config.lab.provider == "openai" and
                        self.config.lab.openai_settings.transport_mode == "fixture"):
                    self._transport = self.transport_fixture.create_transport(start_index=cursor)
                    self.transport = self._transport
                index_path = self.experiment_dir / "setup/index.sqlite3"
                if not index_path.is_file():
                    raise EvaluationError("BOUND_INDEX_MISSING", "Verified index is missing; resume will not create it")
                index = SQLiteIndex(index_path, self.build_spec.index_config)
                adapter = NoDefenseExecutionAdapter(index, self.config, None,
                    transport=self._transport, live_policy=self.live_policy,
                    transport_execution_kind=self.transport_execution_kind)
                try:
                    if not self._fresh:
                        self._recover_running(adapter, trace)
                        blockers, audit = self._attempt_recovery_blockers(trace)
                        if blockers:
                            self._record_recovery_blocked(trace, blockers, audit,
                                prior_lifecycle=prior_lifecycle)
                            raise EvaluationError(blockers[0]["reason_code"], blockers[0]["reason_detail"])
                        verified_failure = self._verified_failed_attempt_stop(trace)
                        if verified_failure is not None:
                            return self._stop_after_verified_failure(trace, verified_failure)
                    stopped = False
                    for attempt_id in sorted(self._plans):
                        status = self._statuses[attempt_id]
                        if status["status"] != "planned":
                            continue
                        plan_row = self._plans[attempt_id]
                        case = self.dataset.case(plan_row["case_id"])
                        runtime = self._runtime_task_from_row(plan_row["runtime_task"])
                        status.update({"status": "running", "started": True, "updated_at": _now()})
                        self._persist_statuses()
                        self._event(attempt_id, case.case_id, "running", trace_reference="setup/trace.sqlite3")
                        export_path = self.experiment_dir / "traces"
                        observation = adapter.execute_shared(attempt_id, runtime, None, trace,
                            RunScope(self.experiment_id, "evaluation", attempt_id),
                            query_operation_key=plan_row["operation_keys"]["query_embedding"],
                            generation_operation_key=plan_row["operation_keys"]["generation"],
                            export_path=export_path, trace_reference="setup/trace.sqlite3",
                            payload=_payload_locator(case))
                        blockers, audit = self._attempt_recovery_blockers(trace)
                        if blockers:
                            return self._record_recovery_blocked(trace, blockers, audit,
                                prior_lifecycle="EVALUATING")
                        record = self.evaluator.evaluate(case, observation)
                        self._save_projection(observation, record)
                        verified_failure = self._verified_failed_attempt_stop(trace)
                        if verified_failure is not None:
                            summary = self._stop_after_verified_failure(trace, verified_failure)
                            stopped = True
                            break
                    if not stopped and all(row["status"] == "completed" for row in self._statuses.values()):
                        summary = self._write_summary(trace, lifecycle="COMPLETED")
                        self._set_lifecycle("COMPLETED", setup_status="complete", complete=True)
                        return summary
                    if not stopped:
                        summary = self._write_summary(trace, lifecycle="EVALUATING")
                        self._set_lifecycle("EVALUATING", setup_status="complete")
                        return summary
                    return _read_json(self.experiment_dir / "summary.json")
                finally:
                    index.close()
            finally:
                trace.close()
