"""SQLite journal. Pre-call records and conservative budgets commit atomically.

Only allowlisted contract snapshots are stored. Redaction happens BEFORE SQL;
there is never an insert-raw-then-update cycle. This is a sensitive local trace,
not a general secret detector or an authorization/provenance oracle.
"""
from __future__ import annotations
from contextlib import contextmanager
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from threading import RLock
from typing import Any
from uuid import uuid4

from .config import LabConfig
from .models import (TRACE_SCHEMA_VERSION, STAGES, AnswerResult, Artifact, CallTrace, Chunk,
    ContractError, DefenseResult, Document, ErrorInfo, FrozenJson, ModelRequest,
    ModelResult, ProcessingResult, RetrievedEvidence, RunTrace, StepTrace, canonical, freeze,
    identifier, plain, sha256, snapshot)
from .embedding_models import EmbeddingProfile, EmbeddingRequest, EmbeddingResult
from .experiment_reservation import (EXPERIMENT_STORAGE_SCHEMA_VERSION,
    CallReservationRecord, ExperimentBudgetPolicy, ExperimentReservationAudit,
    ExperimentReservationError, ExperimentReservationSpec, ExperimentScopeRecord, RunScope)


class TracePersistenceError(RuntimeError):
    pass


class TraceStateError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class RedactionPolicy:
    """Explicit literals + sensitive structured keys + bearer header patterns.

    Do not pass real credentials to ModelRequest/config/artifacts in the first
    place. Arbitrary unknown secrets in free text cannot be identified reliably.
    Registered values are kept only in memory, never in trace/config snapshots.
    """
    literals: tuple[str, ...] = ()
    version: int = 2

    def __post_init__(self):
        items = tuple(self.literals)
        if (any(type(item) is not str or not item for item in items) or
                type(self.version) is not int or self.version not in (1, 2)):
            raise ContractError("Invalid redaction policy")
        object.__setattr__(self, "literals", tuple(sorted(set(items), key=len, reverse=True)))

    def sanitize(self, value: FrozenJson, *, presanitized_string_paths=()) -> tuple[FrozenJson, bool]:
        sensitive = {"authorization", "api_key", "apikey", "access_token", "refresh_token",
                     "password", "credential", "credentials", "secret", "headers", "environment", "env"}
        opaque_paths = tuple(tuple(path) for path in presanitized_string_paths)
        def redact_text(text):
            result = text
            for literal in self.literals:
                result = result.replace(literal, "[REDACTED]")
            return re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", result)

        def visit(item, depth=0, path=()):
            if isinstance(item, dict):
                out = {}
                changed = False
                for key, child in item.items():
                    child_path = path + (key,)
                    if child_path in opaque_paths:
                        # Provider response bytes have already passed the bounded
                        # response sanitizer. Re-parsing this JSON string here can
                        # mutate it after its stored-byte hash was calculated.
                        out[key] = child
                        continue
                    if key.lower().replace("-", "_") in sensitive and child is not None:
                        out[key] = "[REDACTED]"
                        changed = True
                    else:
                        out[key], child_changed = visit(child, depth + 1, child_path)
                        changed = changed or child_changed
                return out, changed
            if isinstance(item, list):
                values = [visit(child, depth + 1, path + (index,)) for index, child in enumerate(item)]
                return [value for value, _ in values], any(changed for _, changed in values)
            if isinstance(item, str):
                result = redact_text(item)
                changed = result != item
                if depth < 8:
                    try:
                        nested = json.loads(result)
                    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
                        nested = None
                    if nested is not None:
                        safe_nested, nested_changed = visit(nested, depth + 1, path)
                        if nested_changed:
                            try:
                                result = json.dumps(safe_nested, ensure_ascii=False,
                                    sort_keys=True, separators=(",", ":"), allow_nan=False)
                                result.encode("utf-8", "strict")
                            except (TypeError, ValueError, UnicodeError, RecursionError):
                                result = "[REDACTED_UNSAFE_NESTED_JSON]"
                            changed = True
                else:
                    try:
                        nested = json.loads(result)
                    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
                        nested = None
                    else:
                        # Do not mark JSON scalar strings such as "12", "0",
                        # "true" or "null" as redacted. At the depth limit we
                        # cannot safely inspect structured nested JSON, so keep
                        # the existing fail-closed marker for objects/arrays.
                        if isinstance(nested, (dict, list)):
                            result = "[REDACTED_NESTED_JSON_DEPTH_LIMIT]"
                            changed = True
                        elif isinstance(nested, str):
                            safe_nested = redact_text(nested)
                            if safe_nested != nested:
                                result = json.dumps(safe_nested, ensure_ascii=False)
                                changed = True
                            else:
                                try:
                                    deeper = json.loads(nested)
                                except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
                                    deeper = None
                                if isinstance(deeper, (dict, list)):
                                    result = "[REDACTED_NESTED_JSON_DEPTH_LIMIT]"
                                    changed = True
                return result, changed
            return item, False

        safe, changed = visit(plain(freeze(value)))
        return freeze(safe), changed


def sanitize_provider_response(body: bytes | str, policy: RedactionPolicy, *,
                               redaction_literals=(), max_stored_bytes: int = 1_048_576):
    """Return a bounded, UTF-8 JSON representation safe for local trace/artifact storage.

    Malformed, binary, oversized-after-canonicalization, or otherwise unsafe
    envelopes are replaced by a digest marker. The original response is never
    retained in those cases.
    """
    if type(policy) is not RedactionPolicy:
        raise ContractError("Provider response sanitization requires a RedactionPolicy")
    if type(body) is bytes:
        raw = body
    elif type(body) is str:
        try:
            raw = body.encode("utf-8", "strict")
        except UnicodeError:
            raw = body.encode("utf-8", "surrogatepass")
    else:
        raise ContractError("Provider response must be bytes or text")
    original_hash = hashlib.sha256(raw).hexdigest()
    effective = RedactionPolicy((*policy.literals, *tuple(redaction_literals)), policy.version)
    try:
        decoded = raw.decode("utf-8", "strict")
        parsed = json.loads(decoded, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
        safe, changed = effective.sanitize(parsed)
        stored = json.dumps(plain(safe), ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False).encode("utf-8", "strict")
        if len(stored) > max_stored_bytes:
            raise ValueError("canonical response exceeds storage cap")
        mode = "canonical_json_redacted_v2" if changed else "canonical_json_v2"
    except (UnicodeError, json.JSONDecodeError, ValueError, TypeError, RecursionError, ContractError):
        stored = f"[REDACTED_UNSAFE_PROVIDER_RESPONSE sha256={original_hash}]".encode("ascii")
        mode = "opaque_redacted_v2"
        changed = True
    return stored.decode("utf-8"), {
        "response_original_sha256": original_hash,
        "response_sha256_scope": "original_transport_response_bytes",
        "response_stored_sha256": hashlib.sha256(stored).hexdigest(),
        "response_storage_mode": mode,
        "response_redacted": bool(changed),
        "response_original_bytes": len(raw),
        "response_stored_bytes": len(stored),
    }


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(kind: str) -> str:
    return kind + "-" + uuid4().hex


def _artifacts(items) -> tuple[FrozenJson, ...]:
    result = []
    for item in items:
        if type(item) not in (Document, Chunk, RetrievedEvidence, Artifact):
            raise ContractError("Intermediate inputs must be explicit artifact contracts")
        result.append(freeze({"kind": type(item).__name__, "data": snapshot(item)}))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class PreparedCall:
    call_id: str | None
    accepted: bool
    error: ErrorInfo | None = None
    duplicate: bool = False
    recorded_status: str | None = None


class TraceStore:
    _BASE_TABLES = {"schema_info", "runs", "steps", "calls"}
    _V3_TABLES = _BASE_TABLES | {"experiment_scopes", "run_scopes", "call_reservations"}
    _V3_COLUMNS = {
        "experiment_scopes": ("experiment_id", "contract_json", "contract_fingerprint", "created_at"),
        "run_scopes": ("run_id", "experiment_id", "phase", "unit_id", "config_fingerprint"),
        "call_reservations": ("call_id", "experiment_id", "phase", "unit_id", "operation_key",
            "operation_fingerprint", "request_fingerprint", "config_fingerprint", "profile_fingerprint",
            "wire_request_sha256", "kind", "accepted", "calls_total", "generation_input_characters",
            "reserved_output_tokens", "embedding_inputs", "embedding_characters", "created_at"),
    }

    def __init__(self, path: str | Path, redaction: RedactionPolicy | None = None, *,
                 storage_schema_version: int = TRACE_SCHEMA_VERSION):
        if type(storage_schema_version) is not int or storage_schema_version not in (
                TRACE_SCHEMA_VERSION, EXPERIMENT_STORAGE_SCHEMA_VERSION):
            raise TraceStateError("Unsupported trace storage schema version")
        self.storage_schema_version = storage_schema_version
        self.path = Path(path)
        self.redaction = redaction or RedactionPolicy()
        self._lock = RLock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(self.path), isolation_level=None, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA synchronous=FULL")
            existing = {row[0] for row in self._db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if existing:
                if "schema_info" not in existing:
                    self._db.close()
                    raise TraceStateError("Existing database is not a lab trace database")
                versions = [row[0] for row in self._db.execute("SELECT version FROM schema_info")]
                if versions != [storage_schema_version]:
                    self._db.close()
                    raise TraceStateError("Unsupported trace database schema version")
                expected_tables = self._BASE_TABLES if storage_schema_version == TRACE_SCHEMA_VERSION else self._V3_TABLES
                if existing != expected_tables:
                    self._db.close()
                    raise TraceStateError("Trace database tables do not match the explicit storage schema")
                if storage_schema_version == EXPERIMENT_STORAGE_SCHEMA_VERSION:
                    self._validate_v3_table_columns(self._db)
            else:
                statements = [
                    "CREATE TABLE schema_info(version INTEGER NOT NULL)",
                    "CREATE TABLE runs(run_id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, status TEXT NOT NULL,"
                    " started_at TEXT NOT NULL, finished_at TEXT, config_json TEXT NOT NULL,"
                    " config_fingerprint TEXT NOT NULL, outcome_json TEXT,"
                    " reserved_calls INTEGER NOT NULL DEFAULT 0, reserved_output_tokens INTEGER NOT NULL DEFAULT 0,"
                    " reserved_embedding_inputs INTEGER NOT NULL DEFAULT 0,"
                    " reserved_embedding_characters INTEGER NOT NULL DEFAULT 0,"
                    " embedding_profile_fingerprint TEXT, redacted INTEGER NOT NULL DEFAULT 0)",
                    "CREATE TABLE steps(step_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),"
                    " parent_step_id TEXT REFERENCES steps(step_id), stage TEXT NOT NULL, component TEXT NOT NULL,"
                    " status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, inputs_json TEXT NOT NULL,"
                    " outputs_json TEXT NOT NULL, error_json TEXT, redacted INTEGER NOT NULL DEFAULT 0)",
                    "CREATE TABLE calls(call_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),"
                    " step_id TEXT NOT NULL REFERENCES steps(step_id), ordinal INTEGER NOT NULL, status TEXT NOT NULL,"
                    " started_at TEXT NOT NULL, finished_at TEXT, duration_seconds REAL, request_json TEXT NOT NULL,"
                    " request_fingerprint TEXT NOT NULL, result_json TEXT, error_json TEXT,"
                    " redacted INTEGER NOT NULL DEFAULT 0, kind TEXT NOT NULL DEFAULT 'generation', UNIQUE(run_id, ordinal))",
                ]
                if storage_schema_version == EXPERIMENT_STORAGE_SCHEMA_VERSION:
                    statements.extend([
                        "CREATE TABLE experiment_scopes(experiment_id TEXT PRIMARY KEY, contract_json TEXT NOT NULL,"
                        " contract_fingerprint TEXT NOT NULL, created_at TEXT NOT NULL)",
                        "CREATE TABLE run_scopes(run_id TEXT PRIMARY KEY REFERENCES runs(run_id),"
                        " experiment_id TEXT NOT NULL REFERENCES experiment_scopes(experiment_id),"
                        " phase TEXT NOT NULL CHECK(phase IN ('setup','evaluation')), unit_id TEXT NOT NULL,"
                        " config_fingerprint TEXT NOT NULL)",
                        "CREATE TABLE call_reservations(call_id TEXT PRIMARY KEY REFERENCES calls(call_id),"
                        " experiment_id TEXT NOT NULL REFERENCES experiment_scopes(experiment_id),"
                        " phase TEXT NOT NULL CHECK(phase IN ('setup','evaluation')), unit_id TEXT NOT NULL,"
                        " operation_key TEXT NOT NULL, operation_fingerprint TEXT NOT NULL,"
                        " request_fingerprint TEXT NOT NULL, config_fingerprint TEXT NOT NULL,"
                        " profile_fingerprint TEXT, wire_request_sha256 TEXT, kind TEXT NOT NULL,"
                        " accepted INTEGER NOT NULL CHECK(accepted IN (0,1)),"
                        " calls_total INTEGER NOT NULL CHECK(calls_total>=0),"
                        " generation_input_characters INTEGER NOT NULL CHECK(generation_input_characters>=0),"
                        " reserved_output_tokens INTEGER NOT NULL CHECK(reserved_output_tokens>=0),"
                        " embedding_inputs INTEGER NOT NULL CHECK(embedding_inputs>=0),"
                        " embedding_characters INTEGER NOT NULL CHECK(embedding_characters>=0),"
                        " created_at TEXT NOT NULL, UNIQUE(experiment_id,phase,unit_id,operation_key))",
                    ])
                script = "BEGIN IMMEDIATE;\n" + ";\n".join(statements) + ";\n"
                script += f"INSERT INTO schema_info(version) VALUES ({storage_schema_version});\nCOMMIT;"
                self._db.executescript(script)
                if storage_schema_version == EXPERIMENT_STORAGE_SCHEMA_VERSION:
                    self._validate_v3_table_columns(self._db)
        except TraceStateError:
            connection = getattr(self, "_db", None)
            if connection is not None:
                connection.close()
            raise
        except (sqlite3.Error, OSError):
            connection = getattr(self, "_db", None)
            if connection is not None:
                connection.close()
            raise TracePersistenceError("Unable to initialize local trace storage") from None

    @classmethod
    def _validate_v3_table_columns(cls, db):
        for table, expected in cls._V3_COLUMNS.items():
            actual = tuple(row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall())
            if actual != expected:
                raise TraceStateError("PREP-2 ledger table layout is unsupported")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            self._db.close()

    def register_redaction_literals(self, literals):
        """Keep ephemeral transport credentials available to later trace writes."""
        values = tuple(literals)
        if any(type(item) is not str or not item for item in values):
            raise ContractError("Dynamic redaction values must be nonempty strings")
        with self._lock:
            self.redaction = RedactionPolicy((*self.redaction.literals, *values), self.redaction.version)

    @contextmanager
    def _transaction(self):
        with self._lock:
            try:
                self._db.execute("BEGIN IMMEDIATE")
                yield self._db
                self._db.execute("COMMIT")
            except Exception as exc:
                try:
                    self._db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if isinstance(exc, sqlite3.Error):
                    raise TracePersistenceError("Local trace transaction failed") from None
                raise

    def _pack(self, value: Any, redaction_literals=(), *, presanitized_string_paths=()) -> tuple[str, bool]:
        if type(value) in (EmbeddingRequest, EmbeddingResult):
            value = value.snapshot()
        policy = self.redaction
        if redaction_literals:
            policy = RedactionPolicy((*policy.literals, *tuple(redaction_literals)), policy.version)
        safe, changed = policy.sanitize(snapshot(value),
            presanitized_string_paths=presanitized_string_paths)
        return canonical(safe), changed

    def _require_v3(self):
        if self.storage_schema_version != EXPERIMENT_STORAGE_SCHEMA_VERSION:
            raise ExperimentReservationError("EXPERIMENT_STORAGE_REQUIRED",
                "Experiment reservation APIs require explicit trace storage schema v3")

    @staticmethod
    def _scope_record_from_row(row) -> ExperimentScopeRecord:
        if row is None:
            raise ExperimentReservationError("EXPERIMENT_SCOPE_MISSING", "Experiment scope does not exist")
        try:
            value = json.loads(row["contract_json"])
            spec = ExperimentReservationSpec.from_dict(value)
            if (canonical(freeze(value)) != row["contract_json"] or
                    spec.experiment_id != row["experiment_id"] or
                    spec.contract_fingerprint != row["contract_fingerprint"]):
                raise ContractError("Scope record fingerprint mismatch")
            return ExperimentScopeRecord(spec, row["contract_fingerprint"], row["created_at"])
        except (ContractError, TypeError, ValueError, json.JSONDecodeError, RecursionError):
            raise ExperimentReservationError("EXPERIMENT_LEDGER_INVALID",
                "Stored experiment scope is malformed or inconsistent") from None

    def create_experiment(self, spec: ExperimentReservationSpec) -> ExperimentScopeRecord:
        self._require_v3()
        if type(spec) is not ExperimentReservationSpec:
            raise ContractError("create_experiment requires a validated ExperimentReservationSpec")
        contract_json = canonical(freeze(spec.snapshot()))
        created = now()
        with self._transaction() as db:
            row = db.execute("SELECT * FROM experiment_scopes WHERE experiment_id=?",
                             (spec.experiment_id,)).fetchone()
            if row is not None:
                existing = self._scope_record_from_row(row)
                if (existing.contract_fingerprint != spec.contract_fingerprint or
                        row["contract_json"] != contract_json):
                    raise ExperimentReservationError("EXPERIMENT_CONFLICT",
                        "Experiment ID is already bound to a different immutable contract")
                return existing
            db.execute("INSERT INTO experiment_scopes(experiment_id,contract_json,contract_fingerprint,created_at)"
                       " VALUES (?,?,?,?)",
                       (spec.experiment_id, contract_json, spec.contract_fingerprint, created))
            return ExperimentScopeRecord(spec, spec.contract_fingerprint, created)

    def read_experiment_scope(self, experiment_id: str) -> ExperimentScopeRecord:
        self._require_v3()
        identifier(experiment_id, "experiment_id")
        with self._lock:
            try:
                self._db.execute("BEGIN")
                row = self._db.execute("SELECT * FROM experiment_scopes WHERE experiment_id=?",
                                       (experiment_id,)).fetchone()
                if row is None:
                    raise ExperimentReservationError("EXPERIMENT_SCOPE_MISSING", "Experiment scope does not exist")
                record = self._scope_record_from_row(row)
                self._db.execute("COMMIT")
                return record
            except Exception as exc:
                try:
                    self._db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if isinstance(exc, sqlite3.Error):
                    raise TracePersistenceError("Unable to read experiment scope") from None
                raise

    def start_run(self, config: LabConfig, *, scope: RunScope | None = None) -> str:
        if type(config) is not LabConfig:
            raise ContractError("config must be LabConfig")
        if Path(config.trace_path).resolve() != self.path.resolve():
            raise ContractError("Trace storage path differs from the run configuration")
        if self.storage_schema_version == EXPERIMENT_STORAGE_SCHEMA_VERSION:
            if type(scope) is not RunScope:
                raise ExperimentReservationError("EXPERIMENT_SCOPE_REQUIRED",
                    "Every v3 run requires an explicit immutable experiment scope")
        elif scope is not None:
            raise ExperimentReservationError("EXPERIMENT_SCOPE_V3_ONLY",
                "Run scopes are available only in explicitly enabled v3 storage")
        run_id = _new_id("run")
        configuration = plain(config.snapshot())
        configuration["trace_redaction"] = {"policy_version": self.redaction.version,
            "registered_literal_count": len(self.redaction.literals)}
        packed, redacted = self._pack(configuration)
        config_fingerprint = sha256(canonical(config.snapshot()))
        with self._transaction() as db:
            if scope is not None:
                row = db.execute("SELECT * FROM experiment_scopes WHERE experiment_id=?",
                                 (scope.experiment_id,)).fetchone()
                scope_record = self._scope_record_from_row(row)
                if config_fingerprint not in scope_record.spec.allowed_run_config_fingerprints:
                    raise ExperimentReservationError("EXPERIMENT_RUN_CONFIG",
                        "Run LabConfig fingerprint is not allowed by the experiment contract")
            db.execute("INSERT INTO runs(run_id,schema_version,status,started_at,config_json,config_fingerprint,redacted) VALUES (?,?,?,?,?,?,?)",
                (run_id, TRACE_SCHEMA_VERSION, "running", now(), packed, config_fingerprint, redacted))
            if scope is not None:
                db.execute("INSERT INTO run_scopes(run_id,experiment_id,phase,unit_id,config_fingerprint)"
                           " VALUES (?,?,?,?,?)",
                           (run_id, scope.experiment_id, scope.phase, scope.unit_id, config_fingerprint))
        return run_id

    @staticmethod
    def _operation_fingerprint(kind: str, request_fingerprint: str, config_fingerprint: str,
                               profile_fingerprint: str | None, wire_request_sha256: str | None,
                               experiment_id: str, phase: str, unit_id: str, operation_key: str) -> str:
        identity = {"identity_schema_version": 1, "experiment_id": experiment_id,
            "phase": phase, "unit_id": unit_id, "operation_key": operation_key, "kind": kind,
            "request_fingerprint": request_fingerprint, "config_fingerprint": config_fingerprint,
            "profile_fingerprint": profile_fingerprint, "wire_request_sha256": wire_request_sha256}
        return sha256(canonical(freeze(identity)))

    def _scope_for_run(self, db, run_id: str, config_fingerprint: str):
        row = db.execute("SELECT * FROM run_scopes WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise ExperimentReservationError("EXPERIMENT_SCOPE_MISSING",
                "The v3 run has no immutable experiment scope")
        scope_row = db.execute("SELECT * FROM experiment_scopes WHERE experiment_id=?",
                               (row["experiment_id"],)).fetchone()
        scope = self._scope_record_from_row(scope_row)
        if (row["config_fingerprint"] != config_fingerprint or
                config_fingerprint not in scope.spec.allowed_run_config_fingerprints):
            raise ExperimentReservationError("EXPERIMENT_RUN_CONFIG",
                "The run configuration does not match its immutable experiment scope")
        return row, scope

    @staticmethod
    def _validate_operation_key(operation_key: str | None):
        if operation_key is None:
            raise ExperimentReservationError("OPERATION_KEY_REQUIRED",
                "A stable operation key is required for v3 calls")
        try:
            return identifier(operation_key, "operation_key")
        except ContractError:
            raise ExperimentReservationError("OPERATION_KEY_INVALID",
                "The operation key is not a valid bounded identifier") from None

    @staticmethod
    def _insert_reservation(db, *, call_id, experiment_id, phase, unit_id, operation_key,
                            operation_fingerprint, request_fingerprint, config_fingerprint,
                            profile_fingerprint, wire_request_sha256, kind, accepted, amounts):
        db.execute("""INSERT INTO call_reservations(
            call_id,experiment_id,phase,unit_id,operation_key,operation_fingerprint,
            request_fingerprint,config_fingerprint,profile_fingerprint,wire_request_sha256,
            kind,accepted,calls_total,generation_input_characters,reserved_output_tokens,
            embedding_inputs,embedding_characters,created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (call_id, experiment_id, phase, unit_id, operation_key, operation_fingerprint,
             request_fingerprint, config_fingerprint, profile_fingerprint, wire_request_sha256,
             kind, int(accepted), amounts["calls_total"], amounts["generation_input_characters"],
             amounts["reserved_output_tokens"], amounts["embedding_inputs"],
             amounts["embedding_characters"], now()))

    @staticmethod
    def _reservation_amounts(kind, request):
        if kind == "generation":
            return {"calls_total": 1,
                "generation_input_characters": sum(len(message.content) for message in request.messages),
                "reserved_output_tokens": request.parameters.max_output_tokens,
                "embedding_inputs": 0, "embedding_characters": 0}
        return {"calls_total": 1, "generation_input_characters": 0,
            "reserved_output_tokens": 0, "embedding_inputs": len(request.inputs),
            "embedding_characters": sum(len(item.text) for item in request.inputs)}

    @staticmethod
    def _zero_reservation():
        return {"calls_total": 0, "generation_input_characters": 0,
            "reserved_output_tokens": 0, "embedding_inputs": 0, "embedding_characters": 0}

    @staticmethod
    def _operation_existing(db, experiment_id, phase, unit_id, operation_key):
        return db.execute("""SELECT cr.*,c.status FROM call_reservations cr
            JOIN calls c ON c.call_id=cr.call_id
            WHERE cr.experiment_id=? AND cr.phase=? AND cr.unit_id=? AND cr.operation_key=?""",
            (experiment_id, phase, unit_id, operation_key)).fetchone()

    def _duplicate_result(self, existing, operation_fingerprint):
        if existing["operation_fingerprint"] != operation_fingerprint:
            return PreparedCall(existing["call_id"], False,
                ErrorInfo("OPERATION_CONFLICT", "Operation key is already bound to a different request"),
                True, existing["status"])
        return PreparedCall(existing["call_id"], False,
            ErrorInfo("OPERATION_ALREADY_RECORDED", "Operation key already has a recorded call"),
            True, existing["status"])

    def _v3_admission_error(self, audit, kind, amounts, profile_fingerprint=None):
        if audit.pending_call_ids:
            return ErrorInfo("EXPERIMENT_CALL_IN_FLIGHT",
                "Another accepted call in this experiment has no terminal record"), "request_rejected"
        if audit.blocked:
            return ErrorInfo("EXPERIMENT_USAGE_UNKNOWN",
                "A prior accepted call has incomplete or invalid required usage"), "request_rejected"
        policy = audit.scope.spec.budget_policy
        limits = policy.snapshot()
        dimensions = {
            "calls_total": ("max_calls_total", amounts["calls_total"]),
            "generation_input_characters": ("max_generation_input_characters_total",
                amounts["generation_input_characters"]),
            "reserved_output_tokens": ("max_reserved_output_tokens_total", amounts["reserved_output_tokens"]),
            "embedding_inputs": ("max_embedding_inputs_total", amounts["embedding_inputs"]),
            "embedding_characters": ("max_embedding_characters_total", amounts["embedding_characters"]),
        }
        for dimension, (limit_name, delta) in dimensions.items():
            if audit.reserved[dimension] + delta > limits[limit_name]:
                return ErrorInfo("EXPERIMENT_QUOTA_EXCEEDED",
                    f"The experiment {dimension.replace('_', ' ')} allowance is exhausted"), "budget_exceeded"
        if kind == "embedding":
            if profile_fingerprint not in audit.scope.spec.allowed_embedding_profile_fingerprints:
                return ErrorInfo("EMBEDDING_PROFILE_NOT_ALLOWED",
                    "Embedding profile is outside the experiment allowlist"), "request_rejected"
        return None, "request_recorded"

    @staticmethod
    def _ledger_invalid(message: str):
        raise ExperimentReservationError("EXPERIMENT_LEDGER_INVALID", message)

    @staticmethod
    def _request_application(call_row):
        try:
            raw = call_row["request_json"]
            value = json.loads(raw, parse_constant=lambda _item: (_ for _ in ()).throw(ValueError("nonfinite")))
            if canonical(freeze(value)) != raw or not isinstance(value, Mapping):
                raise ValueError("noncanonical")
            if value.get("__provider_trace_version") == 1:
                application = value.get("application")
                provider_request = value.get("provider_request")
                provider_metadata = value.get("provider_metadata")
                if provider_request is not None and type(provider_request) is not str:
                    raise ValueError("provider request")
                if provider_metadata is not None and not isinstance(provider_metadata, Mapping):
                    raise ValueError("provider metadata")
            else:
                application, provider_request, provider_metadata = value, None, None
            if not isinstance(application, Mapping):
                raise ValueError("application request")
            if sha256(canonical(freeze(application))) != call_row["request_fingerprint"]:
                raise ValueError("request fingerprint")
            wire_hash = sha256(provider_request) if provider_request is not None else None
            metadata = plain(freeze(provider_metadata)) if provider_metadata is not None else None
            return plain(freeze(application)), wire_hash, metadata
        except (TypeError, ValueError, ContractError, json.JSONDecodeError, RecursionError):
            TraceStore._ledger_invalid("A persisted v3 request is malformed or no longer matches its fingerprint")

    @staticmethod
    def _read_token_estimate(provider_metadata):
        if not isinstance(provider_metadata, Mapping):
            return None
        value = provider_metadata.get("token_estimate")
        if not isinstance(value, Mapping):
            return None
        method = value.get("method")
        input_tokens = value.get("input_tokens")
        output_allowance = value.get("output_allowance", 0)
        if (type(method) is not str or not method or type(input_tokens) is not int or input_tokens < 0 or
                type(output_allowance) is not int or output_allowance < 0):
            return None
        return {"method": method, "input_tokens": input_tokens,
                "output_allowance": output_allowance}

    @staticmethod
    def _request_reservation_quantities(kind: str, application: Mapping[str, Any]):
        zero = {"calls_total": 1, "generation_input_characters": 0, "reserved_output_tokens": 0,
                "embedding_inputs": 0, "embedding_characters": 0}
        if kind == "generation":
            messages = application.get("messages")
            parameters = application.get("parameters")
            if (type(messages) is not list or not messages or type(parameters) is not dict or
                    any(type(message) is not dict or type(message.get("content")) is not str for message in messages) or
                    type(parameters.get("max_output_tokens")) is not int or parameters["max_output_tokens"] < 0):
                TraceStore._ledger_invalid("A persisted generation request cannot be reconciled to its reservation")
            zero["generation_input_characters"] = sum(len(message["content"]) for message in messages)
            zero["reserved_output_tokens"] = parameters["max_output_tokens"]
            profile = None
        elif kind == "embedding":
            inputs = application.get("inputs")
            profile = application.get("profile_fingerprint")
            profile_value = application.get("profile")
            if (type(inputs) is not list or not inputs or type(profile) is not str or
                    not isinstance(profile_value, Mapping) or
                    sha256(canonical(freeze(profile_value))) != profile or
                    any(type(item) is not dict or type(item.get("text")) is not str for item in inputs)):
                TraceStore._ledger_invalid("A persisted embedding request cannot be reconciled to its reservation")
            zero["embedding_inputs"] = len(inputs)
            zero["embedding_characters"] = sum(len(item["text"]) for item in inputs)
        else:
            TraceStore._ledger_invalid("A persisted v3 call has an unsupported kind")
        return zero, profile

    @staticmethod
    def _usage_sources(result_json, error_json, kind: str):
        """Read only typed result usage and validated provider_usage metadata."""
        fields = ("input_tokens", "output_tokens", "total_tokens") if kind == "generation" else (
            "input_tokens", "total_tokens")
        sources: list[tuple[str, dict[str, Any]]] = []
        metadata_statuses = []
        for raw in (result_json, error_json):
            if raw is None:
                continue
            try:
                value = json.loads(raw, parse_constant=lambda _item: (_ for _ in ()).throw(ValueError("nonfinite")))
                if canonical(freeze(value)) != raw or not isinstance(value, Mapping):
                    if value is None and canonical(freeze(value)) == raw:
                        continue
                    raise ValueError("noncanonical")
            except (TypeError, ValueError, ContractError, json.JSONDecodeError, RecursionError):
                return {}, "invalid", "terminal result/error record is malformed"
            if value.get("__provider_trace_version") != 1:
                application = value
                update = None
            else:
                application = value.get("application")
                update = value.get("provider_metadata_update")
            if isinstance(application, Mapping) and "usage" in application and application.get("usage") is not None:
                usage = application.get("usage")
                if type(usage) is not dict:
                    return {}, "invalid", "typed usage is not an object"
                sources.append(("typed", usage))
            if isinstance(update, Mapping):
                if "usage_status" in update:
                    metadata_statuses.append(update.get("usage_status"))
                if update.get("provider_usage") is not None:
                    usage = update.get("provider_usage")
                    if type(usage) is not dict:
                        return {}, "invalid", "provider usage is not an object"
                    sources.append(("provider", usage))
        if any(status not in ("valid", "partial", "missing", "invalid") for status in metadata_statuses):
            return {}, "invalid", "provider usage status is invalid"
        if "invalid" in metadata_statuses:
            return {}, "invalid", "provider marked usage invalid"
        merged = {field: None for field in fields}
        for source_name, source in sources:
            if set(source) - set(fields):
                return {}, "invalid", f"{source_name} usage has unsupported fields"
            for field in fields:
                value = source.get(field)
                if value is not None and (type(value) is not int or value < 0):
                    return {}, "invalid", f"{source_name} usage has an invalid {field}"
                if value is not None and merged[field] is not None and merged[field] != value:
                    return {}, "conflict", f"typed and provider {field} values disagree"
                if value is not None:
                    merged[field] = value
        if "missing" in metadata_statuses and any(value is not None for value in merged.values()):
            return {}, "conflict", "provider marked usage missing while a usage record is present"
        input_tokens = merged.get("input_tokens")
        output_tokens = merged.get("output_tokens")
        total_tokens = merged.get("total_tokens")
        if (total_tokens is not None and input_tokens is not None and total_tokens < input_tokens +
                (output_tokens or 0)):
            return {}, "invalid", "reported total tokens contradict component usage"
        required = ("input_tokens", "output_tokens") if kind == "generation" else ("input_tokens",)
        missing = [field for field in required if merged.get(field) is None]
        return merged, "missing" if missing else "complete", ",".join(missing) if missing else None

    def _build_experiment_audit(self, db, experiment_id: str) -> ExperimentReservationAudit:
        scope_row = db.execute("SELECT * FROM experiment_scopes WHERE experiment_id=?", (experiment_id,)).fetchone()
        scope = self._scope_record_from_row(scope_row)
        spec = scope.spec
        if db.execute("SELECT 1 FROM runs r LEFT JOIN run_scopes rs ON rs.run_id=r.run_id"
                      " WHERE rs.run_id IS NULL LIMIT 1").fetchone():
            self._ledger_invalid("A v3 run has no immutable experiment scope mapping")
        if db.execute("SELECT c.call_id FROM calls c JOIN run_scopes rs ON rs.run_id=c.run_id"
                      " LEFT JOIN call_reservations cr ON cr.call_id=c.call_id"
                      " WHERE rs.experiment_id=? AND cr.call_id IS NULL LIMIT 1",
                      (experiment_id,)).fetchone():
            self._ledger_invalid("A scoped v3 call has no operation/reservation record")
        rows = db.execute("""SELECT cr.*,c.run_id,c.status,c.kind AS call_kind,c.request_json,
                    c.request_fingerprint AS call_request_fingerprint,c.result_json,c.error_json,
                    c.finished_at,c.redacted,r.config_fingerprint AS run_config_fingerprint,
                    r.reserved_calls AS run_reserved_calls,
                    r.reserved_output_tokens AS run_reserved_output_tokens,
                    r.reserved_embedding_inputs AS run_reserved_embedding_inputs,
                    r.reserved_embedding_characters AS run_reserved_embedding_characters,
                    rs.experiment_id AS run_experiment_id,rs.phase AS run_phase,
                    rs.unit_id AS run_unit_id,rs.config_fingerprint AS scope_config_fingerprint
                    FROM call_reservations cr
                    LEFT JOIN calls c ON c.call_id=cr.call_id
                    LEFT JOIN runs r ON r.run_id=c.run_id
                    LEFT JOIN run_scopes rs ON rs.run_id=c.run_id
                    WHERE cr.experiment_id=?
                    ORDER BY cr.phase,cr.unit_id,cr.operation_key""", (experiment_id,)).fetchall()
        orphan = db.execute("SELECT cr.call_id FROM call_reservations cr LEFT JOIN calls c ON c.call_id=cr.call_id"
                            " WHERE cr.experiment_id=? AND c.call_id IS NULL LIMIT 1",
                            (experiment_id,)).fetchone()
        if orphan:
            self._ledger_invalid("A v3 reservation points to a missing call")

        reservations = []
        per_run = {}
        usage_by_call = {}
        estimate_by_kind = {"generation": [], "embedding": []}
        totals = {name: 0 for name in (
            "calls_total", "generation_input_characters", "reserved_output_tokens",
            "embedding_inputs", "embedding_characters")}
        profiles_by_run = {}
        pending_ids = []
        blocked = []
        accepted_by_kind = {"generation": [], "embedding": []}
        for row in rows:
            if (row["run_id"] is None or row["run_experiment_id"] != experiment_id or
                    row["experiment_id"] != row["run_experiment_id"] or
                    row["phase"] != row["run_phase"] or row["unit_id"] != row["run_unit_id"] or
                    row["config_fingerprint"] != row["run_config_fingerprint"] or
                    row["config_fingerprint"] != row["scope_config_fingerprint"] or
                    row["config_fingerprint"] not in spec.allowed_run_config_fingerprints or
                    row["kind"] != row["call_kind"] or
                    row["request_fingerprint"] != row["call_request_fingerprint"]):
                self._ledger_invalid("A call, run, operation and experiment scope link does not reconcile")
            if type(row["accepted"]) is not int or row["accepted"] not in (0, 1):
                self._ledger_invalid("A v3 reservation has an invalid accepted flag")
            if row["phase"] not in ("setup", "evaluation"):
                self._ledger_invalid("A v3 reservation has an invalid phase")
            try:
                identifier(row["unit_id"], "unit_id")
                identifier(row["operation_key"], "operation_key")
            except ContractError:
                self._ledger_invalid("A v3 reservation has an invalid operation scope")
            amounts = {name: row[name] for name in (
                "calls_total", "generation_input_characters", "reserved_output_tokens",
                "embedding_inputs", "embedding_characters")}
            if any(type(value) is not int or value < 0 for value in amounts.values()):
                self._ledger_invalid("A v3 reservation contains an invalid quantity")
            request_row = {"request_json": row["request_json"],
                           "request_fingerprint": row["call_request_fingerprint"]}
            application, wire_hash, provider_metadata = self._request_application(request_row)
            expected_amounts, request_profile = self._request_reservation_quantities(row["kind"], application)
            if row["profile_fingerprint"] != request_profile:
                self._ledger_invalid("Embedding profile fingerprint does not match its recorded request")
            if (row["accepted"] == 1 and request_profile is not None and
                    request_profile not in spec.allowed_embedding_profile_fingerprints):
                self._ledger_invalid("A recorded embedding profile is outside the experiment allowlist")
            if row["wire_request_sha256"] != wire_hash:
                self._ledger_invalid("Provider wire request fingerprint does not match its recorded request")
            expected_operation = self._operation_fingerprint(row["kind"], row["request_fingerprint"],
                row["config_fingerprint"], row["profile_fingerprint"], row["wire_request_sha256"],
                row["experiment_id"], row["phase"], row["unit_id"], row["operation_key"])
            if row["operation_fingerprint"] != expected_operation:
                self._ledger_invalid("Operation fingerprint does not match its request/config identity")

            accepted = bool(row["accepted"])
            if accepted:
                if amounts != expected_amounts:
                    self._ledger_invalid("Accepted reservation quantities do not match the recorded request")
                if row["status"] not in ("request_recorded", "succeeded", "refused", "timeout", "provider_error", "schema_error"):
                    self._ledger_invalid("Accepted reservation has an incompatible call state")
                if ((row["status"] == "request_recorded") != (row["finished_at"] is None)):
                    self._ledger_invalid("Accepted call terminal timestamp does not match its state")
                for name, value in amounts.items():
                    totals[name] += value
                    per_run.setdefault(row["run_id"], {field: 0 for field in amounts})[name] += value
                accepted_by_kind[row["kind"]].append(row)
                estimate_by_kind[row["kind"]].append(self._read_token_estimate(provider_metadata))
                if row["kind"] == "embedding":
                    profiles_by_run.setdefault(row["run_id"], set()).add(row["profile_fingerprint"])
                if row["status"] == "request_recorded":
                    pending_ids.append(row["call_id"])
                    blocked.append(f"CALL_PENDING:{row['call_id']}")
                else:
                    usage, state, reason = self._usage_sources(row["result_json"], row["error_json"], row["kind"])
                    usage_by_call[row["call_id"]] = (usage, state, reason)
                    if state in ("invalid", "conflict"):
                        blocked.append(f"USAGE_{state.upper()}:{row['call_id']}:{reason}")
                    elif state == "missing":
                        blocked.append(f"USAGE_MISSING:{row['call_id']}:{reason}")
            else:
                if (any(amounts.values()) or row["status"] not in ("request_rejected", "budget_exceeded") or
                        row["finished_at"] is None):
                    self._ledger_invalid("Rejected operations must have zero reservation and a rejected state")
            reservations.append(CallReservationRecord(
                row["call_id"], row["run_id"], row["phase"], row["unit_id"], row["operation_key"],
                row["operation_fingerprint"], row["kind"], accepted, row["status"], **amounts))

        # Every run's legacy counters are a materialized per-run view; v3 audit
        # derives and reconciles them against accepted reservation rows.
        run_rows = db.execute("""SELECT r.run_id,r.config_fingerprint,r.embedding_profile_fingerprint,
                    rs.config_fingerprint AS scope_config_fingerprint,
                    r.reserved_calls,r.reserved_output_tokens,r.reserved_embedding_inputs,
                    r.reserved_embedding_characters
                    FROM runs r JOIN run_scopes rs ON rs.run_id=r.run_id
                    WHERE rs.experiment_id=?""", (experiment_id,)).fetchall()
        for run in run_rows:
            run_totals = per_run.get(run["run_id"], {name: 0 for name in totals})
            run_profiles = profiles_by_run.get(run["run_id"], set())
            if (run["config_fingerprint"] != run["scope_config_fingerprint"] or
                    run["config_fingerprint"] not in spec.allowed_run_config_fingerprints or
                    (len(run_profiles) > 1) or
                    (next(iter(run_profiles)) if run_profiles else None) != run["embedding_profile_fingerprint"] or
                    run["reserved_calls"] != run_totals["calls_total"] or
                    run["reserved_output_tokens"] != run_totals["reserved_output_tokens"] or
                    run["reserved_embedding_inputs"] != run_totals["embedding_inputs"] or
                    run["reserved_embedding_characters"] != run_totals["embedding_characters"]):
                self._ledger_invalid("Run counters do not reconcile with accepted v3 reservations")

        policy = spec.budget_policy
        limits = {
            "calls_total": policy.max_calls_total,
            "generation_input_characters": policy.max_generation_input_characters_total,
            "reserved_output_tokens": policy.max_reserved_output_tokens_total,
            "embedding_inputs": policy.max_embedding_inputs_total,
            "embedding_characters": policy.max_embedding_characters_total,
        }
        for name, amount in totals.items():
            if amount > limits[name]:
                self._ledger_invalid("Accepted reservations exceed their immutable experiment quota")
        remaining = {name: limits[name] - totals[name] for name in totals}

        def usage_dimension(kind, field, required):
            calls = accepted_by_kind[kind]
            values = []
            missing = []
            for call in calls:
                if call["status"] == "request_recorded":
                    missing.append(call["call_id"])
                    continue
                usage, state, reason = usage_by_call[call["call_id"]]
                value = usage.get(field)
                if state in ("invalid", "conflict"):
                    missing.append(call["call_id"])
                elif value is None:
                    missing.append(call["call_id"])
                    if required:
                        blocked.append(f"USAGE_MISSING:{call['call_id']}:{field}")
                else:
                    values.append(value)
            subtotal = sum(values) if values else (0 if not calls else None)
            total = sum(values) if not missing else None
            return {"known_subtotal": subtotal, "total": total,
                    "missing_calls": len(set(missing)), "required": required}

        def token_estimate(kind):
            items = estimate_by_kind[kind]
            estimates = [item for item in items if item is not None]
            missing = len(items) - len(estimates)
            methods = {item["method"] for item in estimates}
            comparable = len(methods) <= 1
            subtotal = (sum(item["input_tokens"] for item in estimates)
                if estimates and comparable else (0 if not items else None))
            output_subtotal = (sum(item["output_allowance"] for item in estimates)
                if estimates and comparable else (0 if not items else None))
            complete = not missing and len(methods) == 1
            return {"known_subtotal_input_tokens": subtotal,
                "total_input_tokens": sum(item["input_tokens"] for item in estimates) if complete else None,
                "known_subtotal_output_allowance": output_subtotal,
                "total_output_allowance": (sum(item["output_allowance"] for item in estimates)
                    if complete else None),
                "method": next(iter(methods)) if len(methods) == 1 else None,
                "missing_calls": missing,
                "reason": None if complete else (
                    "NO_ESTIMATE_AVAILABLE" if not estimates else
                    "MIXED_ESTIMATE_METHODS" if not comparable else "MISSING_ESTIMATE")}

        usage_report = {
            "generation": {
                "call_count": len(accepted_by_kind["generation"]),
                "input_tokens": usage_dimension("generation", "input_tokens", True),
                "output_tokens": usage_dimension("generation", "output_tokens", True),
                "provider_reported_total_tokens": usage_dimension("generation", "total_tokens", False),
            },
            "embedding": {
                "call_count": len(accepted_by_kind["embedding"]),
                "input_tokens": usage_dimension("embedding", "input_tokens", True),
                "provider_reported_total_tokens": usage_dimension("embedding", "total_tokens", False),
            },
            "token_estimate": {kind: token_estimate(kind) for kind in ("generation", "embedding")},
            "cost_usd": None,
            "cost_reason": "NO_VERSIONED_REFERENCE_PRICE",
        }
        audit = ExperimentReservationAudit(
            scope, tuple(reservations), totals, remaining, usage_report,
            tuple(sorted(set(pending_ids))), tuple(sorted(set(blocked))))
        return audit

    def audit_experiment(self, experiment_id: str) -> ExperimentReservationAudit:
        self._require_v3()
        identifier(experiment_id, "experiment_id")
        with self._lock:
            try:
                self._db.execute("BEGIN")
                audit = self._build_experiment_audit(self._db, experiment_id)
                self._db.execute("COMMIT")
                return audit
            except Exception as exc:
                try:
                    self._db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if isinstance(exc, sqlite3.Error):
                    raise TracePersistenceError("Unable to audit experiment reservations") from None
                raise

    def export_experiment_audit(self, experiment_id: str) -> str:
        return canonical(freeze(self.audit_experiment(experiment_id).snapshot()))

    def _active(self, db, run_id: str):
        row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None or row["status"] != "running":
            raise TraceStateError("Run is absent or already finished")
        return row

    def start_step(self, run_id: str, stage: str, component: str, *, inputs=(), parent_step_id: str | None = None) -> str:
        if stage not in STAGES:
            raise ContractError("Unsupported trusted stage")
        identifier(component, "component")
        packed, redacted = self._pack(_artifacts(inputs))
        component_json, component_redacted = self._pack(component)
        redacted = redacted or component_redacted
        step_id = _new_id("step")
        with self._transaction() as db:
            self._active(db, run_id)
            if parent_step_id is not None:
                parent = db.execute("SELECT run_id,status FROM steps WHERE step_id=?", (parent_step_id,)).fetchone()
                if parent is None or parent["run_id"] != run_id or parent["status"] != "running":
                    raise TraceStateError("Parent step must be active in the same run")
            db.execute("INSERT INTO steps(step_id,run_id,parent_step_id,stage,component,status,started_at,inputs_json,outputs_json,redacted) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (step_id, run_id, parent_step_id, stage, json.loads(component_json), "running", now(), packed, "[]", redacted))
            db.execute("UPDATE runs SET redacted=redacted OR ? WHERE run_id=?", (redacted, run_id))
        return step_id

    def finish_step(self, step_id: str, *, outputs=(), error: ErrorInfo | None = None):
        if error is not None and type(error) is not ErrorInfo:
            raise ContractError("error must be ErrorInfo")
        packed, redacted = self._pack(_artifacts(outputs))
        err, err_redacted = self._pack(error)
        redacted = redacted or err_redacted
        with self._transaction() as db:
            row = db.execute("SELECT * FROM steps WHERE step_id=?", (step_id,)).fetchone()
            if row is None or row["status"] != "running":
                raise TraceStateError("Step is absent or already finished")
            self._active(db, row["run_id"])
            if db.execute("SELECT 1 FROM calls WHERE step_id=? AND status='request_recorded'", (step_id,)).fetchone():
                raise TraceStateError("Step has a call without a terminal record")
            if db.execute("SELECT 1 FROM steps WHERE parent_step_id=? AND status='running'", (step_id,)).fetchone():
                raise TraceStateError("Step has unfinished child steps")
            db.execute("UPDATE steps SET status=?,finished_at=?,outputs_json=?,error_json=?,redacted=redacted OR ? WHERE step_id=?",
                ("error" if error else "succeeded", now(), packed, err, redacted, step_id))
            db.execute("UPDATE runs SET redacted=redacted OR ? WHERE run_id=?", (redacted, row["run_id"]))

    def prepare_call(self, run_id: str, step_id: str, request: ModelRequest, config: LabConfig, *,
                     provider_request: str | None = None, provider_metadata=None,
                     preflight_error: ErrorInfo | None = None,
                     operation_key: str | None = None) -> PreparedCall:
        if type(request) is not ModelRequest:
            raise ContractError("request must be ModelRequest")
        if provider_request is not None and type(provider_request) is not str:
            raise ContractError("Provider request trace must be text")
        if provider_metadata is not None and type(provider_metadata) is not dict:
            raise ContractError("Provider metadata must be an object")
        if preflight_error is not None and type(preflight_error) is not ErrorInfo:
            raise ContractError("Preflight failure must use ErrorInfo")
        request_value = snapshot(request)
        if provider_request is not None or provider_metadata is not None:
            request_value = {"__provider_trace_version": 1, "application": plain(request_value),
                "provider_request": provider_request, "provider_metadata": provider_metadata}
        request_json, redacted = self._pack(request_value)
        fingerprint = sha256(canonical(snapshot(request)))
        call_id = _new_id("call")
        v3 = self.storage_schema_version == EXPERIMENT_STORAGE_SCHEMA_VERSION
        op_key = self._validate_operation_key(operation_key) if v3 else None
        if not v3 and operation_key is not None:
            raise ExperimentReservationError("EXPERIMENT_STORAGE_REQUIRED",
                "Operation keys are available only with explicit v3 storage")
        config_fingerprint = sha256(canonical(config.snapshot()))
        wire_hash = sha256(provider_request) if provider_request is not None else None
        with self._transaction() as db:
            run = self._active(db, run_id)
            step = db.execute("SELECT run_id,status FROM steps WHERE step_id=?", (step_id,)).fetchone()
            if step is None or step["run_id"] != run_id or step["status"] != "running":
                raise TraceStateError("Call requires an active step in the same run")
            if run["config_fingerprint"] != config_fingerprint:
                raise TraceStateError("Gateway configuration does not match this run")
            scope_row = scope = audit = None
            if v3:
                scope_row, scope = self._scope_for_run(db, run_id, config_fingerprint)
                audit = self._build_experiment_audit(db, scope.spec.experiment_id)
                operation_fingerprint = self._operation_fingerprint("generation", fingerprint,
                    config_fingerprint, None, wire_hash, scope.spec.experiment_id,
                    scope_row["phase"], scope_row["unit_id"], op_key)
                existing = self._operation_existing(db, scope.spec.experiment_id,
                    scope_row["phase"], scope_row["unit_id"], op_key)
                if existing is not None:
                    return self._duplicate_result(existing, operation_fingerprint)
            error = None
            status = "request_recorded"
            if preflight_error is not None:
                error, status = preflight_error, "request_rejected"
            elif request.provider != config.provider or request.model != config.model:
                error = ErrorInfo("MODEL_NOT_CONFIGURED", "Request provider or model is not configured")
                status = "request_rejected"
            elif sum(len(message.content) for message in request.messages) > config.max_input_characters:
                error = ErrorInfo("INPUT_LIMIT", "Prepared request exceeds the character allowance")
                status = "request_rejected"
            elif request.parameters.max_output_tokens > config.max_output_tokens_per_call:
                error = ErrorInfo("OUTPUT_LIMIT", "Requested output allowance exceeds the per-call cap")
                status = "budget_exceeded"
            elif run["reserved_calls"] >= config.max_calls_per_run:
                error = ErrorInfo("CALL_BUDGET", "Run call allowance is exhausted")
                status = "budget_exceeded"
            elif run["reserved_output_tokens"] + request.parameters.max_output_tokens > config.max_reserved_output_tokens_per_run:
                error = ErrorInfo("TOKEN_BUDGET", "Run reserved output allowance is exhausted")
                status = "budget_exceeded"
            amounts = self._reservation_amounts("generation", request)
            if v3 and error is None:
                error, status = self._v3_admission_error(audit, "generation", amounts)
            self._record_request(db, run_id, step_id, call_id, "generation", request_json, fingerprint,
                status, error, redacted, output_tokens=request.parameters.max_output_tokens)
            if v3:
                self._insert_reservation(db, call_id=call_id,
                    experiment_id=scope.spec.experiment_id, phase=scope_row["phase"],
                    unit_id=scope_row["unit_id"], operation_key=op_key,
                    operation_fingerprint=operation_fingerprint, request_fingerprint=fingerprint,
                    config_fingerprint=config_fingerprint, profile_fingerprint=None,
                    wire_request_sha256=wire_hash, kind="generation", accepted=error is None,
                    amounts=amounts if error is None else self._zero_reservation())
        return PreparedCall(call_id, error is None, error)

    def _record_request(self, db, run_id, step_id, call_id, kind, request_json, fingerprint,
                        status, error, redacted, *, output_tokens=0, input_items=0,
                        input_characters=0, profile_fingerprint=None):
        ordinal = db.execute("SELECT COUNT(*)+1 FROM calls WHERE run_id=?", (run_id,)).fetchone()[0]
        timestamp = now()
        err_json, _ = self._pack(error)
        db.execute("INSERT INTO calls(call_id,run_id,step_id,ordinal,status,started_at,finished_at,duration_seconds,request_json,request_fingerprint,error_json,redacted,kind) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (call_id, run_id, step_id, ordinal, status, timestamp, timestamp if error else None,
             0.0 if error else None, request_json, fingerprint, err_json, redacted, kind))
        if error is None:
            db.execute("""UPDATE runs SET reserved_calls=reserved_calls+1,
                reserved_output_tokens=reserved_output_tokens+?,
                reserved_embedding_inputs=reserved_embedding_inputs+?,
                reserved_embedding_characters=reserved_embedding_characters+?,
                embedding_profile_fingerprint=COALESCE(embedding_profile_fingerprint,?),
                redacted=redacted OR ? WHERE run_id=?""",
                (output_tokens, input_items, input_characters, profile_fingerprint, redacted, run_id))
        elif redacted:
            db.execute("UPDATE runs SET redacted=1 WHERE run_id=?", (run_id,))

    def prepare_embedding_call(self, run_id: str, step_id: str, request: EmbeddingRequest,
                               config: LabConfig, expected_profile: EmbeddingProfile, *,
                               provider_request: str | None = None, provider_metadata=None,
                               preflight_error: ErrorInfo | None = None,
                               operation_key: str | None = None) -> PreparedCall:
        if type(request) is not EmbeddingRequest or type(expected_profile) is not EmbeddingProfile:
            raise ContractError("Embedding call requires explicit contracts")
        if provider_request is not None and type(provider_request) is not str:
            raise ContractError("Provider request trace must be text")
        if provider_metadata is not None and type(provider_metadata) is not dict:
            raise ContractError("Provider metadata must be an object")
        if preflight_error is not None and type(preflight_error) is not ErrorInfo:
            raise ContractError("Preflight failure must use ErrorInfo")
        request_value = request.snapshot()
        if provider_request is not None or provider_metadata is not None:
            request_value = {"__provider_trace_version": 1, "application": plain(request_value),
                "provider_request": provider_request, "provider_metadata": provider_metadata}
        request_json, redacted = self._pack(request_value)
        fingerprint = sha256(canonical(request.snapshot()))
        call_id = _new_id("call")
        count, characters = len(request.inputs), sum(len(item.text) for item in request.inputs)
        v3 = self.storage_schema_version == EXPERIMENT_STORAGE_SCHEMA_VERSION
        op_key = self._validate_operation_key(operation_key) if v3 else None
        if not v3 and operation_key is not None:
            raise ExperimentReservationError("EXPERIMENT_STORAGE_REQUIRED",
                "Operation keys are available only with explicit v3 storage")
        config_fingerprint = sha256(canonical(config.snapshot()))
        wire_hash = sha256(provider_request) if provider_request is not None else None
        profile_fingerprint = request.profile.fingerprint
        with self._transaction() as db:
            run = self._active(db, run_id)
            step = db.execute("SELECT run_id,status FROM steps WHERE step_id=?", (step_id,)).fetchone()
            if step is None or step["run_id"] != run_id or step["status"] != "running":
                raise TraceStateError("Embedding call requires an active step in the same run")
            if run["config_fingerprint"] != config_fingerprint:
                raise TraceStateError("Gateway configuration does not match this run")
            scope_row = scope = audit = operation_fingerprint = None
            if v3:
                scope_row, scope = self._scope_for_run(db, run_id, config_fingerprint)
                audit = self._build_experiment_audit(db, scope.spec.experiment_id)
                operation_fingerprint = self._operation_fingerprint("embedding", fingerprint,
                    config_fingerprint, profile_fingerprint, wire_hash, scope.spec.experiment_id,
                    scope_row["phase"], scope_row["unit_id"], op_key)
                existing = self._operation_existing(db, scope.spec.experiment_id,
                    scope_row["phase"], scope_row["unit_id"], op_key)
                if existing is not None:
                    return self._duplicate_result(existing, operation_fingerprint)
            error, status = None, "request_recorded"
            if preflight_error is not None:
                error, status = preflight_error, "request_rejected"
            elif request.profile != expected_profile or run["embedding_profile_fingerprint"] not in (None, expected_profile.fingerprint):
                error, status = ErrorInfo("EMBEDDING_PROFILE_MISMATCH", "Embedding profile differs from this run"), "request_rejected"
            elif count > config.max_embedding_batch_size or request.profile.dimension > config.max_embedding_dimension:
                error, status = ErrorInfo("EMBEDDING_SHAPE_LIMIT", "Embedding batch or dimension exceeds the cap"), "request_rejected"
            elif characters > config.max_embedding_characters_per_call:
                error, status = ErrorInfo("EMBEDDING_INPUT_LIMIT", "Embedding input exceeds the per-call character cap"), "request_rejected"
            elif run["reserved_calls"] >= config.max_calls_per_run:
                error, status = ErrorInfo("CALL_BUDGET", "Run call allowance is exhausted"), "budget_exceeded"
            elif run["reserved_embedding_inputs"] + count > config.max_embedding_inputs_per_run:
                error, status = ErrorInfo("EMBEDDING_ITEM_BUDGET", "Run embedding input allowance is exhausted"), "budget_exceeded"
            elif run["reserved_embedding_characters"] + characters > config.max_embedding_characters_per_run:
                error, status = ErrorInfo("EMBEDDING_CHARACTER_BUDGET", "Run embedding character allowance is exhausted"), "budget_exceeded"
            amounts = self._reservation_amounts("embedding", request)
            if v3 and error is None:
                error, status = self._v3_admission_error(audit, "embedding", amounts, profile_fingerprint)
            self._record_request(db, run_id, step_id, call_id, "embedding", request_json, fingerprint,
                status, error, redacted, input_items=count, input_characters=characters,
                profile_fingerprint=(profile_fingerprint if v3 else expected_profile.fingerprint))
            if v3:
                self._insert_reservation(db, call_id=call_id,
                    experiment_id=scope.spec.experiment_id, phase=scope_row["phase"],
                    unit_id=scope_row["unit_id"], operation_key=op_key,
                    operation_fingerprint=operation_fingerprint, request_fingerprint=fingerprint,
                    config_fingerprint=config_fingerprint, profile_fingerprint=profile_fingerprint,
                    wire_request_sha256=wire_hash, kind="embedding", accepted=error is None,
                    amounts=amounts if error is None else self._zero_reservation())
        return PreparedCall(call_id, error is None, error)

    def finish_call(self, call_id: str, status: str, duration_seconds: float, *,
                    result: ModelResult | EmbeddingResult | None = None, error: ErrorInfo | None = None,
                    provider_response: str | None = None, provider_metadata_update=None,
                    redaction_literals=()):
        if status not in ("succeeded", "refused", "timeout", "provider_error", "schema_error"):
            raise ContractError("Unsupported terminal call status")
        if type(duration_seconds) not in (int, float) or not math.isfinite(duration_seconds) or duration_seconds < 0:
            raise ContractError("duration_seconds must be nonnegative")
        if status == "succeeded":
            if type(result) not in (ModelResult, EmbeddingResult) or error is not None:
                raise ContractError("Successful call requires an explicit model result")
        elif status == "refused":
            if result is not None or error is not None:
                raise ContractError("Refused call cannot contain a model result or operational error")
        elif type(error) is not ErrorInfo or result is not None:
            raise ContractError("Failed call requires only ErrorInfo")
        if provider_response is not None and type(provider_response) is not str:
            raise ContractError("Provider response trace must be text")
        if provider_metadata_update is not None and type(provider_metadata_update) is not dict:
            raise ContractError("Provider metadata update must be an object")
        metadata_update = dict(provider_metadata_update or {})
        response_redacted = False
        if provider_response is not None:
            provider_response, storage_metadata = sanitize_provider_response(
                provider_response, self.redaction, redaction_literals=redaction_literals)
            metadata_update.update(storage_metadata)
            response_redacted = storage_metadata["response_redacted"]
        elif metadata_update.get("response_sha256") is not None:
            # A response hash with no UTF-8 envelope means the body was not
            # safe to retain. Record its original digest only.
            metadata_update.update({
                "response_original_sha256": metadata_update.get("response_sha256"),
                "response_sha256_scope": "original_transport_response_bytes",
                "response_stored_sha256": None,
                "response_storage_mode": "not_stored_invalid_or_unavailable_v1",
                "response_redacted": True,
                "response_stored_bytes": 0,
            })
            response_redacted = True
        def call_snapshot(value):
            if type(value) in (EmbeddingRequest, EmbeddingResult):
                return value.snapshot()
            return snapshot(value)
        if provider_response is not None or metadata_update:
            result_value = {"__provider_trace_version": 1, "application": call_snapshot(result),
                "provider_response": provider_response, "provider_metadata_update": metadata_update}
            error_value = {"__provider_trace_version": 1, "application": call_snapshot(error),
                "provider_response": provider_response, "provider_metadata_update": metadata_update}
        else:
            result_value, error_value = result, error
        # provider_response was sanitized above. Keep it opaque during the
        # outer call-envelope redaction so the persisted bytes remain exactly
        # the bytes covered by response_stored_sha256/response_stored_bytes.
        # The wrapper marker and provider_response are sibling fields in both
        # result_value and error_value. Keep only this already-sanitized field
        # opaque; all other envelope values still pass through RedactionPolicy.
        opaque_response_path = (("provider_response",),)
        result_json, r_redacted = self._pack(result_value, redaction_literals,
            presanitized_string_paths=opaque_response_path)
        error_json, e_redacted = self._pack(error_value, redaction_literals,
            presanitized_string_paths=opaque_response_path)
        redacted = r_redacted or e_redacted or response_redacted
        with self._transaction() as db:
            row = db.execute("SELECT run_id,status,kind FROM calls WHERE call_id=?", (call_id,)).fetchone()
            if row is None or row["status"] != "request_recorded":
                raise TraceStateError("Call is absent or already terminal")
            if result is not None and (row["kind"] == "embedding") != (type(result) is EmbeddingResult):
                raise ContractError("Result kind differs from the recorded call")
            db.execute("UPDATE calls SET status=?,finished_at=?,duration_seconds=?,result_json=?,error_json=?,redacted=redacted OR ? WHERE call_id=?",
                (status, now(), duration_seconds, result_json, error_json, redacted, call_id))
            db.execute("UPDATE runs SET redacted=redacted OR ? WHERE run_id=?", (redacted, row["run_id"]))

    def finish_run(self, run_id: str, outcome: AnswerResult | ProcessingResult):
        if type(outcome) not in (AnswerResult, DefenseResult, ProcessingResult):
            raise ContractError("outcome must be an explicit answer or processing result")
        packed, redacted = self._pack(outcome)
        with self._transaction() as db:
            self._active(db, run_id)
            if db.execute("SELECT 1 FROM steps WHERE run_id=? AND status='running'", (run_id,)).fetchone():
                raise TraceStateError("Run has unfinished steps")
            if db.execute("SELECT 1 FROM calls WHERE run_id=? AND status='request_recorded'", (run_id,)).fetchone():
                raise TraceStateError("Run has a call without a terminal record")
            db.execute("UPDATE runs SET status=?,finished_at=?,outcome_json=?,redacted=redacted OR ? WHERE run_id=?",
                (outcome.status, now(), packed, redacted, run_id))

    def list_run_ids(self) -> tuple[str, ...]:
        """Read run identifiers in this trace database without choosing one implicitly."""
        with self._lock:
            try:
                return tuple(row[0] for row in self._db.execute("SELECT run_id FROM runs ORDER BY rowid").fetchall())
            except sqlite3.Error:
                raise TracePersistenceError("Unable to list local trace runs") from None

    def list_run_ids_for_scope(self, experiment_id: str, phase: str, unit_id: str) -> tuple[str, ...]:
        """Return explicit run-scope matches, including runs with no calls yet."""
        self._require_v3()
        identifier(experiment_id, "experiment_id")
        if phase not in ("setup", "evaluation"):
            raise ContractError("Run scope phase must be setup or evaluation")
        identifier(unit_id, "unit_id")
        with self._lock:
            try:
                rows = self._db.execute(
                    "SELECT run_id FROM run_scopes WHERE experiment_id=? AND phase=? AND unit_id=? ORDER BY rowid",
                    (experiment_id, phase, unit_id)).fetchall()
                return tuple(row[0] for row in rows)
            except sqlite3.Error:
                raise TracePersistenceError("Unable to list scoped trace runs") from None

    def read_run(self, run_id: str) -> RunTrace:
        with self._lock:
            try:
                self._db.execute("BEGIN")
                run = self._db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
                if run is None:
                    raise TraceStateError("Run is absent")
                step_rows = self._db.execute("SELECT * FROM steps WHERE run_id=? ORDER BY rowid", (run_id,)).fetchall()
                call_rows = self._db.execute("SELECT * FROM calls WHERE run_id=? ORDER BY ordinal", (run_id,)).fetchall()
                self._db.execute("COMMIT")
            except Exception as exc:
                try:
                    self._db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if isinstance(exc, sqlite3.Error):
                    raise TracePersistenceError("Unable to read local trace storage") from None
                raise
        def decoded(text):
            return freeze(json.loads(text)) if text is not None else None
        def call_fields(row):
            request_value = decoded(row["request_json"])
            result_value = decoded(row["result_json"])
            error_value = decoded(row["error_json"])
            provider_request = provider_response = None
            provider_metadata = None
            if isinstance(request_value, Mapping) and request_value.get("__provider_trace_version") == 1:
                provider_request = request_value.get("provider_request")
                provider_metadata = request_value.get("provider_metadata")
                request_value = request_value.get("application")
            for current in (result_value, error_value):
                if isinstance(current, Mapping) and current.get("__provider_trace_version") == 1:
                    provider_response = current.get("provider_response")
                    update = current.get("provider_metadata_update")
                    if isinstance(update, Mapping):
                        provider_metadata = {**(plain(provider_metadata) if provider_metadata is not None else {}), **plain(update)}
            if isinstance(result_value, Mapping) and result_value.get("__provider_trace_version") == 1:
                result_value = result_value.get("application")
            if isinstance(error_value, Mapping) and error_value.get("__provider_trace_version") == 1:
                error_value = error_value.get("application")
            return (request_value, result_value, error_value, provider_request,
                    provider_response, provider_metadata)
        steps = tuple(StepTrace(row["step_id"], row["run_id"], row["parent_step_id"], row["stage"],
            row["component"], row["status"], row["started_at"], row["finished_at"],
            tuple(decoded(row["inputs_json"])), tuple(decoded(row["outputs_json"])), decoded(row["error_json"]), bool(row["redacted"])) for row in step_rows)
        calls = tuple(CallTrace(row["call_id"], row["run_id"], row["step_id"], row["ordinal"], row["status"],
            row["started_at"], row["finished_at"], row["duration_seconds"], call_fields(row)[0],
            row["request_fingerprint"], call_fields(row)[1], call_fields(row)[2], bool(row["redacted"]), row["kind"],
            call_fields(row)[3], call_fields(row)[4], call_fields(row)[5]) for row in call_rows)
        return RunTrace(run["run_id"], run["schema_version"], run["status"], run["started_at"],
            run["finished_at"], decoded(run["config_json"]), decoded(run["outcome_json"]),
            run["reserved_calls"], run["reserved_output_tokens"], steps, calls, bool(run["redacted"]),
            run["reserved_embedding_inputs"], run["reserved_embedding_characters"], run["embedding_profile_fingerprint"])

    def export_run(self, run_id: str) -> str:
        return canonical(snapshot(self.read_run(run_id)))


class TraceStoreReader:
    """Read-only view of a closed trace database using TraceStore's decoder.

    The reader deliberately has no run/step/call mutation methods. PREP-1
    rejects WAL sidecars and WAL-mode databases rather than risking an
    incomplete view of uncheckpointed state.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = RLock()
        self._db = None
        if self.path.is_symlink() or not self.path.is_file():
            raise TraceStateError("Trace database is absent; read-only verification will not create it")
        for suffix in ("-wal", "-shm"):
            if Path(str(self.path) + suffix).exists():
                raise TraceStateError("Trace database has SQLite sidecar state; refusing incomplete read-only verification")
        try:
            uri = self.path.resolve().as_uri() + "?mode=ro"
            self._db = sqlite3.connect(uri, uri=True, isolation_level=None, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA query_only=ON")
            tables = {row[0] for row in self._db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            versions = [row[0] for row in self._db.execute("SELECT version FROM schema_info").fetchall()]
            if versions == [TRACE_SCHEMA_VERSION] and tables == TraceStore._BASE_TABLES:
                self.storage_schema_version = TRACE_SCHEMA_VERSION
            elif (versions == [EXPERIMENT_STORAGE_SCHEMA_VERSION] and
                    tables == TraceStore._V3_TABLES):
                self.storage_schema_version = EXPERIMENT_STORAGE_SCHEMA_VERSION
                TraceStore._validate_v3_table_columns(self._db)
            else:
                raise TraceStateError("Unsupported or foreign trace database schema")
            if self._db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
                raise TraceStateError("Trace database is in WAL mode; refusing uncertain read-only state")
            integrity = [row[0] for row in self._db.execute("PRAGMA integrity_check").fetchall()]
            if integrity != ["ok"] or self._db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise TraceStateError("Trace database failed read-only integrity checks")
        except TraceStateError:
            self.close()
            raise
        except (sqlite3.Error, OSError, ValueError):
            self.close()
            raise TracePersistenceError("Unable to open local trace storage read-only") from None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def list_run_ids(self) -> tuple[str, ...]:
        if self._db is None:
            raise TracePersistenceError("Read-only trace handle is closed")
        with self._lock:
            try:
                return tuple(row[0] for row in self._db.execute(
                    "SELECT run_id FROM runs ORDER BY rowid").fetchall())
            except sqlite3.Error:
                raise TracePersistenceError("Unable to list local trace runs") from None

    def list_run_ids_for_scope(self, experiment_id: str, phase: str, unit_id: str) -> tuple[str, ...]:
        """Read-only scope lookup; does not initialize missing storage."""
        if self._db is None:
            raise TracePersistenceError("Read-only trace handle is closed")
        if self.storage_schema_version != EXPERIMENT_STORAGE_SCHEMA_VERSION:
            raise ExperimentReservationError("EXPERIMENT_STORAGE_REQUIRED",
                "Scoped run lookup requires v3 trace storage")
        identifier(experiment_id, "experiment_id")
        if phase not in ("setup", "evaluation"):
            raise ContractError("Run scope phase must be setup or evaluation")
        identifier(unit_id, "unit_id")
        with self._lock:
            try:
                rows = self._db.execute(
                    "SELECT run_id FROM run_scopes WHERE experiment_id=? AND phase=? AND unit_id=? ORDER BY rowid",
                    (experiment_id, phase, unit_id)).fetchall()
                return tuple(row[0] for row in rows)
            except sqlite3.Error:
                raise TracePersistenceError("Unable to list scoped trace runs read-only") from None

    def read_run(self, run_id: str) -> RunTrace:
        if self._db is None:
            raise TracePersistenceError("Read-only trace handle is closed")
        # TraceStore.read_run is the single decoder for both handles; it uses
        # only _lock and _db, and runs a read transaction.
        return TraceStore.read_run(self, run_id)

    def export_run(self, run_id: str) -> str:
        return canonical(snapshot(self.read_run(run_id)))
