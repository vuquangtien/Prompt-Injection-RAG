"""Small PREP-3 value contracts and immutable lifecycle file helpers."""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from ..models import canonical, sha256
from .contracts import EvaluationError

BOUND_EXPERIMENT_VERSION = 3
RESOLVED_PLAN_VERSION = 1


@dataclass(frozen=True, slots=True)
class ResolvedPlan:
    """Validated immutable plan wrapper; plan_hash is excluded from payload."""
    payload: Mapping[str, Any]
    plan_hash: str

    @classmethod
    def create(cls, fields: Mapping[str, Any]) -> "ResolvedPlan":
        payload = dict(fields)
        payload["schema_version"] = RESOLVED_PLAN_VERSION
        digest = sha256(canonical(payload))
        payload["plan_hash"] = digest
        return cls(payload, digest)

    @classmethod
    def from_dict(cls, value: Any) -> "ResolvedPlan":
        if type(value) is not dict or value.get("schema_version") != RESOLVED_PLAN_VERSION:
            raise EvaluationError("PLAN_SCHEMA", "Resolved plan schema is invalid")
        if type(value.get("plan_hash")) is not str:
            raise EvaluationError("PLAN_SCHEMA", "Resolved plan hash is missing")
        fields = dict(value)
        expected = fields.pop("plan_hash")
        digest = sha256(canonical(fields))
        if digest != expected:
            raise EvaluationError("PLAN_HASH", "Resolved plan hash does not match its content")
        return cls(dict(value), digest)

    def bytes(self) -> bytes:
        return (json.dumps(dict(self.payload), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


class ExperimentDriverLock:
    """Nonblocking local process lock; kernel releases it after process exit."""

    def __init__(self, experiment_dir: str | Path):
        self.path = Path(experiment_dir) / ".driver.lock"
        self.fd: int | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self.fd)
            self.fd = None
            raise EvaluationError("EXPERIMENT_DRIVER_BUSY", "Another process is driving this experiment") from None
        return self

    def __exit__(self, *_args):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None


def atomic_create_immutable(path: str | Path, payload: bytes) -> bool:
    """Durably publish bytes with create-if-absent semantics; never overwrite."""
    destination = Path(path)
    if not destination.parent.is_dir() or destination.parent.is_symlink():
        raise EvaluationError("IMMUTABLE_PUBLISH_DIRECTORY", "Immutable artifact directory is absent or unsafe")
    fd, temp_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".partial",
                                     dir=destination.parent)
    temp = Path(temp_name)
    published = False
    try:
        try:
            # mkstemp's descriptor remains owned by this function.  The file
            # object borrows it so even fdopen initialization failures pass
            # through one explicit close below.
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            os.close(fd)
        try:
            os.link(temp, destination, follow_symlinks=False)
            published = True
        except FileExistsError:
            existing = destination.read_bytes()
            if existing != payload:
                raise EvaluationError("IMMUTABLE_ARTIFACT_CONFLICT", "An immutable artifact already exists with different content") from None
            return False
        dir_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        return True
    except EvaluationError:
        raise
    except OSError:
        # If publication occurred but directory durability is uncertain, leave
        # the final entry intact for explicit verification on resume.
        raise EvaluationError("IMMUTABLE_PUBLISH_UNCERTAIN", "Immutable artifact publication durability is uncertain") from None
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            if not published:
                pass
        if published:
            try:
                dir_fd = os.open(destination.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass


def load_plan(path: str | Path) -> ResolvedPlan:
    try:
        raw = Path(path).read_bytes()
        value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_unique_pairs,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite")))
        plan = ResolvedPlan.from_dict(value)
        if raw != plan.bytes():
            raise EvaluationError("PLAN_CANONICAL", "Resolved plan is not in canonical encoding")
        return plan
    except EvaluationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, RecursionError):
        raise EvaluationError("PLAN_CORRUPT", "Resolved plan is absent or malformed") from None


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result

