"""Content-addressed SQLite snapshots, atomically published and fully checked."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import RLock
import numpy as np

from .embedding_models import EmbeddingProfile
from .models import Chunk, ContractError, ErrorInfo, SourceMetadata, canonical, freeze, identifier, integer, plain, sha256, snapshot

INDEX_SCHEMA_VERSION = 1


class IndexFailure(Exception):
    def __init__(self, code):
        messages = {"INDEX_STORAGE": "Local index storage failed", "INDEX_SCHEMA": "Unsupported or foreign index database",
            "INDEX_INTEGRITY": "Index snapshot failed integrity verification", "INDEX_LIMIT": "Index resource cap exceeded",
            "SNAPSHOT_NOT_FOUND": "Requested corpus snapshot is absent", "INDEX_PROFILE": "Index embedding profile is incompatible",
            "INDEX_CORPUS": "Snapshot does not match the expected corpus content",
            "INDEX_CONFIG": "Index configuration is incompatible",
            "INDEX_UNCHECKPOINTED": "Index database has SQLite sidecar state and cannot be verified read-only"}
        if code not in messages:
            raise ValueError("Unknown index error")
        self.code = code
        super().__init__(messages[code])

    def info(self):
        return ErrorInfo(self.code, str(self))


@dataclass(frozen=True, slots=True)
class IndexConfig:
    max_chunks: int = 2000
    max_dimension: int = 2048
    batch_size: int = 64
    max_matrix_bytes: int = 16777216
    max_workspace_bytes: int = 33554432
    max_index_bytes: int = 67108864
    max_top_k: int = 100
    max_query_characters: int = 8192
    max_serialized_chunk_bytes: int = 1048576

    def __post_init__(self):
        for name, ceiling in (("max_chunks", 10000), ("max_dimension", 4096), ("batch_size", 1024),
            ("max_matrix_bytes", 67108864), ("max_workspace_bytes", 134217728), ("max_index_bytes", 268435456),
            ("max_top_k", 1000), ("max_query_characters", 65536), ("max_serialized_chunk_bytes", 4194304)):
            integer(getattr(self, name), name, 1)
            if getattr(self, name) > ceiling:
                raise ContractError("Index cap exceeds the supported bound")
        if self.max_index_bytes < 16384:
            raise ContractError("Index file cap is too small for SQLite metadata")

    def snapshot(self):
        return {"schema_version": INDEX_SCHEMA_VERSION, "algorithm": "exact-cosine-f64-v1", "dtype": "<f8",
            "numpy_version": np.__version__, **{item.name: getattr(self, item.name) for item in fields(self)}}

    @property
    def fingerprint(self):
        return sha256(canonical(self.snapshot()))

    def shape(self, count, dimension, serialized_bytes=0):
        if type(count) is not int or type(dimension) is not int or count < 1 or dimension < 1:
            raise IndexFailure("INDEX_LIMIT")
        size = count * dimension * 8
        if count > self.max_chunks or dimension > self.max_dimension or size > self.max_matrix_bytes:
            raise IndexFailure("INDEX_LIMIT")
        # Bound matrix + copies/normalized rows and serialized corpus workspace.
        if serialized_bytes + size * 3 > self.max_workspace_bytes:
            raise IndexFailure("INDEX_LIMIT")


def corpus_metadata(chunks):
    chunks = tuple(chunks)
    fingerprints = {chunk.chunking_fingerprint for chunk in chunks}
    return {"corpus_fingerprint": sha256(canonical([plain(snapshot(chunk)) for chunk in chunks])),
            "chunking_fingerprints": ([None] if None in fingerprints else []) + sorted(value for value in fingerprints if value is not None),
            "count": len(chunks)}


def _restore_chunk(value):
    allowed = {"document_id", "source_id", "document_version", "document_content_hash", "text", "start", "end",
               "page", "metadata", "chunking_fingerprint", "content_hash", "chunk_id", "text_trust"}
    if type(value) is not dict or set(value) != allowed:
        raise IndexFailure("INDEX_INTEGRITY")
    fields_in = {key: value[key] for key in ("document_id", "source_id", "document_version", "document_content_hash",
        "text", "start", "end", "page", "chunking_fingerprint")}
    chunk = Chunk(**fields_in, metadata=SourceMetadata(**value["metadata"]))
    if plain(snapshot(chunk)) != value:
        raise IndexFailure("INDEX_INTEGRITY")
    return chunk


@dataclass(frozen=True, slots=True)
class LoadedSnapshot:
    snapshot_id: str
    corpus_id: str
    chunks: tuple[Chunk, ...]
    matrix: object
    manifest: object

    def __post_init__(self):
        object.__setattr__(self, "chunks", tuple(self.chunks))
        object.__setattr__(self, "manifest", freeze(self.manifest))


def _load_snapshot(db, config: IndexConfig, corpus_id, snapshot_id, expected_profile):
    """Shared snapshot decoder/integrity checks for writer and read-only handles."""
    row = db.execute("SELECT * FROM snapshots WHERE corpus_id=? AND snapshot_id=? AND status='ready'",
                     (corpus_id, snapshot_id)).fetchone()
    if row is None:
        raise IndexFailure("SNAPSHOT_NOT_FOUND")
    try:
        manifest = json.loads(row["manifest_json"])
        if manifest["index_config"] != config.snapshot():
            raise IndexFailure("INDEX_CONFIG")
        profile = EmbeddingProfile(**manifest["embedding_profile"])
        if profile.fingerprint != manifest["embedding_profile_fingerprint"] or (expected_profile is not None and profile != expected_profile):
            raise IndexFailure("INDEX_PROFILE")
        if "snapshot-" + sha256(canonical(manifest)) != snapshot_id or manifest["corpus_id"] != corpus_id or manifest["schema_version"] != INDEX_SCHEMA_VERSION:
            raise IndexFailure("INDEX_INTEGRITY")
        count, dimension = manifest["count"], profile.dimension
        sizes = db.execute("SELECT count(*),sum(length(vector)),sum(length(CAST(chunk_json AS BLOB))),max(length(CAST(chunk_json AS BLOB))),min(length(vector)),max(length(vector)) FROM chunk_vectors WHERE snapshot_id=?", (snapshot_id,)).fetchone()
        config.shape(count, dimension, sizes[2] or 0)
        if sizes[0] != count or sizes[1] != count * dimension * 8 or sizes[3] > config.max_serialized_chunk_bytes or sizes[4] != dimension * 8 or sizes[5] != dimension * 8:
            raise IndexFailure("INDEX_INTEGRITY")
        matrix = np.empty((count, dimension), dtype=np.float64)
        chunks = []
        for ordinal, item in enumerate(db.execute("SELECT * FROM chunk_vectors WHERE snapshot_id=? ORDER BY ordinal", (snapshot_id,))):
            chunk = _restore_chunk(json.loads(item["chunk_json"]))
            if item["ordinal"] != ordinal or item["chunk_id"] != chunk.chunk_id:
                raise IndexFailure("INDEX_INTEGRITY")
            vector = np.frombuffer(item["vector"], dtype="<f8")
            if not np.all(np.isfinite(vector)) or np.any(np.abs(vector) > 1.0 + 1e-12) or abs(float(np.dot(vector, vector)) - 1.0) > 1e-12:
                raise IndexFailure("INDEX_INTEGRITY")
            matrix[ordinal] = vector
            chunks.append(chunk)
        if [chunk.chunk_id for chunk in chunks] != sorted(chunk.chunk_id for chunk in chunks):
            raise IndexFailure("INDEX_INTEGRITY")
        metadata = corpus_metadata(chunks)
        if metadata["corpus_fingerprint"] != manifest["corpus_fingerprint"] or metadata["chunking_fingerprints"] != manifest["chunking_fingerprints"] or hashlib.sha256(matrix.astype("<f8", copy=False).tobytes()).hexdigest() != manifest["vector_fingerprint"]:
            raise IndexFailure("INDEX_INTEGRITY")
        matrix.flags.writeable = False
        return LoadedSnapshot(snapshot_id, corpus_id, tuple(chunks), matrix, manifest)
    except (ContractError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise IndexFailure("INDEX_INTEGRITY") from None


def _readonly_sqlite(path: Path, *, max_bytes: int, expected_tables: set[str], version_table: str,
                     expected_version: int):
    if path.is_symlink() or not path.is_file():
        raise IndexFailure("INDEX_STORAGE")
    db = None
    try:
        if path.stat().st_size > max_bytes:
            raise IndexFailure("INDEX_LIMIT")
        # Do not risk a reader that could miss uncheckpointed frames or mutate
        # shared-memory state. PREP-1 accepts closed, rollback-journal DBs only.
        for suffix in ("-wal", "-shm"):
            if Path(str(path) + suffix).exists():
                raise IndexFailure("INDEX_UNCHECKPOINTED")
        uri = path.resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables != expected_tables:
            raise IndexFailure("INDEX_SCHEMA")
        versions = [row[0] for row in db.execute(f"SELECT version FROM {version_table}")]
        if versions != [expected_version]:
            raise IndexFailure("INDEX_SCHEMA")
        if db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
            raise IndexFailure("INDEX_UNCHECKPOINTED")
        integrity = [row[0] for row in db.execute("PRAGMA integrity_check").fetchall()]
        if integrity != ["ok"] or db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise IndexFailure("INDEX_INTEGRITY")
        return db
    except IndexFailure:
        if db is not None:
            db.close()
        raise
    except (sqlite3.Error, OSError, ValueError):
        if db is not None:
            db.close()
        raise IndexFailure("INDEX_STORAGE") from None


class SQLiteIndexReader:
    """Restricted read-only view; it exposes no snapshot publishing API."""

    def __init__(self, path: str | Path, config: IndexConfig = IndexConfig()):
        if type(config) is not IndexConfig:
            raise ContractError("Index reader requires explicit IndexConfig")
        self.path = Path(path)
        self.config = config
        self._db = _readonly_sqlite(self.path, max_bytes=config.max_index_bytes,
            expected_tables={"index_schema_info", "snapshots", "chunk_vectors", "active_snapshots"},
            version_table="index_schema_info", expected_version=INDEX_SCHEMA_VERSION)

    def __enter__(self): return self
    def __exit__(self, *args): self.close()

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None

    def load(self, corpus_id, snapshot_id, expected_profile):
        identifier(corpus_id, "corpus_id")
        identifier(snapshot_id, "snapshot_id")
        if type(expected_profile) is not EmbeddingProfile:
            raise ContractError("Loading requires an expected embedding profile")
        if self._db is None:
            raise IndexFailure("INDEX_STORAGE")
        try:
            self._db.execute("BEGIN")
            loaded = _load_snapshot(self._db, self.config, corpus_id, snapshot_id, expected_profile)
            self._db.execute("COMMIT")
            return loaded
        except Exception as exc:
            try:
                self._db.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            if isinstance(exc, sqlite3.Error):
                raise IndexFailure("INDEX_STORAGE") from None
            raise


class SQLiteIndex:
    def __init__(self, path: str | Path, config: IndexConfig = IndexConfig()):
        if type(config) is not IndexConfig:
            raise ContractError("Index requires explicit IndexConfig")
        self.path, self.config, self._lock = Path(path), config, RLock()
        self._db = None
        try:
            if self.path.exists() and self.path.stat().st_size > config.max_index_bytes:
                raise IndexFailure("INDEX_LIMIT")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(self.path), isolation_level=None, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            existing = {row[0] for row in self._db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if existing:
                if existing != {"index_schema_info", "snapshots", "chunk_vectors", "active_snapshots"}:
                    raise IndexFailure("INDEX_SCHEMA")
                if [row[0] for row in self._db.execute("SELECT version FROM index_schema_info")] != [INDEX_SCHEMA_VERSION]:
                    raise IndexFailure("INDEX_SCHEMA")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA synchronous=FULL")
            page_size = self._db.execute("PRAGMA page_size").fetchone()[0]
            self._db.execute(f"PRAGMA max_page_count={config.max_index_bytes // page_size}")
            if not existing:
                with self._transaction(write=True) as db:
                    for statement in (
                        "CREATE TABLE index_schema_info(version INTEGER NOT NULL)",
                        "CREATE TABLE snapshots(snapshot_id TEXT PRIMARY KEY, corpus_id TEXT NOT NULL, status TEXT NOT NULL CHECK(status='ready'), manifest_json TEXT NOT NULL)",
                        "CREATE TABLE chunk_vectors(snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id), ordinal INTEGER NOT NULL, chunk_id TEXT NOT NULL, chunk_json TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(snapshot_id,ordinal), UNIQUE(snapshot_id,chunk_id))",
                        "CREATE TABLE active_snapshots(corpus_id TEXT PRIMARY KEY, snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id))"):
                        db.execute(statement)
                    db.execute("INSERT INTO index_schema_info VALUES (?)", (INDEX_SCHEMA_VERSION,))
            # On reopen validate every published snapshot; no silent mismatched reuse.
            with self._transaction() as db:
                for row in db.execute("SELECT snapshot_id,corpus_id FROM snapshots").fetchall():
                    self._load(db, row["corpus_id"], row["snapshot_id"], None)
                invalid = db.execute("SELECT 1 FROM active_snapshots a LEFT JOIN snapshots s ON a.snapshot_id=s.snapshot_id WHERE s.snapshot_id IS NULL OR a.corpus_id!=s.corpus_id").fetchone()
                if invalid:
                    raise IndexFailure("INDEX_INTEGRITY")
        except (sqlite3.Error, OSError):
            if self._db is not None:
                self._db.close()
            raise IndexFailure("INDEX_STORAGE") from None
        except Exception:
            if self._db is not None:
                self._db.close()
            raise

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
    def close(self):
        with self._lock:
            self._db.close()

    @contextmanager
    def _transaction(self, write=False):
        with self._lock:
            try:
                self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield self._db
                self._db.execute("COMMIT")
            except Exception as error:
                try: self._db.execute("ROLLBACK")
                except sqlite3.Error: pass
                if isinstance(error, (sqlite3.Error, OSError)):
                    raise IndexFailure("INDEX_STORAGE") from None
                raise

    def active_snapshot(self, corpus_id):
        identifier(corpus_id, "corpus_id")
        with self._transaction() as db:
            row = db.execute("SELECT snapshot_id FROM active_snapshots WHERE corpus_id=?", (corpus_id,)).fetchone()
            if row is None:
                raise IndexFailure("SNAPSHOT_NOT_FOUND")
            return row[0]

    def _load(self, db, corpus_id, snapshot_id, expected_profile):
        return _load_snapshot(db, self.config, corpus_id, snapshot_id, expected_profile)

    def load(self, corpus_id, snapshot_id, expected_profile):
        identifier(corpus_id, "corpus_id")
        identifier(snapshot_id, "snapshot_id")
        if type(expected_profile) is not EmbeddingProfile:
            raise ContractError("Loading requires an expected embedding profile")
        with self._transaction() as db:
            return self._load(db, corpus_id, snapshot_id, expected_profile)

    def publish(self, corpus_id, chunks, matrix, profile):
        identifier(corpus_id, "corpus_id")
        chunks = tuple(chunks)
        texts = tuple(canonical(snapshot(chunk)) for chunk in chunks)
        self.config.shape(len(chunks), profile.dimension, sum(len(text.encode()) for text in texts))
        if matrix.shape != (len(chunks), profile.dimension) or any(len(text.encode()) > self.config.max_serialized_chunk_bytes for text in texts):
            raise IndexFailure("INDEX_LIMIT")
        vector_bytes = np.asarray(matrix, dtype="<f8").tobytes(order="C")
        manifest = {"schema_version": INDEX_SCHEMA_VERSION, "corpus_id": corpus_id,
            **corpus_metadata(chunks), "embedding_profile": plain(profile.snapshot()),
            "embedding_profile_fingerprint": profile.fingerprint, "index_config": self.config.snapshot(),
            "vector_fingerprint": hashlib.sha256(vector_bytes).hexdigest()}
        snapshot_id = "snapshot-" + sha256(canonical(manifest))
        with self._transaction(write=True) as db:
            exists = db.execute("SELECT 1 FROM snapshots WHERE snapshot_id=?", (snapshot_id,)).fetchone()
            if not exists:
                db.execute("INSERT INTO snapshots VALUES (?,?,?,?)", (snapshot_id, corpus_id, "ready", canonical(manifest)))
                width = profile.dimension * 8
                for ordinal, (chunk, text) in enumerate(zip(chunks, texts)):
                    db.execute("INSERT INTO chunk_vectors VALUES (?,?,?,?,?)", (snapshot_id, ordinal, chunk.chunk_id,
                        text, vector_bytes[ordinal * width:(ordinal + 1) * width]))
            self._load(db, corpus_id, snapshot_id, profile)
            db.execute("INSERT INTO active_snapshots VALUES (?,?) ON CONFLICT(corpus_id) DO UPDATE SET snapshot_id=excluded.snapshot_id", (corpus_id, snapshot_id))
        return snapshot_id
