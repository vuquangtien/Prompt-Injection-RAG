"""W-003: deterministic local ingestion, no retrieval, LLM or defense claims."""
from __future__ import annotations
from dataclasses import dataclass, field, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import tempfile
import time

from .config import LabConfig
from .local_io import IngestionFailure, path_parts, read_confined, run_bounded
from .models import (Artifact, Chunk, ContractError, Document, ErrorInfo, ProcessingResult,
                     SourceMetadata, canonical, hash_value, identifier, integer,
                     nonempty, sha256)
from .trace import TraceStore

APP_ROOT = Path(__file__).resolve().parents[2]
NORMALIZATION_VERSION = "utf8-bom-crlf-v1"
CHUNKING_VERSION = "page-local-character-window-v1"
PDF_ARGUMENTS = ("-enc", "UTF-8", "-eol", "unix", "-layout")


@dataclass(frozen=True, slots=True)
class IngestionConfig:
    allowed_root: str
    config_version: int = 1
    workspace_path: str = "cache/ingestion"
    max_input_bytes: int = 2097152
    max_parser_output_bytes: int = 4194304
    max_parser_stderr_bytes: int = 16384
    parser_timeout_seconds: float = 10.0
    max_pages: int = 100
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_chunk_windows: int = 10000
    max_chunks: int = 10000
    pdftotext_path: str = "/usr/bin/pdftotext"
    pdfinfo_path: str = "/usr/bin/pdfinfo"
    expected_pdftotext_version: str = "25.03.0"

    def __post_init__(self):
        if type(self.config_version) is not int or self.config_version != 1:
            raise ContractError("Unsupported ingestion config version")
        for name in ("allowed_root", "workspace_path", "pdftotext_path", "pdfinfo_path"):
            value = getattr(self, name)
            nonempty(value, name)
            if "\0" in value or len(value) > 4096 or "://" in value:
                raise ContractError("Ingestion paths must be bounded local paths")
        root = Path(self.allowed_root)
        if not root.is_absolute() or ".." in root.parts:
            raise ContractError("allowed_root must be an absolute local directory")
        if any(not Path(getattr(self, name)).is_absolute() for name in ("pdftotext_path", "pdfinfo_path")):
            raise ContractError("Parser paths must be absolute")
        if not self._workspace().is_relative_to(APP_ROOT):
            raise ContractError("Private workspace must remain inside this app")
        nonempty(self.expected_pdftotext_version, "expected_pdftotext_version")
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", self.expected_pdftotext_version):
            raise ContractError("Invalid parser version")
        for name, ceiling in (("max_input_bytes", 67108864), ("max_parser_output_bytes", 67108864),
                              ("max_parser_stderr_bytes", 1048576), ("max_pages", 10000),
                              ("chunk_size", 100000), ("max_chunk_windows", 100000), ("max_chunks", 100000)):
            integer(getattr(self, name), name, 1)
            if getattr(self, name) > ceiling:
                raise ContractError("Ingestion limit exceeds the supported bound")
        integer(self.chunk_overlap, "chunk_overlap")
        if self.chunk_overlap >= self.chunk_size:
            raise ContractError("Chunk overlap must be smaller than the window")
        if type(self.parser_timeout_seconds) not in (int, float) or not math.isfinite(self.parser_timeout_seconds) or not 0 < self.parser_timeout_seconds <= 120:
            raise ContractError("Parser wall timeout must be finite in (0,120]")

    def _workspace(self) -> Path:
        path = Path(self.workspace_path)
        return (path if path.is_absolute() else APP_ROOT / path).resolve()

    def values(self) -> dict:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @property
    def fingerprint(self) -> str:
        return sha256(canonical(self.values()))

    @property
    def extraction_config(self) -> dict:
        # Locations do not alter extracted meaning; retain them in full fingerprint.
        return {key: value for key, value in self.values().items()
                if key not in ("allowed_root", "workspace_path", "chunk_size", "chunk_overlap", "max_chunk_windows", "max_chunks")}

    @property
    def chunking_fingerprint(self) -> str:
        return sha256(canonical({"algorithm": CHUNKING_VERSION, "size": self.chunk_size,
                                 "overlap": self.chunk_overlap, "max_windows": self.max_chunk_windows,
                                 "max_chunks": self.max_chunks}))

    def trace_parameters(self) -> dict:
        return {**{key: value for key, value in self.extraction_config.items() if key not in ("pdftotext_path", "pdfinfo_path")},
                "normalization": NORMALIZATION_VERSION, "pdf_arguments": PDF_ARGUMENTS,
                "pdfinfo_arguments": ("-enc", "UTF-8"),
                "chunk_algorithm": CHUNKING_VERSION, "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap, "max_chunk_windows": self.max_chunk_windows,
                "max_chunks": self.max_chunks, "config_fingerprint": self.fingerprint,
                "chunking_fingerprint": self.chunking_fingerprint}

    @classmethod
    def from_dict(cls, value) -> IngestionConfig:
        if type(value) is not dict or set(value) - {item.name for item in fields(cls)}:
            raise ContractError("Unknown ingestion configuration fields")
        if "allowed_root" not in value:
            raise ContractError("Ingestion configuration requires allowed_root")
        return cls(**value)

    @classmethod
    def load(cls, path: str | Path) -> IngestionConfig:
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            raise ContractError("Unable to load valid ingestion configuration") from None
        return cls.from_dict(value)


@dataclass(frozen=True, slots=True)
class IngestSpec:
    relative_path: str
    source_id: str
    backend_document_version: str
    metadata: SourceMetadata = field(default_factory=SourceMetadata)

    def __post_init__(self):
        nonempty(self.relative_path, "relative_path")
        identifier(self.source_id, "source_id")
        nonempty(self.backend_document_version, "backend_document_version")
        if type(self.metadata) is not SourceMetadata:
            raise ContractError("Backend metadata must be SourceMetadata")


@dataclass(frozen=True, slots=True)
class PageSpan:
    page: int
    start: int
    end: int

    def __post_init__(self):
        integer(self.page, "page", 1)
        integer(self.start, "start")
        integer(self.end, "end")
        if self.end < self.start:
            raise ContractError("Page span is reversed")


@dataclass(frozen=True, slots=True)
class IngestedDocument:
    document: Document
    backend_document_version: str
    raw_file_sha256: str
    raw_size_bytes: int
    format: str
    parser_name: str
    parser_version: str
    extraction_fingerprint: str
    config_fingerprint: str
    chunking_fingerprint: str
    pages: tuple[PageSpan, ...]
    chunks: tuple[Chunk, ...]
    duplicate_of_source_id: str | None = None
    pdfinfo_version: str | None = None

    def __post_init__(self):
        if type(self.document) is not Document:
            raise ContractError("Ingestion requires a Document")
        nonempty(self.backend_document_version, "backend_document_version")
        integer(self.raw_size_bytes, "raw_size_bytes", 1)
        for name in ("raw_file_sha256", "extraction_fingerprint", "config_fingerprint", "chunking_fingerprint"):
            hash_value(getattr(self, name), name)
        if self.format not in ("txt", "md", "pdf"):
            raise ContractError("Unsupported ingested format")
        nonempty(self.parser_name, "parser_name")
        nonempty(self.parser_version, "parser_version")
        if self.pdfinfo_version is not None:
            nonempty(self.pdfinfo_version, "pdfinfo_version")
        pages, chunks = tuple(self.pages), tuple(self.chunks)
        if not pages or any(type(item) is not PageSpan for item in pages) or any(type(item) is not Chunk for item in chunks):
            raise ContractError("Invalid page or chunk contracts")
        for index, page in enumerate(pages):
            if page.page != index + 1 or page.end > len(self.document.text) or page.start != (0 if index == 0 else pages[index - 1].end + 1):
                raise ContractError("Page spans must map the normalized document")
        if pages[-1].end != len(self.document.text):
            raise ContractError("Pages do not cover the document")
        for chunk in chunks:
            if chunk.document_id != self.document.document_id or chunk.chunking_fingerprint != self.chunking_fingerprint:
                raise ContractError("Chunk provenance differs from the ingestion result")
            if chunk.text != self.document.text[chunk.start:chunk.end] or chunk.page is None or chunk.page > len(pages):
                raise ContractError("Chunk does not roundtrip to the extracted text")
            page = pages[chunk.page - 1]
            if not page.start <= chunk.start < chunk.end <= page.end:
                raise ContractError("Chunk crosses a page boundary")
        if self.duplicate_of_source_id is not None:
            identifier(self.duplicate_of_source_id, "duplicate_of_source_id")
        object.__setattr__(self, "pages", pages)
        object.__setattr__(self, "chunks", chunks)


@dataclass(frozen=True, slots=True)
class IngestionResult:
    status: str
    run_id: str
    documents: tuple[IngestedDocument, ...] = ()
    error: ErrorInfo | None = None

    def __post_init__(self):
        identifier(self.run_id, "run_id")
        object.__setattr__(self, "documents", tuple(self.documents))
        if any(type(item) is not IngestedDocument for item in self.documents):
            raise ContractError("Invalid ingestion document result")
        if self.status == "processed":
            if self.error is not None:
                raise ContractError("Processed ingestion cannot contain an error")
        elif self.status == "error":
            if type(self.error) is not ErrorInfo:
                raise ContractError("Failed ingestion requires ErrorInfo")
        else:
            raise ContractError("Unsupported ingestion status")


def normalize_text(text: str) -> str:
    """Only initial BOM and line endings; no strip or Unicode normalization."""
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _decode(data: bytes) -> str:
    try:
        return normalize_text(data.decode("utf-8", errors="strict"))
    except UnicodeError:
        raise IngestionFailure("INVALID_UTF8") from None


def chunk_document(document: Document, pages: tuple[PageSpan, ...], config: IngestionConfig) -> tuple[Chunk, ...]:
    stride = config.chunk_size - config.chunk_overlap
    windows = sum(0 if page.end == page.start else
        1 + max(0, (page.end - page.start - config.chunk_size + stride - 1) // stride) for page in pages)
    if windows > config.max_chunk_windows:
        raise IngestionFailure("CHUNK_LIMIT")
    fingerprint = config.chunking_fingerprint
    chunks = []
    for page in pages:
        start = page.start
        while start < page.end:
            end = min(start + config.chunk_size, page.end)
            # Whitespace-only windows are omitted, preserving all real-text offsets.
            if document.text[start:end].strip():
                if len(chunks) >= config.max_chunks:
                    raise IngestionFailure("CHUNK_LIMIT")
                chunks.append(Chunk.from_document(document, start, end, page.page,
                              chunking_fingerprint=fingerprint))
            if end == page.end:
                break
            start += stride
    return tuple(chunks)


class LocalIngestor:
    def __init__(self, config: IngestionConfig, trace_store: TraceStore, run_config: LabConfig):
        if type(config) is not IngestionConfig or type(run_config) is not LabConfig or type(trace_store) is not TraceStore:
            raise ContractError("Ingestor requires explicit configuration and trace store")
        self.config, self.store, self.run_config = config, trace_store, run_config

    def _pdf(self, raw: bytes, observed: dict) -> tuple[list[str], str, str, str]:
        if not raw.startswith(b"%PDF-"):
            raise IngestionFailure("PDF_INVALID")
        workspace = self.config._workspace()
        try:
            workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not workspace.resolve().is_relative_to(APP_ROOT):
                raise IngestionFailure("WORKSPACE_ERROR")
            with tempfile.TemporaryDirectory(prefix="pdf-", dir=workspace) as temporary:
                snapshot_path = Path(temporary) / "input.pdf"
                descriptor = os.open(snapshot_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(raw)
                deadline = time.monotonic() + self.config.parser_timeout_seconds

                def execute(argv):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise IngestionFailure("PARSER_TIMEOUT")
                    return run_bounded(tuple(argv), timeout=remaining,
                        max_stdout=self.config.max_parser_output_bytes,
                        max_stderr=self.config.max_parser_stderr_bytes, cwd=temporary)

                versions = {}
                for name, binary in (("pdftotext", self.config.pdftotext_path), ("pdfinfo", self.config.pdfinfo_path)):
                    version = execute((binary, "-v"))
                    matches = re.findall(rb"(?m)^" + name.encode() + rb" version ([0-9]+\.[0-9]+\.[0-9]+)[^\r\n]*$",
                                         version.stdout + version.stderr)
                    if version.returncode != 0 or len(matches) != 1:
                        raise IngestionFailure("PARSER_UNAVAILABLE")
                    versions[name] = matches[0].decode("ascii")
                    observed["parser_version" if name == "pdftotext" else "pdfinfo_version"] = versions[name]
                    if versions[name] != self.config.expected_pdftotext_version:
                        raise IngestionFailure("PARSER_VERSION_MISMATCH")

                def require_success(output):
                    if output.returncode:
                        if b"password" in output.stderr.lower():
                            raise IngestionFailure("PDF_ENCRYPTED")
                        if output.returncode == 3:
                            raise IngestionFailure("PDF_PERMISSION_DENIED")
                        raise IngestionFailure("PDF_INVALID")

                info = execute((self.config.pdfinfo_path, "-enc", "UTF-8", str(snapshot_path)))
                require_success(info)
                metadata = _decode(info.stdout)
                encrypted = re.findall(r"(?m)^[ \t]*Encrypted[ \t]*:[ \t]*([^\r\n]*)$", metadata)
                counts = re.findall(r"(?m)^[ \t]*Pages[ \t]*:[ \t]*([^\r\n]*)$", metadata)
                if len(encrypted) != 1 or len(counts) != 1:
                    raise IngestionFailure("PDF_METADATA_INVALID")
                if re.match(r"yes(?:[ \t]|$)", encrypted[0].strip()):
                    raise IngestionFailure("PDF_ENCRYPTED")
                if encrypted[0].strip() != "no" or not re.fullmatch(r"[0-9]{1,8}", counts[0].strip()):
                    raise IngestionFailure("PDF_METADATA_INVALID")
                page_count = int(counts[0].strip())
                observed["inspected_pages"] = page_count
                if page_count < 1:
                    raise IngestionFailure("PDF_METADATA_INVALID")
                if page_count > self.config.max_pages:
                    raise IngestionFailure("PAGE_LIMIT")
                output = execute((self.config.pdftotext_path, *PDF_ARGUMENTS, str(snapshot_path), "-"))
                require_success(output)
                text = _decode(output.stdout)
                pages = text.split("\f")
                # pdftotext emits one final form feed as a page terminator.
                if pages and pages[-1] == "":
                    pages.pop()
                if len(pages) > self.config.max_pages:
                    raise IngestionFailure("PAGE_LIMIT")
                if len(pages) != page_count:
                    raise IngestionFailure("PDF_METADATA_INVALID")
                if not any(page.strip() for page in pages):
                    raise IngestionFailure("PDF_NO_TEXT")
                return pages, "pdftotext", versions["pdftotext"], versions["pdfinfo"]
        except OSError:
            raise IngestionFailure("WORKSPACE_ERROR") from None

    def _extract(self, spec: IngestSpec, observed: dict) -> IngestedDocument:
        parts = path_parts(spec.relative_path)
        format_name = Path(parts[-1]).suffix.lower().removeprefix(".")
        observed["format"] = format_name if format_name in ("txt", "md", "pdf") else "unsupported"
        if format_name not in ("txt", "md", "pdf"):
            raise IngestionFailure("UNSUPPORTED_FORMAT")
        raw = read_confined(self.config.allowed_root, spec.relative_path, self.config.max_input_bytes)
        raw_hash = hashlib.sha256(raw).hexdigest()
        observed.update(raw_file_sha256=raw_hash, raw_size_bytes=len(raw))
        if not raw:
            raise IngestionFailure("EMPTY_DOCUMENT")
        pdfinfo_version = None
        if format_name == "pdf":
            observed["parser_name"] = "pdftotext"
            page_texts, parser, version, pdfinfo_version = self._pdf(raw, observed)
        else:
            observed.update(parser_name="python-utf8", parser_version=platform.python_version())
            text = _decode(raw)
            if not text.strip():
                raise IngestionFailure("EMPTY_DOCUMENT")
            page_texts, parser, version = [text], "python-utf8", platform.python_version()
        text = "\f".join(page_texts)
        if len(text.encode("utf-8")) > self.config.max_parser_output_bytes:
            raise IngestionFailure("PARSER_OUTPUT_LIMIT")
        extraction = sha256(canonical({"raw_file_sha256": raw_hash, "format": format_name,
            "parser": parser, "actual_version": version, "normalization": NORMALIZATION_VERSION,
            "pdfinfo_version": pdfinfo_version,
            "pdf_arguments": PDF_ARGUMENTS if format_name == "pdf" else (),
            "extraction_config": self.config.extraction_config}))
        derived_version = spec.backend_document_version + ":extract-" + extraction
        document = Document(spec.source_id, derived_version, text, spec.metadata)
        pages, offset = [], 0
        for number, page_text in enumerate(page_texts, 1):
            pages.append(PageSpan(number, offset, offset + len(page_text)))
            offset += len(page_text) + 1
        chunks = chunk_document(document, tuple(pages), self.config)
        return IngestedDocument(document, spec.backend_document_version, raw_hash, len(raw), format_name,
            parser, version, extraction, self.config.fingerprint, self.config.chunking_fingerprint, tuple(pages), chunks,
            pdfinfo_version=pdfinfo_version)

    def ingest(self, specs) -> IngestionResult:
        """All-or-error batch outcome; on failure earlier successful documents remain traceable."""
        specs = tuple(specs)
        if not specs or any(type(item) is not IngestSpec for item in specs):
            raise ContractError("Ingestion requires a nonempty batch of IngestSpec objects")
        run = self.store.start_run(self.run_config)
        parent = self.store.start_step(run, "ingestion", "local-document-ingestion-v1",
            inputs=[Artifact("ingestion-config", canonical(self.config.trace_parameters()), "application/json")])
        started = time.monotonic()
        documents, raw_sources = [], {}
        try:
            seen = set()
            for spec in specs:
                key = (spec.source_id, spec.backend_document_version)
                if key in seen:
                    raise IngestionFailure("BATCH_SOURCE_CONFLICT")
                seen.add(key)
            ordered = sorted(specs, key=lambda item: (item.relative_path, item.source_id, item.backend_document_version))
            for spec in ordered:
                # Invalid POSIX surrogateescaped names still need a safe reference
                # before path validation creates the child failure record.
                path_digest = hashlib.sha256(spec.relative_path.encode("utf-8", errors="surrogatepass")).hexdigest()
                reference = sha256(canonical({"source_id": spec.source_id,
                    "backend_document_version": spec.backend_document_version, "relative_path_sha256": path_digest}))
                child = self.store.start_step(run, "ingestion", "extract-and-chunk-v1",
                    inputs=[Artifact("backend-source", canonical({"source_id": spec.source_id,
                        "file_reference_sha256": reference,
                        "backend_document_version": spec.backend_document_version,
                        "publisher_id": spec.metadata.publisher_id,
                        "control_domain_id": spec.metadata.control_domain_id}), "application/json")],
                    parent_step_id=parent)
                child_started = time.monotonic()
                observed = {"file_reference_sha256": reference}
                try:
                    result = self._extract(spec, observed)
                    previous = raw_sources.get(result.raw_file_sha256)
                    if previous is not None:
                        result = replace(result, duplicate_of_source_id=previous)
                    else:
                        raw_sources[result.raw_file_sha256] = spec.source_id
                    documents.append(result)
                    summary = {"source_id": result.document.source_id,
                        "backend_document_version": result.backend_document_version,
                        "document_version": result.document.document_version,
                        "document_id": result.document.document_id, "raw_file_sha256": result.raw_file_sha256,
                        "raw_size_bytes": result.raw_size_bytes, "extracted_text_sha256": result.document.content_hash,
                        "format": result.format, "parser_name": result.parser_name, "parser_version": result.parser_version,
                        "pdfinfo_version": result.pdfinfo_version, "file_reference_sha256": reference,
                        "extraction_fingerprint": result.extraction_fingerprint, "config_fingerprint": result.config_fingerprint,
                        "chunking_fingerprint": result.chunking_fingerprint, "pages": len(result.pages),
                        "chunks": len(result.chunks), "duplicate_of_source_id": result.duplicate_of_source_id,
                        "duration_seconds": time.monotonic() - child_started}
                    self.store.finish_step(child, outputs=[Artifact("ingestion-summary", canonical(summary), "application/json")])
                except IngestionFailure as error:
                    self.store.finish_step(child, outputs=[Artifact("ingestion-observed", canonical({
                        **observed, "duration_seconds": time.monotonic() - child_started}), "application/json")], error=error.info())
                    raise
            self.store.finish_step(parent, outputs=[Artifact("batch-summary", canonical({
                "documents": len(documents), "duration_seconds": time.monotonic() - started}), "application/json")])
            self.store.finish_run(run, ProcessingResult("processed"))
            return IngestionResult("processed", run, tuple(documents))
        except IngestionFailure as error:
            self.store.finish_step(parent, outputs=[Artifact("batch-summary", canonical({
                "documents": len(documents), "duration_seconds": time.monotonic() - started}), "application/json")], error=error.info())
            self.store.finish_run(run, ProcessingResult("error", error.info()))
            return IngestionResult("error", run, tuple(documents), error.info())
