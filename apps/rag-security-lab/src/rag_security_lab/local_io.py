"""Linux/POSIX confined file snapshots and bounded trusted parser execution.

This is not a sandbox for a compromised native parser or same-UID adversary.
No source text, supplied path, stderr or arbitrary exception enters an error.
"""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
import errno
import os
from pathlib import PurePosixPath
import selectors
import signal
import stat
import subprocess
import time

from .models import ErrorInfo


_MESSAGES = {
    "PATH_REJECTED": "Source path or symbolic link is not permitted",
    "SOURCE_NOT_FOUND": "Source file was not found",
    "SOURCE_NOT_REGULAR": "Source must be a regular file",
    "SOURCE_TOO_LARGE": "Source exceeds the byte limit",
    "SOURCE_CHANGED": "Source changed while being read",
    "SOURCE_READ_ERROR": "Unable to read the source snapshot",
    "EMPTY_DOCUMENT": "Document contains no usable text",
    "INVALID_UTF8": "Document text is not valid UTF-8",
    "UNSUPPORTED_FORMAT": "Document format is not supported",
    "PARSER_UNAVAILABLE": "Configured parser could not be started",
    "PARSER_TIMEOUT": "Parser exceeded the wall-time limit",
    "PARSER_OUTPUT_LIMIT": "Parser output exceeded the byte limit",
    "PARSER_VERSION_MISMATCH": "Parser version is not the configured version",
    "PDF_ENCRYPTED": "Password-protected PDF is not supported",
    "PDF_PERMISSION_DENIED": "PDF extraction permission was denied",
    "PDF_INVALID": "PDF could not be parsed",
    "PDF_METADATA_INVALID": "PDF inspection fields are missing or ambiguous",
    "PDF_NO_TEXT": "PDF has no extractable text; OCR is not supported",
    "PAGE_LIMIT": "Extracted document exceeds the page limit",
    "CHUNK_LIMIT": "Document exceeds the chunk processing limit",
    "WORKSPACE_ERROR": "Unable to use the private parser workspace",
    "BATCH_SOURCE_CONFLICT": "Batch contains conflicting source versions",
}


class IngestionFailure(Exception):
    def __init__(self, code: str):
        if code not in _MESSAGES:
            raise ValueError("Unknown ingestion error code")
        self.code = code
        super().__init__(_MESSAGES[code])

    def info(self) -> ErrorInfo:
        return ErrorInfo(self.code, _MESSAGES[self.code])


def path_parts(relative_path: str) -> tuple[str, ...]:
    if type(relative_path) is not str or not relative_path or len(relative_path) > 4096 or "\0" in relative_path:
        raise IngestionFailure("PATH_REJECTED")
    try:
        relative_path.encode("utf-8", errors="strict")
    except UnicodeError:
        raise IngestionFailure("PATH_REJECTED") from None
    parts = tuple(relative_path.split("/"))
    if PurePosixPath(relative_path).is_absolute() or any(part in ("", ".", "..") for part in parts):
        raise IngestionFailure("PATH_REJECTED")
    return parts


def read_confined(root: str, relative_path: str, limit: int) -> bytes:
    """Open each component relative to an already-open directory, never follow links.

    O_NONBLOCK avoids hanging on a FIFO before fstat rejects non-regular files.
    The parser receives these bounded bytes, never reopens the source pathname.
    """
    parts = path_parts(relative_path)
    try:
        with ExitStack() as stack:
            directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            stack.callback(os.close, directory)
            for part in PurePosixPath(root).parts[1:]:
                directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                                    dir_fd=directory)
                stack.callback(os.close, directory)
            for part in parts[:-1]:
                directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                                    dir_fd=directory)
                stack.callback(os.close, directory)
            descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                                 dir_fd=directory)
            stack.callback(os.close, descriptor)
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise IngestionFailure("SOURCE_NOT_REGULAR")
            if before.st_size > limit:
                raise IngestionFailure("SOURCE_TOO_LARGE")
            data = bytearray()
            while True:
                piece = os.read(descriptor, min(65536, limit - len(data) + 1))
                if not piece:
                    break
                data.extend(piece)
                if len(data) > limit:
                    raise IngestionFailure("SOURCE_TOO_LARGE")
            after = os.fstat(descriptor)
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise IngestionFailure("SOURCE_CHANGED")
            return bytes(data)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            raise IngestionFailure("SOURCE_NOT_FOUND") from None
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise IngestionFailure("PATH_REJECTED") from None
        raise IngestionFailure("SOURCE_READ_ERROR") from None


@dataclass(frozen=True, slots=True)
class ProcessOutput:
    returncode: int
    stdout: bytes
    stderr: bytes


def run_bounded(argv: tuple[str, ...], *, timeout: float, max_stdout: int,
                max_stderr: int, cwd: str) -> ProcessOutput:
    """Drain both pipes incrementally; cap bytes while running, kill/reap on failure.

    argv/cwd are constructed by trusted code. No shell, stdin, inherited secrets,
    unbounded communicate/capture_output, or stderr serialization.
    """
    process = None
    deadline = time.monotonic() + timeout
    try:
        process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False,
            env={"LANG": "C", "LC_ALL": "C"}, start_new_session=True)
        streams = {process.stdout: (bytearray(), max_stdout), process.stderr: (bytearray(), max_stderr)}
        with selectors.DefaultSelector() as selector:
            for stream in streams:
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise IngestionFailure("PARSER_TIMEOUT")
                for key, _ in selector.select(min(remaining, 0.05)):
                    buffer, limit = streams[key.fileobj]
                    piece = os.read(key.fileobj.fileno(), min(65536, limit - len(buffer) + 1))
                    if not piece:
                        selector.unregister(key.fileobj)
                        continue
                    buffer.extend(piece)
                    if len(buffer) > limit:
                        raise IngestionFailure("PARSER_OUTPUT_LIMIT")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise IngestionFailure("PARSER_TIMEOUT")
            try:
                code = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                raise IngestionFailure("PARSER_TIMEOUT") from None
        return ProcessOutput(code, bytes(streams[process.stdout][0]), bytes(streams[process.stderr][0]))
    except OSError:
        raise IngestionFailure("PARSER_UNAVAILABLE") from None
    finally:
        if process is not None:
            # Also kill descendants retaining pipe descriptors on early exit.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
