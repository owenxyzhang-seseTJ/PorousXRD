"""Local run provenance with a versioned, process-safe BLAKE2b journal."""

from contextlib import contextmanager
from hashlib import blake2b
import json
import os


DIGEST_ALGORITHM = "blake2b-256"
ORIGIN = "0" * 64


def file_digest(path):
    digest = blake2b(digest_size=32)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def event_digest(event):
    payload = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return blake2b(payload.encode("utf-8"), digest_size=32).hexdigest()


def audit_path(workspace):
    path = workspace / "audit.jsonl"
    if path.is_file():
        with audit_lock(path):
            with path.open(encoding="utf-8") as stream:
                first = stream.readline()
        if first and json.loads(first).get("digest_algorithm") != DIGEST_ALGORITHM:
            return workspace / "audit-v2.jsonl"
    return path


@contextmanager
def audit_lock(path):
    with path.with_suffix(".lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def read_audit(path):
    previous = ORIGIN
    records = 0
    if not path.is_file():
        return records, previous
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            current = event.pop("hash", None)
            if (event.get("digest_algorithm") != DIGEST_ALGORITHM
                    or event.get("previous_hash") != previous or current != event_digest(event)):
                raise ValueError("audit hash chain is invalid")
            previous = current
            records += 1
    return records, previous
