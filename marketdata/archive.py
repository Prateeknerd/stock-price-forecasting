"""Immutable response archives and atomic request pointers."""

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .alpaca import DataError


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(content)
        except BaseException:
            output.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_reference(pointer):
    identity = pointer.read_text().strip()
    if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise DataError("Invalid snapshot reference.")
    return identity


def archive_response(root, request, download, refresh=False):
    pointer = root / "requests" / (fingerprint(request) + ".json")
    if pointer.exists() and not refresh:
        metadata = json.loads(pointer.read_text())
        identity = metadata["sha256"]
        if (
            metadata["request"] != request
            or len(identity) != 64
            or any(c not in "0123456789abcdef" for c in identity)
        ):
            raise DataError("Invalid cached request metadata.")
        path = root / "objects" / (identity + ".json")
        if digest(path) != identity:
            raise DataError("Archived provider payload failed its hash check.")
        return json.loads(path.read_bytes()), metadata

    records = download()
    content = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    identity = hashlib.sha256(content).hexdigest()
    path = root / "objects" / (identity + ".json")
    if not path.exists() or digest(path) != identity:
        atomic_write(path, content)
    metadata = {
        "request": request,
        "sha256": identity,
        "bytes": len(content),
        "retrieved_utc": datetime.now(UTC).isoformat(),
    }
    atomic_write(pointer, json.dumps(metadata, sort_keys=True).encode())
    return records, metadata
