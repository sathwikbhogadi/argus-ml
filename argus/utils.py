"""Artifact serialization and local integrity checks."""

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now(UTC).isoformat()


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def json_write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as target:
        json.dump(value, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")
