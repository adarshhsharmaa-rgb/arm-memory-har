"""Small, auditable local artifacts. Never deserialize Python objects from data files."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path: Path, contents: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        temp.write(contents)
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    doc = json.dumps(value, allow_nan=False, sort_keys=True, indent=2)
    atomic_write(path, (doc + "\n").encode())


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
