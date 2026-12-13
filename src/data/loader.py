"""Read a local, explicitly labeled JSON Lines request export."""

import base64
import binascii
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Record:
    line: int
    label: int | None
    request: bytes | None
    group_id: str | None = None


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_records(path: Path) -> Iterator[Record]:
    """Preserve request bytes and expose malformed envelopes by line number."""
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                fields = json.loads(raw.decode("utf-8"))
            except (UnicodeError, ValueError):
                yield Record(line, None, None)
                continue
            if not isinstance(fields, dict):
                yield Record(line, None, None)
                continue
            label = fields.get("label")
            encoded = fields.get("request_base64")
            request = None
            if isinstance(encoded, str):
                try:
                    request = base64.b64decode(encoded, validate=True)
                except (ValueError, binascii.Error):
                    pass
            group_id = fields.get("group_id")
            yield Record(
                line,
                label if type(label) is int and label in (0, 1) else None,
                request,
                group_id if isinstance(group_id, str) else None,
            )
