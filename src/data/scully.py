"""Read the published Scully RAW v02 full CSV archive as inert data."""

import base64
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import ZipFile

HEADER = (
    b"index method url protocol userAgent pragma cacheControl accept acceptEncoding "
    b"acceptCharset acceptLanguage host connection contentLength contentType cookie payload label"
).split()
HEADER_NAMES = (
    b"User-Agent",
    b"Pragma",
    b"Cache-Control",
    b"Accept",
    b"Accept-Encoding",
    b"Accept-Charset",
    b"Accept-Language",
    b"Host",
    b"Connection",
    b"Content-Length",
    b"Content-Type",
    b"Cookie",
)
LABELS = {b"norm": 0, b"anom": 1}
METHODS = {b"GET", b"POST", b"PUT"}
NULL = b"null"


@dataclass
class SourceObject:
    metadata: tuple[bytes, ...]
    components: list[bytes] = field(default_factory=list)

    def append(self, metadata: tuple[bytes, ...], component: bytes) -> None:
        if metadata != self.metadata:
            raise ValueError("metadata differs within a source object")
        self.components.append(component)

    def capture(self) -> bytes:
        method, target, protocol, *headers = self.metadata
        if method not in METHODS or b"?" in target or protocol != b"HTTP/1.1":
            raise ValueError("unexpected method, target or protocol in RAW v02")
        if NULL in self.components and self.components != [NULL]:
            raise ValueError("null component mixed with other components")
        payload = b"" if self.components == [NULL] else b"&".join(self.components)
        body = payload
        if method == b"GET":
            if headers[9] != NULL:
                raise ValueError("unexpected GET body length field")
            target += b"?" + payload if payload else b""
            body = b""
        elif not headers[9].isdigit() or int(headers[9]) != len(body):
            raise ValueError("reconstructed body does not match Content-Length")
        lines = [b" ".join((method, target, protocol))]
        lines.extend(
            name + b": " + value
            for name, value in zip(HEADER_NAMES, headers, strict=True)
            if value != NULL
        )
        return b"\r\n".join(lines) + b"\r\n\r\n" + body


def fields(line: bytes) -> list[bytes]:
    row = line.removesuffix(b"\n").removesuffix(b"\r")
    if not row.startswith(b'"') or not row.endswith(b'"'):
        raise ValueError("expected quoted fields")
    columns = row[1:-1].split(b'","')
    if len(columns) != len(HEADER) or any(b'"' in value for value in columns):
        raise ValueError("unsupported delimiter or quoting in RAW v02 row")
    return columns


def export_archive(archive: Path, destination: Path) -> dict:
    groups: dict[tuple[bytes, bytes], SourceObject] = {}
    row_counts: Counter[str] = Counter()
    seen_rows: set[bytes] = set()
    duplicate_rows = 0
    member_hash = hashlib.sha256()
    with ZipFile(archive) as source:
        entries = [item for item in source.infolist() if not item.is_dir()]
        if len(entries) != 1 or not entries[0].filename.endswith(".csv"):
            raise ValueError("expected a single RAW v02 CSV member")
        member = entries[0]
        with source.open(member) as stream:
            header = stream.readline()
            member_hash.update(header)
            if fields(header) != HEADER:
                raise ValueError("unexpected RAW v02 schema")
            for number, line in enumerate(stream, 2):
                member_hash.update(line)
                try:
                    index, *metadata, payload, label = fields(line)
                    if not index.isdigit() or label not in LABELS:
                        raise ValueError("invalid source index or label")
                    key = (label, index)
                    values = tuple(metadata)
                    groups.setdefault(key, SourceObject(values)).append(values, payload)
                except ValueError as exc:
                    raise ValueError(f"CSV line {number}: {exc}") from exc
                row_counts[label.decode("ascii")] += 1
                fingerprint = hashlib.sha256(line.rstrip(b"\r\n")).digest()
                duplicate_rows += fingerprint in seen_rows
                seen_rows.add(fingerprint)

    captures = [(key, group.capture()) for key, group in groups.items()]
    with destination.open("x", encoding="utf-8", newline="\n") as output:
        for (label, index), capture in captures:
            group_id = f"{label.decode('ascii')}:{index.decode('ascii')}"
            row = {
                "group_id": group_id,
                "label": LABELS[label],
                "request_base64": base64.b64encode(capture).decode("ascii"),
            }
            output.write(json.dumps(row) + "\n")

    return {
        "csv_member": {
            "name": member.filename,
            "bytes": member.file_size,
            "sha256": member_hash.hexdigest(),
        },
        "derived_csv_rows": dict(row_counts),
        "exact_duplicate_csv_rows_beyond_first": duplicate_rows,
        "distinct_bare_indices": len({index for _, index in groups}),
        "multirow_source_objects": sum(len(group.components) > 1 for group in groups.values()),
        "reconstructed_body_length_checks": sum(
            group.metadata[0] in {b"POST", b"PUT"} for group in groups.values()
        ),
        "methods_by_source_object": dict(
            Counter(group.metadata[0].decode("ascii") for group in groups.values())
        ),
    }
