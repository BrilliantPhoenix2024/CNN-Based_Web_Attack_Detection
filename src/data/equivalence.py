"""Audit deterministic request equivalence without labels or payload disclosure."""

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.data.loader import file_sha256, read_records
from src.data.validator import has_http_structure

PERCENT_ESCAPE = re.compile(rb"%([0-9A-Fa-f]{2})")
UNRESERVED = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
KEYS = ("exact", "url_payload", "header_free", "normalized")


@dataclass(frozen=True)
class Request:
    sample_id: int
    source_group: str
    label: int
    method: bytes
    url: bytes
    payload: bytes
    length: int
    keys: tuple[str, str, str, str]


def normalize(value: bytes) -> bytes:
    def replace(match: re.Match[bytes]) -> bytes:
        byte = int(match[1], 16)
        return bytes([byte]) if byte in UNRESERVED else match[0].upper()

    return PERCENT_ESCAPE.sub(replace, value)


def fingerprint(*values: bytes) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def parse_request(sample_id: int, source_group: str, label: int, raw: bytes) -> Request:
    if not has_http_structure(raw):
        raise ValueError(f"Malformed HTTP capture at sample {sample_id}")
    separator = re.search(rb"\r\n\r\n|\n\n", raw)
    assert separator is not None
    method, url, protocol = raw.split(b"\n", 1)[0].rstrip(b"\r").split(b" ")
    payload = raw[separator.end() :]
    return Request(
        sample_id,
        source_group,
        label,
        method,
        url,
        payload,
        len(raw),
        (
            hashlib.sha256(raw).hexdigest(),
            fingerprint(url, payload),
            fingerprint(method, url, protocol, payload),
            fingerprint(normalize(url), normalize(payload)),
        ),
    )


def load_corpus(path: Path, expected_sha256: str) -> list[Request]:
    if file_sha256(path) != expected_sha256:
        raise ValueError("Reconstructed corpus SHA-256 mismatch")
    rows = []
    groups = set()
    for record in read_records(path):
        identifier = record.group_id
        if (
            record.request is None
            or record.label is None
            or not identifier
            or identifier in groups
            or not identifier.startswith(("norm:", "anom:")[record.label])
            or not identifier.partition(":")[2].isdigit()
        ):
            raise ValueError(f"Invalid source ID, label or request at line {record.line}")
        groups.add(identifier)
        rows.append(parse_request(record.line, identifier, record.label, record.request))
    return rows


def protected_groups(rows: list[Request]) -> list[list[Request]]:
    """Join all records connected by source ID or normalized feature ID."""
    groups: dict[str, list[Request]] = defaultdict(list)
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        while key in parents:
            key = parents[key]
        return key

    source_keys: dict[str, str] = {}
    for row in rows:
        key = row.keys[-1]
        previous = source_keys.setdefault(row.source_group, key)
        left, right = root(key), root(previous)
        if left != right:
            parents[max(left, right)] = min(left, right)
    for row in rows:
        groups[root(row.keys[-1])].append(row)
    return list(groups.values())


def group_metrics(groups: list[list[Request]]) -> dict:
    duplicates = [group for group in groups if len(group) > 1]
    conflicts = [group for group in groups if len({row.label for row in group}) > 1]
    return {
        "groups": len(groups),
        "repeated_groups": len(duplicates),
        "requests_beyond_first": sum(len(group) - 1 for group in duplicates),
        "largest_group": max(map(len, groups), default=0),
        "conflicting_groups": len(conflicts),
        "conflicting_requests": sum(map(len, conflicts)),
        "conflicting_class_counts": dict(
            Counter(str(row.label) for group in conflicts for row in group)
        ),
    }


def audit_equivalence(rows: list[Request]) -> dict:
    report = {}
    for index, name in enumerate(KEYS):
        groups: dict[str, list[Request]] = defaultdict(list)
        for row in rows:
            groups[row.keys[index]].append(row)
        report[name] = group_metrics(list(groups.values()))
    report["protected"] = group_metrics(protected_groups(rows))
    return report
