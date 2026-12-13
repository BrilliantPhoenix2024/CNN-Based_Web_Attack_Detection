"""Measure label consistency and byte-exact repetition in offline captures."""

import hashlib
import re
from collections import Counter
from pathlib import Path

from src.data.loader import read_records

REQUEST_LINE = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+ [^\x00-\x20\x7f]+ HTTP/1\.[01]")
HEADER_NAME = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


def has_http_structure(request: bytes) -> bool:
    """Check capture framing and HTTP/1.x syntax without interpreting the body."""
    crlf = request.find(b"\r\n\r\n")
    lf = request.find(b"\n\n")
    if crlf < 0 and lf < 0:
        return False
    if lf >= 0 and (crlf < 0 or lf < crlf):
        first, *headers = request[:lf].split(b"\n")
    else:
        first, *headers = request[:crlf].split(b"\r\n")
    return bool(REQUEST_LINE.fullmatch(first)) and all(
        HEADER_NAME.fullmatch(name) and separator and b"\r" not in value and b"\n" not in value
        for name, separator, value in (header.partition(b":") for header in headers)
    )


def validate(path: Path) -> dict:
    by_request: dict[bytes, Counter[int]] = {}
    counts: Counter[str] = Counter()
    for record in read_records(path):
        counts["rows"] += 1
        if record.label is None:
            counts["invalid_label"] += 1
        else:
            counts[("normal", "malicious")[record.label]] += 1
        if record.request is None or not has_http_structure(record.request):
            counts["malformed"] += 1
        if record.request is None:
            continue
        key = hashlib.sha256(record.request).digest()
        labels = by_request.setdefault(key, Counter())
        labels[record.label if record.label is not None else -1] += 1

    groups = [sum(labels.values()) for labels in by_request.values()]
    return {
        "rows": counts["rows"],
        "class_counts": {name: counts[name] for name in ("normal", "malicious")},
        "invalid_label_rows": counts["invalid_label"],
        "malformed_rows": counts["malformed"],
        "request_groups": len(groups),
        "duplicate_groups": sum(size > 1 for size in groups),
        "duplicate_rows_beyond_first": sum(size - 1 for size in groups),
        "conflicting_label_groups": sum(
            0 in labels and 1 in labels for labels in by_request.values()
        ),
    }
