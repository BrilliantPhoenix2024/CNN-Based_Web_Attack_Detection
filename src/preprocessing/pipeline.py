"""Offline corpus preprocessing with partition preservation and explicit accounting."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from src.data.eda import describe
from src.data.equivalence import Request
from src.data.loader import Record, file_sha256, read_records
from src.data.splitter import canonical_json
from src.preprocessing.http_parser import parse_http
from src.preprocessing.normalizer import byte_text, encoding_indicators
from src.preprocessing.token_audit import PARTITIONS, TokenAudit, token_fingerprints
from src.preprocessing.tokenizer import tokenize

INDICATORS = tuple(encoding_indicators(b"", b""))
COUNTS = (
    "input",
    "processed",
    "rejected",
    "empty_url",
    "empty_payload",
    "empty_tokens",
    *INDICATORS,
)


def preprocess(record: Record, partition: str, max_request_bytes: int) -> dict:
    metadata = {
        "sample_id": record.line,
        "source_group": record.group_id,
        "partition": partition,
        "label": record.label,
        "request_sha256": (
            hashlib.sha256(record.request).hexdigest() if record.request is not None else None
        ),
    }
    if record.request is None:
        return {"metadata": metadata, "status": "rejected", "error": "invalid_request_envelope"}
    try:
        request = parse_http(record.request, max_request_bytes)
    except ValueError as exc:
        return {"metadata": metadata, "status": "rejected", "error": str(exc)}
    tokens = tokenize(request)
    return {
        "metadata": {
            **metadata,
            "method": byte_text(request.method),
            "version": byte_text(request.version),
            "content_types": [byte_text(value) for value in request.content_types],
        },
        "status": "processed",
        "extracted": {
            "target": byte_text(request.target),
            "path": byte_text(request.path),
            "query": byte_text(request.query) if request.query is not None else None,
            "body": byte_text(request.body),
        },
        "tokens": tokens,
        "fingerprints": token_fingerprints(tokens),
    }


def run_preprocessing(
    corpus: Path,
    rows: list[Request],
    split: dict,
    config: dict,
    output: Path,
) -> None:
    partition_by_id = {
        identifier: partition
        for partition, identifiers in split["membership"].items()
        for identifier in identifiers
    }
    verified = {row.sample_id: row for row in rows}
    counts = {p: Counter(dict.fromkeys(COUNTS, 0)) for p in PARTITIONS}
    labels = {p: Counter({"0": 0, "1": 0}) for p in PARTITIONS}
    errors = {p: Counter() for p in PARTITIONS}
    lengths: dict[str, list[int]] = {p: [] for p in PARTITIONS}
    audit = TokenAudit()
    seen: set[int] = set()
    seen_groups: dict[str, str] = {}

    output.mkdir(parents=True, exist_ok=False)
    files = {p: output / f"{p}.jsonl" for p in PARTITIONS}
    with ExitStack() as stack:
        streams = {
            p: stack.enter_context(path.open("x", encoding="utf-8", newline="\n"))
            for p, path in files.items()
        }
        for record in read_records(corpus):
            sample = record.line
            row = verified.get(sample)
            if (
                row is None
                or sample in seen
                or record.group_id != row.source_group
                or record.label != row.label
                or sample not in partition_by_id
            ):
                raise ValueError(f"Corpus identity drift at sample {sample}")
            seen.add(sample)
            partition = partition_by_id[sample]
            if seen_groups.setdefault(row.source_group, partition) != partition:
                raise ValueError("Source group crossed partitions")
            counts[partition]["input"] += 1
            labels[partition][str(row.label)] += 1
            result = preprocess(record, partition, config["max_request_bytes"])
            counts[partition][result["status"]] += 1
            if result["status"] == "processed":
                counts[partition]["empty_url"] += not row.url
                counts[partition]["empty_payload"] += not row.payload
                counts[partition]["empty_tokens"] += not result["tokens"]
                counts[partition].update(encoding_indicators(row.url, row.payload))
                lengths[partition].append(len(result["tokens"]))
                audit.add(result["fingerprints"], partition, row.label, row.keys[-1])
            else:
                errors[partition][result["error"]] += 1
            streams[partition].write(json.dumps(result, sort_keys=True, ensure_ascii=True) + "\n")

    if seen != set(verified) or seen != set(partition_by_id):
        raise ValueError("Missing or unexpected sample IDs")
    if file_sha256(corpus) != config["approved_corpus_sha256"]:
        raise ValueError("Corpus changed during preprocessing")

    summaries = {
        "statistics.json": {
            "counts_by_partition": {p: dict(c) for p, c in counts.items()},
            "labels_by_partition": {p: dict(c) for p, c in labels.items()},
            "processing_errors_by_partition": {p: dict(c) for p, c in errors.items()},
            "token_sequence_length": {p: describe(x) if x else None for p, x in lengths.items()},
            "unique_source_groups": len(seen_groups),
            "unique_sample_ids": len(seen),
        },
        "equivalence_report.json": {
            "source_group_overlap": 0,
            "sample_overlap": 0,
            "primary_representation": audit.report(),
        },
        "preprocessing_manifest.json": {
            "version": 1,
            "configuration": config,
            "outputs": {
                p: {"file": path.name, "records": counts[p]["input"], "sha256": file_sha256(path)}
                for p, path in files.items()
            },
            "feature_field": "tokens",
            "output_scope": "request-level JSONL remains in ignored local storage",
        },
    }
    for name, value in summaries.items():
        (output / name).write_bytes(canonical_json(value))
    check_paths = sorted([*files.values(), *(output / name for name in summaries)])
    (output / "checksums.sha256").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in check_paths),
        encoding="ascii",
        newline="\n",
    )
