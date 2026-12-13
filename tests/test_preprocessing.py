import base64
import hashlib
import json

from src.data.equivalence import parse_request
from src.data.loader import Record, file_sha256
from src.preprocessing.pipeline import preprocess, run_preprocessing
from src.preprocessing.token_audit import TokenAudit, token_fingerprints


def test_equivalence_distinguishes_order_multiplicity_and_binary_collisions():
    one = token_fingerprints(("a", "b", "b"))
    two = token_fingerprints(("b", "a", "b"))
    three = token_fingerprints(("a", "b"))
    assert one["sequence"] != two["sequence"]
    assert one["multiset"] == two["multiset"] != three["multiset"]
    assert one["binary_set"] == two["binary_set"] == three["binary_set"]
    audit = TokenAudit()
    audit.add(one, "train", 0, "phase02-A")
    audit.add(two, "validation", 0, "phase02-B")
    audit.add(three, "test", 1, "phase02-C")
    report = audit.report()
    assert report["sequence"]["cross_partition_groups"] == 0
    assert report["multiset"]["pairwise_cross_partition_groups"]["train__validation"] == 1
    assert report["binary_set"]["cross_retained_partition_groups"] == 1
    assert report["binary_set"]["new_mixed_label_groups"] == 1
    assert report["binary_set"]["mixed_label_groups_among_retained"] == 1


def test_features_are_independent_of_label_source_and_partition():
    raw = b"GET /abc?item=book HTTP/1.1\r\n\r\n"
    a = preprocess(Record(5, 0, raw, "norm:5"), "train", 65536)
    b = preprocess(Record(8, 1, raw, "anom:8"), "test", 65536)
    assert a["tokens"] == b["tokens"] and a["fingerprints"] == b["fingerprints"]
    assert a["metadata"]["sample_id"] == 5
    assert b["metadata"]["partition"] == "test"
    assert b["metadata"]["source_group"] == "anom:8"
    assert b["metadata"]["request_sha256"] == hashlib.sha256(raw).hexdigest()


def test_pipeline_preserves_rejection_and_is_byte_reproducible(tmp_path):
    corpus = tmp_path / "fixture.jsonl"
    small = b"GET /a HTTP/1.1\n\n"
    large = b"GET /abc HTTP/1.1\n\nlong"
    raw_records = [(small, 0, "norm:1"), (large, 1, "anom:1")]
    corpus.write_bytes(
        b"".join(
            (
                json.dumps(
                    {
                        "request_base64": base64.b64encode(raw).decode(),
                        "label": label,
                        "group_id": group,
                    }
                )
                + "\n"
            ).encode()
            for raw, label, group in raw_records
        )
    )
    rows = [
        parse_request(i, group, label, raw) for i, (raw, label, group) in enumerate(raw_records, 1)
    ]
    config = {"max_request_bytes": len(small), "approved_corpus_sha256": file_sha256(corpus)}
    split = {"membership": {"train": [1], "validation": [], "test": [2], "quarantine": []}}
    a, b = tmp_path / "a", tmp_path / "b"
    run_preprocessing(corpus, rows, split, config, a)
    run_preprocessing(corpus, rows, split, config, b)
    for path in a.iterdir():
        assert path.read_bytes() == (b / path.name).read_bytes()
    rejected = json.loads((a / "test.jsonl").read_bytes())
    assert rejected["metadata"]["partition"] == "test"
    assert rejected["error"] == "request_too_large"
    assert "tokens" not in rejected
    stats = json.loads((a / "statistics.json").read_bytes())
    assert stats["counts_by_partition"]["test"]["rejected"] == 1
