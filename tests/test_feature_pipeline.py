import json

import pytest

from src.data.equivalence import parse_request
from src.data.loader import file_sha256
from src.features.dataset_pipeline import FeatureInputs, build_features, records_for
from src.features.equivalence import audit_features
from src.features.vocabulary import SHAPE, Vocabulary
from src.preprocessing.token_audit import PARTITIONS, token_fingerprints

CONFIG = {"shape": list(SHAPE), "max_known_tokens": 2, "min_term_frequency": 1, "batch_size": 2}


def fixture(root, heldout_word):
    root.mkdir()
    membership, rows = {}, {}
    for i, partition in enumerate(PARTITIONS, 1):
        raw = f"GET /page-{i} HTTP/1.1\r\n\r\n".encode()
        group = f"group-{i}"
        row = parse_request(i, group, int(partition == "test"), raw)
        rows[i] = row
        membership[partition] = [i]
        tokens = [partition, "common"] if partition == "train" else [heldout_word, "common"]
        record = {
            "metadata": {
                "sample_id": i,
                "source_group": group,
                "partition": partition,
                "label": row.label,
                "request_sha256": row.keys[0],
            },
            "status": "processed",
            "tokens": tokens,
            "fingerprints": token_fingerprints(tokens),
        }
        (root / f"{partition}.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    return FeatureInputs(root, membership, rows)


def test_full_fixture_freezes_training_only_and_is_reproducible(tmp_path):
    source = fixture(tmp_path / "original", "heldout")
    modified = fixture(tmp_path / "changed", "different-heldout")
    a, b, c = (tmp_path / name for name in ("a", "b", "c"))
    build_features(source, CONFIG, a)
    build_features(source, CONFIG, b)
    build_features(modified, CONFIG, c)
    assert Vocabulary.load(a / "vocabulary.json").index() == {"common": 1, "train": 2}
    assert file_sha256(a / "vocabulary.json") == file_sha256(c / "vocabulary.json")
    assert {p.name: file_sha256(p) for p in a.iterdir()} == {
        p.name: file_sha256(p) for p in b.iterdir()
    }
    audited = audit_features(source, CONFIG, a)
    assert audited["verified_counts"] == dict.fromkeys(PARTITIONS, 1)
    assert audited["unique_sample_ids"] == audited["unique_source_groups"] == 4


def test_frozen_labels_and_partitions_must_match_source(tmp_path):
    source = fixture(tmp_path / "original", "heldout")
    target = source.directory / "test.jsonl"
    row = json.loads(target.read_text())
    row["metadata"]["label"] = 0
    target.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Invalid preprocessing record"):
        list(records_for(source, "test"))
