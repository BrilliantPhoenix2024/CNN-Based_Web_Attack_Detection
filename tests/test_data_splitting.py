from copy import deepcopy

import pytest

from src.data.equivalence import parse_request
from src.data.splitter import POLICY, make_split, split_checksum, verify_split

CONFIG = {
    "seed": 42,
    "ratios": {"train": 0.6, "validation": 0.1, "test": 0.3},
    "conflict_policy": POLICY,
}


def sample(sample_id, label, url, group=None):
    raw = b"GET " + url + b" HTTP/1.1\r\n\r\n"
    return parse_request(sample_id, group or str(sample_id), label, raw)


@pytest.fixture
def rows():
    return [
        *[sample(i, i % 2, f"/request-{i}".encode()) for i in range(1, 41)],
        sample(41, 0, b"/%7E"),
        sample(42, 1, b"/~"),
        sample(43, 0, b"/distinct-source-alias", "2"),
        sample(44, 0, b"/request-2"),
    ]


def test_deterministic_checksum_and_group_preservation(rows):
    manifest = make_split(rows, CONFIG, "fixture")
    repeat = make_split(rows, CONFIG, "fixture")
    report = verify_split(rows, manifest)
    assert manifest == repeat
    assert report["manifest_sha256"] == split_checksum(repeat)
    assert manifest["membership"]["quarantine"] == [41, 42]
    assert any({2, 43, 44} <= set(members) for members in manifest["membership"].values())
    assert report["group_overlap"] == dict.fromkeys(
        ("source", "exact", "url_payload", "header_free", "normalized"),
        0,
    )
    changed = deepcopy(manifest)
    changed["config"]["seed"] += 1
    assert split_checksum(changed) != report["manifest_sha256"]


def test_detects_cross_split_overlap(rows):
    manifest = make_split(rows, CONFIG, "fixture")
    membership = manifest["membership"]
    source = next(name for name, members in membership.items() if 43 in members)
    other = next(name for name in ("train", "validation", "test") if name != source)
    membership[source].remove(43)
    membership[other].append(43)
    with pytest.raises(ValueError, match="Protected group overlap"):
        verify_split(rows, manifest)


def test_detects_duplicate_sample_ids(rows):
    manifest = make_split(rows, CONFIG, "fixture")
    manifest["membership"]["test"].append(manifest["membership"]["train"][0])
    with pytest.raises(ValueError, match="Sample overlap"):
        verify_split(rows, manifest)
    with pytest.raises(ValueError, match="Duplicate input sample ID"):
        verify_split(rows + [rows[0]], manifest)
