import hashlib

import numpy as np

from src.features.equivalence import EncodedAudit, matrix_fingerprint
from src.features.matrix_encoder import densify


def test_sparse_bit_packing_is_identical_to_dense_binary_matrix():
    active = np.array([0, 3, 5, 169, 170, 33999], dtype=np.uint16)
    dense = densify((active,))[0]
    expected = hashlib.sha256(np.packbits(dense.ravel(), bitorder="little").tobytes()).hexdigest()
    assert matrix_fingerprint(active) == expected
    assert matrix_fingerprint(active[:-1]) != expected


def record(label, tokens, multiset, *, excluded=0):
    return {
        "label": label,
        "original_token_set": tokens,
        "original_multiset": multiset,
        "oov_occurrences": 1,
        "excluded_training_occurrences": excluded,
    }


def test_projection_and_binary_aggregation_cause_analysis():
    digest = matrix_fingerprint(np.array([0, 2], dtype=np.uint16))
    audit = EncodedAudit()
    audit.add(digest, "train", record(0, "set-A", "multi-A"))
    audit.add(digest, "train", record(0, "set-A", "multi-B"))
    audit.add(digest, "test", record(1, "set-B", "multi-C", excluded=1))
    report = audit.report()
    assert report["matrix_identity"]["mixed_label_groups"] == 1
    assert report["matrix_identity"]["pairwise_cross_partition_groups"]["train__test"] == 1
    assert report["new_equality_after_vocabulary_projection"]["groups"] == 1
    assert report["groups_with_binary_aggregation_of_distinct_multisets"] == 1
    assert report["projected_groups_with_training_exclusions"] == 1
    assert report["projected_groups_with_unseen_tokens"] == 1
