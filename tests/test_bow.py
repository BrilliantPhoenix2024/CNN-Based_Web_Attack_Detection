from src.features.bow import binary_indices, term_counts


def test_repetition_and_unknown_counts_are_separate_from_binary_presence():
    counts = term_counts(["a", "missing", "a", "other", "b"], {"a": 2, "b": 1})
    assert dict(counts) == {0: 2, 1: 1, 2: 2}
    assert binary_indices(counts) == (0, 1, 2)


def test_empty_and_unknown_only_inputs():
    assert binary_indices(term_counts([], {})) == ()
    assert binary_indices(term_counts(["unknown", "unknown"], {})) == (0,)
