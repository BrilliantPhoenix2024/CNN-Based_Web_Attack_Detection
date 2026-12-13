import pytest

from src.data.loader import file_sha256
from src.features.vocabulary import POSITIONS, Vocabulary, fit_training


def test_ranking_ties_threshold_and_frequency(tmp_path):
    vocab, terms, count = fit_training(
        [["z", "z", "a"], ["b", "b", "a", "excluded"]],
        max_known_tokens=2,
        min_term_frequency=2,
    )
    assert count == 2 and terms["excluded"] == 1
    assert vocab.index() == {"a": 1, "b": 2}
    assert vocab.entries[0].term_frequency == vocab.entries[1].term_frequency == 2
    assert [entry.document_frequency for entry in vocab.entries] == [2, 1]
    first, second = tmp_path / "v1.json", tmp_path / "v2.json"
    vocab.save(first)
    Vocabulary.load(first).save(second)
    assert file_sha256(first) == file_sha256(second)


def test_capacity_reserves_one_oov_position():
    terms = [f"term-{i:05}" for i in range(POSITIONS + 1)]
    vocabulary, counts, _ = fit_training(
        [terms], max_known_tokens=POSITIONS - 1, min_term_frequency=1
    )
    assert len(counts) == POSITIONS + 1
    assert max(vocabulary.index().values()) == POSITIONS - 1
    assert terms[-1] not in vocabulary.index()
    with pytest.raises(ValueError, match="capacity"):
        fit_training([terms], max_known_tokens=POSITIONS, min_term_frequency=1)
