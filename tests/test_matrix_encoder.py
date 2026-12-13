import numpy as np
import pytest

from src.features.matrix_encoder import MatrixEncoder, densify, matrix_batches
from src.features.vocabulary import SHAPE, Vocabulary, fit_training
from src.preprocessing.http_parser import parse_http
from src.preprocessing.tokenizer import tokenize


def test_fixed_shape_mapping_and_binary_values():
    matrix = densify([(0, 169, 170, 33999)])[0]
    assert matrix.shape == SHAPE and matrix.dtype == np.uint8
    assert set(np.unique(matrix)) == {0, 1}
    assert np.argwhere(matrix[:, :, 0]).tolist() == [[0, 0], [0, 169], [1, 0], [199, 169]]
    with pytest.raises(ValueError, match="outside"):
        densify([(34000,)])


def test_batching_is_bounded_and_matches_single_matrix():
    rows = (indices for indices in [(1,), (2, 3), (), (169,), (170,)])
    batches = list(matrix_batches(rows, 2, dtype="float32"))
    assert [part.shape[0] for part in batches] == [2, 2, 1]
    assert batches[0].dtype == np.float32
    assert np.array_equal(batches[0], densify([(1,), (2, 3)]))
    assert batches[1][0].sum() == 0


def test_encoder_handles_unknown_http_without_label_or_id():
    train = tokenize(parse_http(b"GET /item?q=book HTTP/1.1\r\n\r\n"))
    new = tokenize(parse_http(b"GET /item?q=pen HTTP/1.1\r\n\r\n"))
    vocab, _, _ = fit_training([train], max_known_tokens=30, min_term_frequency=1)
    encoder = MatrixEncoder(vocab)
    assert encoder.matrix(new)[0, 0, 0] == 1
    assert encoder.matrix(train)[0, 0, 0] == 0
    assert encoder.matrix(()).sum() == 0
    assert MatrixEncoder(Vocabulary(())).matrix(new).sum() == 1
