import pytest

from src.data.eda import class_summary, describe, development_summary
from src.data.equivalence import parse_request


def test_basic_statistics_and_reproducibility():
    assert describe([0, 10, 20])["median"] == 10
    assert describe([0, 10, 20])["q1"] == 5
    with pytest.raises(ValueError, match="empty"):
        describe([])
    rows = [
        parse_request(1, "norm:1", 0, b"GET /?a=1&b=2 HTTP/1.1\r\n\r\n"),
        parse_request(2, "anom:1", 1, b"POST / HTTP/1.1\r\n\r\na=3"),
    ]
    assert class_summary(rows)["class_percent"] == {"Normal": 50, "Anomalous": 50}
    stats, lengths = development_summary(rows)
    assert stats["structure_counts"]["empty_payload"] == 1
    assert stats["parameter_name_rank_frequencies"] == [2, 1]
    assert stats["methods_by_class"] == {"Normal": {"GET": 1}, "Anomalous": {"POST": 1}}
    assert lengths["query_parameter_count"] == [2, 0]
    assert lengths["payload_length"] == [0, 3]
    assert development_summary(rows) == (stats, lengths)
    assert development_summary(list(reversed(rows)))[0] == stats
