import pytest

from src.data.equivalence import audit_equivalence, normalize, parse_request


def test_normalization_preserves_reserved_delimiters_and_malformed_escapes():
    assert normalize(b"/%7e?q=%2f+%26%ZZ%2520") == b"/~?q=%2F+%26%ZZ%2520"


def test_header_free_and_normalized_label_conflicts():
    rows = [
        parse_request(1, "norm:1", 0, b"GET /%7e HTTP/1.1\r\nHost: a.invalid\r\n\r\n"),
        parse_request(2, "anom:1", 1, b"GET /%7e HTTP/1.1\r\nHost: b.invalid\r\n\r\n"),
        parse_request(3, "norm:2", 0, b"GET /~ HTTP/1.1\r\n\r\n"),
    ]
    report = audit_equivalence(rows)
    assert report["exact"]["groups"] == 3
    assert report["header_free"]["conflicting_groups"] == 1
    assert report["url_payload"]["conflicting_requests"] == 2
    assert report["normalized"]["conflicting_requests"] == 3
    assert rows[0].keys[-1] == rows[2].keys[-1]


def test_empty_body_and_invalid_framing():
    assert parse_request(1, "norm:1", 0, b"GET / HTTP/1.1\r\n\r\n").payload == b""
    with pytest.raises(ValueError, match="Malformed"):
        parse_request(2, "norm:2", 0, b"incomplete")
