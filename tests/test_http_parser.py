import pytest

from src.preprocessing.http_parser import parse_http


def test_absolute_target_repeated_query_and_header_fields():
    raw = (
        b"POST http://example.invalid/a/b?x=1&x=&empty&x=%2f HTTP/1.1\r\n"
        b"content-TYPE: application/x-www-form-urlencoded\r\nX-Tag: a\r\nX-Tag: b\r\n\r\n"
        b"key=hello+world"
    )
    request = parse_http(raw)
    assert request.method == b"POST"
    assert request.version == b"HTTP/1.1"
    assert request.path == b"/a/b"
    assert request.target.endswith(b"?x=1&x=&empty&x=%2f")
    assert request.base_target == b"http://example.invalid/a/b"
    assert [(p.name, p.value) for p in request.query_parameters] == [
        (b"x", b"1"),
        (b"x", b""),
        (b"empty", None),
        (b"x", b"%2f"),
    ]
    assert request.headers[-2:] == ((b"X-Tag", b" a"), (b"X-Tag", b" b"))
    assert request.content_types == (b"application/x-www-form-urlencoded",)
    assert request.body == b"key=hello+world"


@pytest.mark.parametrize(
    ("target", "path", "query"),
    [
        (b"/", b"/", None),
        (b"/item?", b"/item", b""),
        (b"*", b"*", None),
        (b"http://example.invalid", b"", None),
        (b"/\xff", b"/\xff", None),
    ],
)
def test_empty_body_and_byte_preservation(target, path, query):
    request = parse_http(b"GET " + target + b" HTTP/1.0\n\n")
    assert (request.path, request.query, request.body) == (path, query, b"")


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"GET / HTTP/1.1",
        b"GET bad target HTTP/1.1\n\n",
        b"GET / HTTP/1.1\r\nIllegal header\r\n\r\n",
    ],
)
def test_rejects_malformed_requests(raw):
    with pytest.raises(ValueError, match="malformed_http_framing"):
        parse_http(raw)


def test_request_size_limit_never_truncates():
    raw = b"GET / HTTP/1.1\r\n\r\n"
    assert parse_http(raw, len(raw)).target == b"/"
    with pytest.raises(ValueError, match="request_too_large"):
        parse_http(raw, len(raw) - 1)
