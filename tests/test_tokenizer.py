from src.preprocessing.http_parser import parse_http
from src.preprocessing.tokenizer import tokenize


def test_literal_component_scopes_order_and_empty_values():
    request = parse_http(
        b"POST /a//B?x=1&&x=1&x=&bare HTTP/1.1\r\n\r\nkey=a=b+%2f;z=\xff",
    )
    tokens = tokenize(request)
    assert tokens[:7] == (
        "target:base:/a//B",
        "path:delimiter:/",
        "path:part:a",
        "path:delimiter:/",
        "path:delimiter:/",
        "path:part:B",
        "query:delimiter:?",
    )
    assert tokens.count("query:pair:x=1") == 2
    assert "query:empty_segment" in tokens
    assert "query:value:" in tokens
    assert "query:bare:bare" in tokens
    assert "body:pair:key=a=b+%2f;z=ÿ" in tokens
    assert tokenize(request) == tokens


def test_default_excludes_all_headers_and_method():
    a = parse_http(b"GET /a HTTP/1.1\r\nContent-Type: text/plain\r\n\r\n")
    b = parse_http(b"POST /a HTTP/1.0\r\nCookie: example\r\n\r\n")
    assert tokenize(a) == tokenize(b)
    assert tokenize(a, include_method=True)[0] == "method:GET"
    assert tokenize(b, include_method=True)[0] == "method:POST"
