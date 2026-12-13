from src.preprocessing.normalizer import byte_text, encoding_indicators


def test_latin1_mapping_roundtrips_all_byte_values_and_preserves_syntax():
    payload = bytes(range(256)) + b"%2f%25%2520+ MiXeD"
    assert byte_text(payload).encode("latin-1") == payload
    assert byte_text(b"%2f+%2520") == "%2f+%2520"


def test_encoding_indicators_do_not_decode_bytes():
    assert encoding_indicators(b"/%2F?q=+%ZZ", b"b=\xff \t") == {
        "valid_percent_escape": True,
        "unmatched_percent": True,
        "plus_sign": True,
        "non_ascii_bytes": True,
        "ascii_whitespace": True,
    }
    assert not any(encoding_indicators(b"/plain", b"").values())
