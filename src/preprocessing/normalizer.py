"""Represent opaque request bytes losslessly without decoding URL escapes."""

from src.data.equivalence import PERCENT_ESCAPE

BYTE_TEXT_ENCODING = "latin-1"


def byte_text(value: bytes) -> str:
    """Map each byte to its same-valued Unicode code point for ASCII-safe JSON."""
    return value.decode(BYTE_TEXT_ENCODING)


def encoding_indicators(target: bytes, body: bytes) -> dict[str, bool]:
    parts = (target, body)
    return {
        "valid_percent_escape": any(PERCENT_ESCAPE.search(value) for value in parts),
        "unmatched_percent": any(b"%" in PERCENT_ESCAPE.sub(b"", value) for value in parts),
        "plus_sign": any(b"+" in value for value in parts),
        "non_ascii_bytes": any(not value.isascii() for value in parts),
        "ascii_whitespace": any(any(byte in b" \t\r\n\v\f" for byte in value) for value in parts),
    }
