"""Parse reconstructed HTTP/1.x captures without interpreting body content."""

import re
from dataclasses import dataclass

from src.data.validator import split_http_capture

ABSOLUTE_PREFIX = re.compile(rb"[A-Za-z][A-Za-z0-9+.-]*://")
DEFAULT_MAX_REQUEST_BYTES = 65536


@dataclass(frozen=True)
class Parameter:
    raw: bytes
    name: bytes
    value: bytes | None


@dataclass(frozen=True)
class HTTPRequest:
    method: bytes
    target: bytes
    base_target: bytes
    path: bytes
    query: bytes | None
    version: bytes
    headers: tuple[tuple[bytes, bytes], ...]
    body: bytes

    @property
    def query_parameters(self) -> tuple[Parameter, ...]:
        return parse_parameters(self.query or b"")

    @property
    def content_types(self) -> tuple[bytes, ...]:
        return tuple(
            value.strip(b" \t") for name, value in self.headers if name.lower() == b"content-type"
        )


def parse_parameters(value: bytes) -> tuple[Parameter, ...]:
    if not value:
        return ()
    result = []
    for component in value.split(b"&"):
        name, separator, data = component.partition(b"=")
        result.append(Parameter(component, name, data if separator else None))
    return tuple(result)


def parse_http(raw: bytes, max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES) -> HTTPRequest:
    if len(raw) > max_request_bytes:
        raise ValueError("request_too_large")
    framed = split_http_capture(raw)
    if framed is None:
        raise ValueError("malformed_http_framing")
    line, headers, body = framed
    method, target, version = line.split(b" ")
    base, separator, query = target.partition(b"?")
    prefix = ABSOLUTE_PREFIX.match(base)
    if prefix:
        slash = base.find(b"/", prefix.end())
        path = base[slash:] if slash != -1 else b""
    else:
        path = base
    return HTTPRequest(
        method, target, base, path, query if separator else None, version, headers, body
    )
