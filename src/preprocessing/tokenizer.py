"""Deterministic URL and payload features for the paper-aligned experiment."""

from src.preprocessing.http_parser import HTTPRequest, Parameter, parse_parameters
from src.preprocessing.normalizer import byte_text


def parameter_tokens(scope: str, items: tuple[Parameter, ...]) -> list[str]:
    tokens = []
    for index, parameter in enumerate(items):
        if index:
            tokens.append(f"{scope}:delimiter:&")
        if not parameter.raw:
            tokens.append(f"{scope}:empty_segment")
        elif parameter.value is None:
            tokens.append(f"{scope}:bare:{byte_text(parameter.name)}")
        else:
            tokens.extend(
                (
                    f"{scope}:pair:{byte_text(parameter.raw)}",
                    f"{scope}:name:{byte_text(parameter.name)}",
                    f"{scope}:value:{byte_text(parameter.value)}",
                )
            )
    return tokens


def tokenize(request: HTTPRequest, *, include_method: bool = False) -> tuple[str, ...]:
    tokens = [f"target:base:{byte_text(request.base_target)}"]
    if include_method:
        tokens.insert(0, f"method:{byte_text(request.method)}")
    if request.path:
        for index, part in enumerate(request.path.split(b"/")):
            if index:
                tokens.append("path:delimiter:/")
            if part:
                tokens.append(f"path:part:{byte_text(part)}")
    if request.query is not None:
        tokens.append("query:delimiter:?")
        tokens.extend(parameter_tokens("query", request.query_parameters))
    tokens.extend(parameter_tokens("body", parse_parameters(request.body)))
    return tuple(tokens)
