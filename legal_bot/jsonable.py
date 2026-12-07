"""Dataclasses to JSON with the camelCase field names of the public API."""

from __future__ import annotations

import dataclasses
from typing import Any


def camel(name: str) -> str:
    head, *rest = name.split('_')
    return head + ''.join(part[:1].upper() + part[1:] for part in rest)


def to_json(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {camel(field.name): to_json(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {key: to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    return value


def js_values(value: Any) -> Any:
    """Floats with integral values as ints, so JSON matches JavaScript's (12, not 12.0)."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        return int(value)
    if isinstance(value, dict):
        return {key: js_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [js_values(item) for item in value]
    return value


def dumps(value: Any, indent: int | None = None) -> str:
    """JSON as JavaScript's JSON.stringify writes it."""
    import json

    separators = (',', ': ') if indent else (',', ':')
    return json.dumps(js_values(to_json(value)), ensure_ascii=False, indent=indent, separators=separators)
