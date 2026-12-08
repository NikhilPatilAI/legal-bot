"""Loads the outputs recorded from the TypeScript implementation (tests/golden)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

GOLDEN = Path(__file__).resolve().parents[1] / 'golden'


def load(name: str) -> Any:
    with gzip.open(GOLDEN / f'{name}.json.gz', 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def mismatches(cases: list[dict[str, Any]], key: str, compute: Any, limit: int = 5) -> list[str]:
    """The first few inputs where the Python result differs from the recorded one."""
    found: list[str] = []
    for case in cases:
        actual = compute(case['input'])
        if actual != case[key]:
            found.append(f'{key}({case["input"][:80]!r}) = {actual!r}, expected {case[key]!r}')
            if len(found) >= limit:
                break
    return found
