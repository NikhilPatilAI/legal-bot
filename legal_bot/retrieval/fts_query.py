"""Builds a safe SQLite FTS5 MATCH expression from free text.

Every term is quoted (no FTS operators can be injected), prefix-matched and
de-duplicated; question words that carry no legal meaning are dropped.
"""

from __future__ import annotations

from typing import Literal

from legal_bot.jsregex import js_re, lower, matches, nfkc

SEARCH_STOP_WORDS = frozenset(
    [
        'about',
        'according',
        'and',
        'are',
        'does',
        'evidence',
        'explain',
        'for',
        'from',
        'give',
        'how',
        'into',
        'key',
        'list',
        'main',
        'materials',
        'me',
        'of',
        'should',
        'state',
        'steps',
        'the',
        'this',
        'under',
        'what',
        'when',
        'where',
        'which',
        'with',
    ]
)


def build_fts_query(query: str, operator: Literal['AND', 'OR'] = 'AND') -> str:
    tokens = [
        token
        for token in matches(js_re(r'[\p{L}\p{N}]{2,}', 'gu'), nfkc(query))
        if lower(token) not in SEARCH_STOP_WORDS
    ][:20]
    if not tokens:
        raise ValueError('Query contains no searchable terms')
    unique = dict.fromkeys(lower(token) for token in tokens)
    return f' {operator} '.join(f'"{token.replace(chr(34), chr(34) * 2)}"*' for token in unique)
