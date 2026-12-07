"""The retrieval helpers return exactly what the TypeScript version did."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from legal_bot.jsregex import js_re, matches
from legal_bot.questions import extract_section
from legal_bot.retrieval import corpus_index_retriever as cir
from legal_bot.retrieval.fts_query import build_fts_query
from legal_bot.retrieval.legal_category import infer_legal_categories, infer_legal_category
from legal_bot.retrieval.version_family import instrument_families, instrument_family
from tests.python.golden import load, mismatches

CASES = load('text')


def attempt(compute: Any) -> Any:
    try:
        return compute()
    except ValueError as error:
        return {'error': str(error)}


FUNCTIONS = {
    'ftsAnd': lambda text: attempt(lambda: build_fts_query(text, 'AND')),
    'ftsOr': lambda text: attempt(lambda: build_fts_query(text, 'OR')),
    'legalCategory': infer_legal_category,
    'legalCategories': infer_legal_categories,
    'instrumentNames': cir.instrument_names,
    'instrumentNamesParentheses': lambda text: cir.instrument_names(text, parentheses=True),
    'definedTermAsked': cir.defined_term_asked,
    'extractSection': extract_section,
    'textQuality': cir.text_quality,
}


@pytest.mark.parametrize('key', FUNCTIONS)
def test_matches_typescript(key: str) -> None:
    assert mismatches(CASES, key, FUNCTIONS[key]) == []


def test_heading_match() -> None:
    found = []
    pairs = load('pairs')
    for position, pair in enumerate(pairs):
        # The exporter wrote three variants per sentence and took the words
        # from the unchanged sentence, the first of the three.
        original = pairs[position - position % 3]['claim']
        words = set(matches(js_re(r'[a-z]{4,}', 'gu'), original.lower()))
        actual = cir.heading_match(pair['passage'], words)
        if actual != pair['headingMatch']:
            found.append((pair['claim'][:60], actual, pair['headingMatch']))
    assert found[:5] == []


def family_mismatches(rows: list[dict[str, Any]]) -> list[Any]:
    grouped = instrument_families((row['documentId'], row['title']) for row in rows)
    found = []
    for row in rows:
        version = cir.document_version(row['title'], row['path'])
        actual = (version.family, version.date, instrument_family(row['title']), grouped[row['documentId']])
        expected = (
            row['documentVersion']['family'],
            row['documentVersion'].get('date'),
            row['instrumentFamily'],
            row['instrumentFamilies'],
        )
        if actual != expected:
            found.append((row['title'], actual, expected))
    return found[:5]


def test_families_sample() -> None:
    assert family_mismatches(load('families-sample')) == []


FULL = Path(__file__).resolve().parents[2] / 'reports' / 'golden-families-full.json'


@pytest.mark.skipif(not FULL.exists(), reason='the full index is private')
def test_families_full_index() -> None:
    rows = json.loads(FULL.read_text(encoding='utf-8'))
    assert len(rows) > 1_000
    assert family_mismatches(rows) == []
