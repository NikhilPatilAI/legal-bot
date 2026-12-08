"""The verifier's text functions return exactly what the TypeScript version did."""

import pytest

from legal_bot.verification import claim_verifier as cv
from tests.python.golden import load, mismatches

CASES = load('text')

FUNCTIONS = {
    'contentTokens': cv.content_tokens,
    'extractNumbers': cv.extract_numbers,
    'isNegated': cv.is_negated,
    'modality': cv.modality,
    'extractCitedSections': cv.extract_cited_sections,
    'extractQuotations': cv.extract_quotations,
    'clauses': cv.clauses,
    'cleanStatuteText': cv.clean_statute_text,
    'claims': lambda text: cv.extract_claims(text, 25),
}


@pytest.mark.parametrize('key', FUNCTIONS)
def test_matches_typescript(key: str) -> None:
    assert len(CASES) > 5_000
    assert mismatches(CASES, key, FUNCTIONS[key]) == []


def test_pairs_match_typescript() -> None:
    found = []
    for pair in load('pairs'):
        actual = (
            cv.verbatim_copy(pair['claim'], [pair['passage']]),
            cv.substitutes_term(pair['claim'], pair['passage']),
            cv.page_names_section(pair['passage'], str((pair['index'] % 200) + 1)),
        )
        expected = (pair['verbatimCopy'], pair['substitutesTerm'], pair['pageNamesSection'])
        if actual != expected:
            found.append((pair['claim'][:80], actual, expected))
    assert found[:5] == []
