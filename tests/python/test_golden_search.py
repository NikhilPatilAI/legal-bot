"""The index retriever returns the same pages, order, scores and labels as the
TypeScript version. The indexes are not in the repository, so these tests run
only where they exist. The expected results were recorded with
scripts/export-golden-search.ts, which was removed with the TypeScript code
(it is in the git history, commit 26fdb2b)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.types import RagQueryInput

ROOT = Path(__file__).resolve().parents[2]
CONFIGURATIONS: dict[str, dict[str, Any]] = {
    'default': {},
    'main': {'named_scope': False, 'fallback': None},
    'a': {'multi_area': True},
    'r1': {'version_families': 'instrument'},
}


@pytest.mark.parametrize(
    ('name', 'index'),
    [('sample', 'data/index/legal-bot.sqlite'), ('full', 'data/index/full-corpus-index.sqlite')],
)
def test_search_matches_typescript(name: str, index: str) -> None:
    golden = ROOT / 'reports' / f'golden-search-{name}.json'
    if not golden.exists() or not (ROOT / index).exists():
        pytest.skip('index or recorded results not present')
    expected = json.loads(golden.read_text(encoding='utf-8'))
    retrievers = {
        configuration: CorpusIndexRetriever(ROOT / index, 'golden', **options)
        for configuration, options in CONFIGURATIONS.items()
    }
    found = []
    for case in expected:
        evidence = retrievers[case['configuration']].search(
            RagQueryInput(question=case['question'], result_limit=case['resultLimit'])
        )
        actual = [[item.chunk_id, item.section_identifier, item.score, item.official_source_url] for item in evidence]
        if actual != case['evidence']:
            found.append((case['configuration'], case['question'][:80], case['resultLimit']))
    assert len(expected) > 100
    assert found[:5] == [], f'{len(found)} of {len(expected)} differ'
