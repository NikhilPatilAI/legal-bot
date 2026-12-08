"""The free answer pipeline (extract composer + claim verifier) gives the same
answers, citations, warnings and confidence as the TypeScript version."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from legal_bot.errors import AppError
from legal_bot.jsonable import to_json
from legal_bot.rag_service import DeterministicExtractComposer, LegalRagService, RagRetriever
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.retrieval.legal_section_json_retriever import LegalSectionJsonRetriever
from legal_bot.retrieval.provision_expansion_retriever import ProvisionExpansionRetriever
from legal_bot.retrieval.provision_graph import ProvisionGraph
from legal_bot.service_factory import SECTIONS_RETRIEVED_AT
from legal_bot.temporal.historical_provision_store import HistoricalProvisionStore
from legal_bot.types import RagQueryInput
from legal_bot.verification.claim_verifier import DeterministicClaimVerifier
from tests.python.golden import load

ROOT = Path(__file__).resolve().parents[2]


def replay(retriever: RagRetriever, cases: list[dict[str, Any]], history: Any = None) -> list[str]:
    service = LegalRagService(
        retriever, DeterministicExtractComposer(), 600_000, DeterministicClaimVerifier(), 0.5, history
    )

    async def answer(item: dict[str, Any]) -> Any:
        given = item['input']
        query = RagQueryInput(
            question=given['question'],
            legal_category=given['legalCategory'],
            jurisdiction=given['jurisdiction'],
            result_limit=given['resultLimit'],
            as_of_date=given.get('asOfDate'),
        )
        try:
            return {'input': given, 'result': to_json(await service.query(query, 'golden'))}
        except AppError as error:
            return {'input': given, 'error': error.code}

    found = []
    for item in cases:
        actual = asyncio.run(answer(item))
        if actual != item:
            found.append(f'{item["input"]["question"][:70]!r} (limit {item["input"]["resultLimit"]})')
    return found


def test_sections_pipeline_matches_typescript() -> None:
    sections = ROOT / 'data' / 'sections' / 'companies-act-2013.sections.json'
    retriever = ProvisionExpansionRetriever(
        LegalSectionJsonRetriever.open(sections, SECTIONS_RETRIEVED_AT),
        ProvisionGraph.from_file(sections),
        SECTIONS_RETRIEVED_AT,
    )
    history = HistoricalProvisionStore.from_file(
        ROOT / 'data' / 'history' / 'companies-act-2013.history.json', 'primary_source_verified'
    )
    cases = load('service-sections')
    assert len(cases) > 100
    found = replay(retriever, cases, history)
    assert found[:5] == [], f'{len(found)} of {len(cases)} differ'


@pytest.mark.parametrize(
    ('name', 'index'),
    [('sample', 'data/index/legal-bot.sqlite'), ('full', 'data/index/full-corpus-index.sqlite')],
)
def test_index_pipeline_matches_typescript(name: str, index: str) -> None:
    golden = ROOT / 'reports' / f'golden-service-{name}.json'
    if not golden.exists() or not (ROOT / index).exists():
        pytest.skip('index or recorded answers not present')
    cases = json.loads(golden.read_text(encoding='utf-8'))
    found = replay(CorpusIndexRetriever(ROOT / index, 'golden'), cases)
    assert found[:5] == [], f'{len(found)} of {len(cases)} differ'
