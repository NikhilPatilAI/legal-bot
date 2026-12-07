"""Optional retrieval stages (reranking, hybrid, embedding scoring), the JSON
section retriever, the extraction cache binding and the prompt contract.
All fixture text is synthetic, not a statement of law."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from legal_bot.generation.azure_openai import LEGAL_ASSISTANT_SYSTEM_PROMPT, EmbedResult
from legal_bot.ingestion.document_extractor import ExtractedDocument, assert_extraction_source
from legal_bot.retrieval.hybrid_retriever import HybridRetriever, cosine, encode_vector
from legal_bot.retrieval.legal_section_json_retriever import LegalSectionJsonRetriever
from legal_bot.retrieval.reranking import (
    EmbeddingScorer,
    FileVectorCache,
    RerankingRetriever,
    passage_windows,
)
from legal_bot.types import RagCorpusStatus, RagEvidence, RagQueryInput


def evidence(chunk_id: str, text: str = '', page: int = 1) -> RagEvidence:
    return RagEvidence(
        chunk_id=chunk_id,
        document_id=f'doc_{chunk_id}',
        title='Fixture',
        authority='fixture',
        section_identifier=f'Page {page}',
        section_heading=None,
        page_start=page,
        page_end=page,
        official_source_url=None,
        effective_date=None,
        retrieval_date='2026-12-04T00:00:00.000Z',
        sha256='a' * 64,
        legal_status='unknown',
        text=text,
        score=1,
    )


class ListRetriever:
    def __init__(self, items: list[RagEvidence]) -> None:
        self.items = items
        self.queries: list[RagQueryInput] = []

    def status(self) -> RagCorpusStatus:
        return RagCorpusStatus(state='ready', index_schema_version='x', last_successful_ingestion_at=None)

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        self.queries.append(query)
        return self.items


class WidgetScorer:
    """Scores a passage by how often "widget" occurs in it."""

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls += 1
        return [float(text.count('widget')) for text in passages]


QUERY = RagQueryInput(question='widget renewal period', legal_category='all', result_limit=2)


# --- reranking -------------------------------------------------------------


def test_asks_the_base_for_more_candidates_then_keeps_the_best_few() -> None:
    inner = ListRetriever(
        [evidence('a', 'nothing relevant'), evidence('b', 'widget widget widget'), evidence('c', 'widget')]
    )
    results = RerankingRetriever(inner, WidgetScorer(), candidates=50).search(QUERY)
    assert inner.queries[0].result_limit == 50
    assert [item.chunk_id for item in results] == ['b', 'c']


def test_keeps_bm25_order_for_ties() -> None:
    inner = ListRetriever([evidence('a', 'widget'), evidence('b', 'widget'), evidence('c', 'none')])
    assert [item.chunk_id for item in RerankingRetriever(inner, WidgetScorer()).search(QUERY)] == ['a', 'b']


def test_scores_a_long_page_by_its_best_window() -> None:
    long = f'{"filler text " * 200} widget widget'
    inner = ListRetriever([evidence('long', long), evidence('short', 'widget')])
    results = RerankingRetriever(inner, WidgetScorer(), window_characters=600).search(QUERY)
    assert results[0].chunk_id == 'long'


def test_returns_no_evidence_without_scoring_when_the_base_declines() -> None:
    scorer = WidgetScorer()
    assert RerankingRetriever(ListRetriever([]), scorer).search(QUERY) == []
    assert scorer.calls == 0


def test_passage_windows_cover_the_whole_text() -> None:
    text = 'x' * 2_500
    windows = passage_windows(text, 1_000, 200)
    assert len(windows) == 3
    assert all(len(window) <= 1_000 for window in windows)
    assert len(''.join(windows)) >= len(text)


MODEL = Path('data/models/Xenova/ms-marco-MiniLM-L-6-v2/onnx/model_int8.onnx')


@pytest.mark.skipif(not MODEL.exists(), reason='needs the local cross-encoder model files')
def test_cross_encoder_scores_an_answering_passage_higher() -> None:
    pytest.importorskip('onnxruntime')
    from legal_bot.retrieval.reranking import CrossEncoderScorer  # noqa: PLC0415

    relevant, irrelevant = CrossEncoderScorer().score(
        'How many designated partners must a limited liability partnership have?',
        [
            'Every limited liability partnership shall have at least two designated partners who are individuals.',
            'The Registrar shall publish the notice in the Official Gazette within thirty days.',
        ],
    )
    assert relevant > irrelevant


# --- embedding scorer ------------------------------------------------------


class FakeEmbedder:
    """Each text becomes [count of "widget", count of "fee", 1]."""

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def __call__(self, texts: Sequence[str]) -> EmbedResult:
        self.embedded.extend(texts)
        vectors = [np.array([text.count('widget'), text.count('fee'), 1], dtype=np.float32) for text in texts]
        return EmbedResult(vectors, len(' '.join(texts).split(' ')))


def test_embedding_scorer_ranks_by_cosine_similarity() -> None:
    widget, fee = EmbeddingScorer(FakeEmbedder(), FileVectorCache(None)).score(
        'widget widget', ['widget renewal', 'fee schedule']
    )
    assert widget > fee


def test_embedding_scorer_embeds_each_distinct_text_once() -> None:
    embed = FakeEmbedder()
    scorer = EmbeddingScorer(embed, FileVectorCache(None))
    scorer.score('widget', ['a widget', 'a widget', 'a fee'])
    scorer.score('widget', ['a widget', 'a fee'])
    assert sorted(embed.embedded) == ['a fee', 'a widget', 'widget']


def test_embedding_scorer_counts_the_reported_tokens() -> None:
    scorer = EmbeddingScorer(FakeEmbedder(), FileVectorCache(None))
    scorer.score('widget fee', ['one two three'])
    assert scorer.tokens == 5


def test_file_vector_cache_keeps_vectors_between_runs(tmp_path: Path) -> None:
    path = tmp_path / 'cache.jsonl'
    before = EmbeddingScorer(FakeEmbedder(), FileVectorCache(path)).score('widget', ['a widget', 'a fee fee'])
    embed = FakeEmbedder()
    after = EmbeddingScorer(embed, FileVectorCache(path)).score('widget', ['a widget', 'a fee fee'])
    assert embed.embedded == []
    assert after == before


# --- hybrid retrieval ------------------------------------------------------


@pytest.fixture(scope='module')
def hybrid_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp('hybrid') / 'index.sqlite'
    database = sqlite3.connect(path)
    database.executescript(
        'CREATE TABLE corpus_chunks (chunk_id TEXT PRIMARY KEY, document_id TEXT, title TEXT, authority TEXT, '
        'legal_category TEXT, page_start INTEGER, page_end INTEGER, text TEXT, effective_date TEXT, '
        'final_pdf_url TEXT, official_landing_url TEXT, source_sha256 TEXT);'
        'CREATE TABLE chunk_embeddings (chunk_id TEXT PRIMARY KEY, vector BLOB NOT NULL);'
    )
    pages = [
        ('keyword-page', 1, 'Designated partners must file the annual statement.', [1, 0, 0]),
        ('semantic-page', 2, 'Every partnership needs at least two nominated individuals.', [0, 1, 0]),
        ('other-page', 3, 'Unrelated provision about seals.', [0, 0, 1]),
    ]
    for chunk_id, page, text, vector in pages:
        database.execute(
            "INSERT INTO corpus_chunks VALUES (?, 'doc-1', 'Synthetic Act', 'Fixture', 'llp', ?, ?, ?, NULL, "
            "'https://indiacode.gov.in/x.pdf', NULL, ?)",
            (chunk_id, page, page, text, 'a' * 64),
        )
        database.execute(
            'INSERT INTO chunk_embeddings VALUES (?, ?)', (chunk_id, encode_vector(np.array(vector, np.float32)))
        )
    database.commit()
    database.close()
    return path


LLP = RagQueryInput(question='How many designated partners does an LLP need?', legal_category='all', result_limit=2)


def towards_semantic_page(texts: Sequence[str]) -> list[np.ndarray]:
    return [np.array([0, 1, 0], dtype=np.float32) for _ in texts]


def test_hybrid_adds_a_page_found_only_by_semantic_search(hybrid_index: Path) -> None:
    retriever = HybridRetriever(ListRetriever([evidence('keyword-page')]), hybrid_index, towards_semantic_page)
    results = retriever.search(LLP)
    assert [item.chunk_id for item in results] == ['keyword-page', 'semantic-page']
    assert results[1].section_identifier == 'Page 2'
    assert results[1].official_source_url == 'https://indiacode.gov.in/x.pdf'


def test_hybrid_ranks_a_page_found_by_both_searches_first(hybrid_index: Path) -> None:
    keyword = ListRetriever([evidence('other-page', page=3), evidence('semantic-page', page=2)])
    assert HybridRetriever(keyword, hybrid_index, towards_semantic_page).search(LLP)[0].chunk_id == 'semantic-page'


def test_hybrid_keeps_the_out_of_scope_refusal(hybrid_index: Path) -> None:
    embedded: list[str] = []

    def embed(texts: Sequence[str]) -> list[np.ndarray]:
        embedded.extend(texts)
        return towards_semantic_page(texts)

    assert HybridRetriever(ListRetriever([]), hybrid_index, embed).search(LLP) == []
    assert embedded == []


def test_cosine_similarity() -> None:
    assert cosine(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1)
    assert cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0)


# --- JSON section retriever ------------------------------------------------


def section(number: str, heading: str, text: str) -> dict[str, object]:
    return {
        'chunkId': f'chunk_{number.ljust(32, "0")}',
        'documentId': 'legal_aaaaaaaaaaaaaaaaaaaaaaaa',
        'actOrRegulation': 'The Companies Act, 2013',
        'chapter': 'CHAPTER TEST',
        'part': None,
        'sectionNumber': number,
        'sectionHeading': heading,
        'subsection': None,
        'clause': None,
        'pageStart': 1,
        'pageEnd': 1,
        'text': f'Section {number} — {heading}\n{text}',
        'effectiveDate': None,
        'legalStatus': 'unknown',
        'authority': 'technology_development_board',
        'officialSourceUrl': 'https://www.tdb.gov.in/example.pdf',
        'sha256': 'a' * 64,
        'parentChunkId': None,
        'crossReferences': [],
    }


@pytest.fixture
def json_retriever(tmp_path: Path) -> LegalSectionJsonRetriever:
    path = tmp_path / 'chunks.json'
    corpus = {
        'schemaVersion': 'legal-sections-v2',
        'documentId': 'legal_aaaaaaaaaaaaaaaaaaaaaaaa',
        'sourceSha256': 'a' * 64,
        'chunks': [
            section('149', 'Company to have Board of Directors', 'Every company shall have a Board of Directors.'),
            section('173', 'Meetings of Board', 'Every company shall hold its first Board meeting within thirty days.'),
            section('188', 'Related party transactions', 'Specified related party contracts require Board consent.'),
        ],
    }
    path.write_text(json.dumps(corpus), encoding='utf-8', newline='\n')
    return LegalSectionJsonRetriever.open(path, '2026-09-01T12:54:17.027Z')


@pytest.mark.parametrize(
    ('question', 'expected'),
    [
        ('What does Section 188 cover?', '188'),
        ('Explain Section 173 simply', '173'),
        ('What is the requirement under Section 149?', '149'),
    ],
)
def test_json_retriever_ranks_a_direct_section_first(
    json_retriever: LegalSectionJsonRetriever, question: str, expected: str
) -> None:
    query = RagQueryInput(question=question, legal_category='corporate', result_limit=3)
    assert json_retriever.search(query)[0].section_identifier == expected


def test_json_retriever_ranks_heading_matches_with_citation_metadata(
    json_retriever: LegalSectionJsonRetriever,
) -> None:
    query = RagQueryInput(question='related party transactions', legal_category='corporate', result_limit=3)
    first = json_retriever.search(query)[0]
    assert (first.section_identifier, first.sha256, first.legal_status) == ('188', 'a' * 64, 'unknown')


# --- cached extraction binding ---------------------------------------------

CACHED = ExtractedDocument.model_validate(
    {
        'schemaVersion': '1.0.0',
        'documentId': f'legal_{"a" * 24}',
        'sourceSha256': 'b' * 64,
        'extractor': 'pdfjs-dist',
        'extractedAt': '2026-09-10T00:00:00Z',
        'pageCount': 1,
        'status': 'extracted',
        'pages': [
            {
                'pageNumber': 1,
                'text': 'Synthetic',
                'textCharacterCount': 9,
                'extractionMethod': 'embedded_text',
                'confidence': None,
            }
        ],
        'warnings': [],
    }
)


def test_accepts_only_the_requested_document_and_checksum() -> None:
    assert_extraction_source(CACHED, CACHED.document_id, CACHED.source_sha256)
    with pytest.raises(ValueError, match='identity'):
        assert_extraction_source(CACHED, f'legal_{"c" * 24}', CACHED.source_sha256)
    with pytest.raises(ValueError, match='identity'):
        assert_extraction_source(CACHED, CACHED.document_id, 'd' * 64)


# --- the system prompt's capability contract -------------------------------


@pytest.mark.parametrize(
    'capability',
    [
        'trademark and compliance guidance',
        'GST and ROC questions',
        'contract or agreement explanation',
        'document summarization',
        'legal draft templates',
        'compliance reminder or workflow checklists',
    ],
)
def test_keeps_the_requested_capability(capability: str) -> None:
    assert capability in LEGAL_ASSISTANT_SYSTEM_PROMPT


def test_requires_grounded_drafts_abstention_and_reminder_disclosure() -> None:
    for phrase in (
        'Use only the supplied corpus evidence for legal claims',
        'Draft for professional review',
        'LEGALBOT_ABSTAIN:',
        'does not schedule or send persistent reminders',
    ):
        assert phrase in LEGAL_ASSISTANT_SYSTEM_PROMPT
    assert '—' not in LEGAL_ASSISTANT_SYSTEM_PROMPT
