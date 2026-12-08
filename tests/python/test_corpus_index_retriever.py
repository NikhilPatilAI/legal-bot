"""CorpusIndexRetriever over a synthetic index in the full-corpus table layout.
The fixture text is not a statement of any real law."""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from legal_bot.config import load_config
from legal_bot.rag_service import DeterministicExtractComposer, LegalRagService
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever, text_quality
from legal_bot.service_factory import create_rag_service
from legal_bot.types import RagQueryInput

BUILT_AT = '2026-09-02T11:52:00.000Z'
DOCUMENTS = [
    (
        'gst',
        'Fixture GST circular',
        'Every registered supplier shall display the GST registration certificate at the principal place of business and at every additional place of business under this fixture circular.',
    ),
    (
        'gst',
        'Fixture GST Hindi notice',
        'जीएसटी पंजीकरण प्रमाणपत्र प्रत्येक व्यापार स्थल पर प्रदर्शित किया जाएगा और यह नियम सभी पंजीकृत आपूर्तिकर्ताओं पर लागू होता है GST registration',
    ),
    ('gst', 'Fixture GST short page', 'GST registration certificate page 4'),
    # Two consolidations of one rule set whose titles the old rule did not group.
    (
        'gst',
        '15102020_CGST-Rules-2017-Part-A-Rules.pdf',
        'Every widget levy return is filed quarterly by each fixture dealer in the fixture form.',
    ),
    (
        'gst',
        'CGST Rules, 2017 as amended upto 01.01.2022 (Part-A Rules)',
        'Every widget levy return is filed quarterly by each fixture dealer in the fixture form.',
    ),
    # A named instrument whose text uses no legal-area keyword.
    (
        'companies',
        'The Fixture (Widget Licensing) Rules, 2020',
        'Every widget licence shall be renewed not later than ninety days before it expires, on payment of the renewal fee stated in the schedule to these fixture rules.',
    ),
]
WIDGET_RULES = 'The Fixture (Widget Licensing) Rules, 2020'


@pytest.fixture(scope='module')
def database_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp('corpus') / 'fixture.sqlite'
    database = sqlite3.connect(path)
    database.executescript(
        """
        CREATE TABLE corpus_documents (source_sha256 TEXT PRIMARY KEY, document_id TEXT NOT NULL, title TEXT NOT NULL, relative_file_path TEXT NOT NULL);
        CREATE TABLE corpus_chunks (
          chunk_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL, document_id TEXT NOT NULL,
          title TEXT NOT NULL, authority TEXT NOT NULL, legal_category TEXT NOT NULL,
          page_start INTEGER NOT NULL, page_end INTEGER NOT NULL, text TEXT NOT NULL,
          content_kind TEXT NOT NULL, effective_date TEXT, final_pdf_url TEXT, official_landing_url TEXT);
        CREATE VIRTUAL TABLE corpus_chunks_fts USING fts5(chunk_id UNINDEXED, title, text, authority, legal_category, document_type);
        """
    )
    for count, (category, title, text) in enumerate(DOCUMENTS, start=1):
        sha = (str(count) * 64)[:64]
        document_id = f'legal_{(str(count) * 24)[:24]}'
        database.execute(
            'INSERT INTO corpus_documents VALUES (?, ?, ?, ?)', (sha, document_id, title, f'04-gst/fixture-{count}.pdf')
        )
        database.execute(
            'INSERT INTO corpus_chunks VALUES (?, ?, ?, ?, ?, ?, 3, 3, ?, ?, NULL, ?, NULL)',
            (
                f'chunk_{count}',
                sha,
                document_id,
                title,
                'fixture authority',
                category,
                text,
                'page_text',
                'https://www.cbic-gst.gov.in/fixture.pdf',
            ),
        )
        database.execute(
            'INSERT INTO corpus_chunks_fts VALUES (?, ?, ?, ?, ?, NULL)',
            (f'chunk_{count}', title, text, 'fixture authority', category),
        )
    database.commit()
    database.close()
    return path


@pytest.fixture
def retriever(database_path: Path) -> Iterator[CorpusIndexRetriever]:
    opened = CorpusIndexRetriever(database_path, BUILT_AT)
    yield opened
    opened.close()


def query(
    question: str = 'Where must a GST registered supplier display the registration certificate?',
) -> RagQueryInput:
    return RagQueryInput(question=question, legal_category='all', result_limit=3)


def titles_for(database_path: Path, question: str, **options: Any) -> list[str]:
    opened = CorpusIndexRetriever(database_path, BUILT_AT, **options)
    try:
        return [item.title for item in opened.search(query(question))]
    finally:
        opened.close()


def test_plain_citations_with_the_document_title_and_no_qualification_label(retriever: CorpusIndexRetriever) -> None:
    results = retriever.search(query())
    assert results[0].title == 'Fixture GST circular'
    assert all(item.section_heading is None for item in results)
    assert 'qualif' not in ' '.join(retriever.status().limitations).lower()


def test_drops_hindi_dominant_and_near_empty_chunks(retriever: CorpusIndexRetriever) -> None:
    titles = [item.title for item in retriever.search(query())]
    assert titles[0] == 'Fixture GST circular'
    assert 'Fixture GST Hindi notice' not in titles
    assert 'Fixture GST short page' not in titles


def test_no_evidence_outside_every_legal_area(retriever: CorpusIndexRetriever) -> None:
    passport = query('What documents do I need to apply for a fresh Indian passport?')
    assert retriever.search(passport) == []
    answer = asyncio.run(LegalRagService(retriever, DeterministicExtractComposer()).query(passport, 'req_passport'))
    assert answer.abstained


def test_searches_a_named_instrument_without_an_area_keyword(database_path: Path) -> None:
    question = 'Under the Fixture (Widget Licensing) Rules, 2020, how early must a widget licence be renewed?'
    assert titles_for(database_path, question)[0] == WIDGET_RULES
    # With named scope off, the same question is declined.
    assert titles_for(database_path, question, named_scope=False) == []


def test_can_keep_only_the_newest_consolidation(database_path: Path) -> None:
    question = 'How often is a widget levy return filed under the CGST Rules?'

    def cgst(**options: Any) -> list[str]:
        return [title for title in titles_for(database_path, question, **options) if 'CGST' in title]

    assert sorted(cgst()) == [
        '15102020_CGST-Rules-2017-Part-A-Rules.pdf',
        'CGST Rules, 2017 as amended upto 01.01.2022 (Part-A Rules)',
    ]
    assert cgst(version_families='instrument') == ['CGST Rules, 2017 as amended upto 01.01.2022 (Part-A Rules)']


def test_router_a_searches_every_matching_legal_area(database_path: Path) -> None:
    question = (
        'Must a GST registered supplier display the certificate, and when is a widget licence renewed under '
        'company law?'
    )
    assert WIDGET_RULES not in titles_for(database_path, question, multi_area=False)
    found = titles_for(database_path, question, multi_area=True)
    assert 'Fixture GST circular' in found
    assert WIDGET_RULES in found


def test_router_b_searches_the_whole_index_only_if_retrieval_is_strong(database_path: Path) -> None:
    question = 'How early before expiry must a widget licence be renewed, and on paying what fee?'
    assert titles_for(database_path, question, fallback={'max_top_score': 100})[0] == WIDGET_RULES
    assert titles_for(database_path, question, fallback={'max_top_score': -1_000}) == []
    # Without router B the question is declined.
    assert titles_for(database_path, question, fallback=None) == []


def test_declines_a_named_instrument_that_is_not_in_the_index(retriever: CorpusIndexRetriever) -> None:
    question = 'Under the Negotiable Instruments Act, 1881, what is the penalty for a bounced cheque?'
    assert retriever.search(query(question)) == []


def test_answers_without_an_unqualified_source_warning(retriever: CorpusIndexRetriever) -> None:
    result = asyncio.run(LegalRagService(retriever, DeterministicExtractComposer()).query(query(), 'req_private'))
    assert not result.abstained
    assert result.citations[0].title == 'Fixture GST circular'
    assert 'qualif' not in ' '.join(result.warnings).lower()


def test_warms_the_index(retriever: CorpusIndexRetriever) -> None:
    assert retriever.warm_up() >= 0


def test_text_quality_classes() -> None:
    assert (
        text_quality(
            'Every company shall hold a meeting of its Board of Directors within thirty days of incorporation.'
        )
        == 'usable'
    )
    assert text_quality('कंपनी अधिनियम के अंतर्गत प्रत्येक कंपनी को निदेशक मंडल की बैठक आयोजित करनी होगी') == 'devanagari'
    assert (
        text_quality(
            'Hkkx II [k.M 3 ljdkj dEiuh izkf/kdkj vlk/kkj.k jftLVªh Hkkjr ljdkj dEiuh ekeys ea=ky; vf/klwpuk Hkkx'
        )
        == 'garbled'
    )
    assert text_quality('Page 4') == 'near_empty'


def test_index_retriever_requires_build_metadata(database_path: Path, tmp_path: Path) -> None:
    copy = tmp_path / 'copy.sqlite'
    shutil.copyfile(database_path, copy)
    config = load_config({'RETRIEVER': 'index', 'INDEX_PATH': str(copy), 'HISTORY_PATH': ''})
    with pytest.raises(ValueError, match='build metadata'):
        create_rag_service(config)
    database = sqlite3.connect(copy)
    database.executescript(
        'CREATE TABLE index_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL); '
        "INSERT INTO index_metadata VALUES ('built_at', '2026-09-02T11:52:00.000Z')"
    )
    database.close()
    status = create_rag_service(config).status()
    assert status.index_schema_version == 'legal-bot-corpus-index-v1'
    assert status.last_successful_ingestion_at == BUILT_AT
