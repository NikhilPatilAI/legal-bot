"""Ranking helpers, version families, FTS search equivalence and the
historical provision store."""

from __future__ import annotations

import copy
import json
import sqlite3
from typing import Any

import pydantic
import pytest

from legal_bot.evaluation.pipeline_eval import fact_present
from legal_bot.retrieval.corpus_index_retriever import (
    defined_term_asked,
    document_version,
    heading_match,
    instrument_names,
)
from legal_bot.retrieval.fts_search import FtsSearch
from legal_bot.retrieval.legal_category import infer_legal_categories, infer_legal_category
from legal_bot.retrieval.version_family import instrument_families
from legal_bot.temporal.historical_provision_store import HistoricalProvisionStore, ProvisionHistoryDocument
from legal_bot.verification.claim_verifier import clean_statute_text, extract_numbers, is_negated

# --- document versions and question analysis -------------------------------


def test_dated_versions_of_one_instrument_share_a_family() -> None:
    a = document_version('CGST Act, 2017 as amended up to 01.01.2022', '04-gst/CGST-Act-2017-amended-01012022.pdf')
    b = document_version(
        'IBBI (Insolvency Resolution Process for Corporate Persons) Regulations, 2016 (Amended upto 31 Dec 2017)',
        'x.pdf',
    )
    c = document_version(
        'IBBI (Insolvency Resolution Process for Corporate Persons) Regulations, 2016 (Amended upto 09-06-2026)',
        'x.pdf',
    )
    assert (a.family, a.date) == ('cgst act 2017', 20220101)
    assert b.family == c.family
    assert c.date is not None and b.date is not None and c.date > b.date


def test_same_name_acts_of_different_years_stay_apart() -> None:
    assert (
        document_version('Income-tax Act, 1961 as amended by Finance Act, 2026', 'x.pdf').family
        != document_version('Income-tax Act, 2025 as amended by Finance Act, 2026', 'y.pdf').family
    )


def test_extracts_named_instruments_and_defined_terms() -> None:
    assert instrument_names('Under the Companies Act, 2013, what must a company do?') == ['companies act 2013']
    assert instrument_names('Who is a taxable person under the CGST Act?') == ['cgst act']
    assert defined_term_asked('Who is a taxable person under the CGST Act?') == 'taxable person'
    assert defined_term_asked('What does tax year mean under the Income-tax Act, 2025?') == 'tax year'
    assert defined_term_asked('How many designated partners must an LLP have?') is None


def test_reads_names_with_parentheses_only_when_asked() -> None:
    assert instrument_names(
        'Under the Companies (Share Capital and Debentures) Rules, 2014, what must a company file?', parentheses=True
    ) == ['companies share capital and debentures rules 2014']
    assert instrument_names(
        'What do the IBBI (Insolvency Resolution Process for Corporate Persons) Regulations require?',
        parentheses=True,
    ) == ['ibbi insolvency resolution process for corporate persons regulations']
    # Ranking keeps the plain reading, which stops at the parenthesis.
    assert instrument_names('Under the Companies (Share Capital and Debentures) Rules, 2014, what?') == []
    # A title-cased phrase before the name is not part of it.
    assert instrument_names('What does the Indian Partnership Act, 1932 say?') == ['indian partnership act 1932']


def test_gst_variants_are_gst_questions() -> None:
    assert infer_legal_category('Who is a taxable person under the CGST Act?') == 'gst'
    assert infer_legal_category('How is IGST charged on imports?') == 'gst'
    assert infer_legal_category('What documents do I need for a passport?') is None


def test_every_matching_area_in_a_fixed_order() -> None:
    assert infer_legal_categories('Is GST charged when a SEBI-registered mutual fund pays fees?') == ['gst', 'sebi']
    assert infer_legal_categories('What documents do I need for a passport?') == []


def test_heading_match_scores() -> None:
    words = {'designated', 'partner'}
    assert heading_match('7. Designated partners .—(1) Every limited liability partnership shall', words) == 2
    assert heading_match('29 (a) to have been committed with the consent of a partner', words) == 0
    assert heading_match('(v) “person resident in India” means— (i) a person residing', {'person', 'resident'}) == 2


# --- statute text normalisation and fact matching --------------------------


def test_removes_footnote_and_bracket_apparatus() -> None:
    assert (
        clean_statute_text(
            'directors; 134 [Provided that the Board of the 135 [***] top 1000 listed entities 136 [***]; 137 [***] (b)'
        )
        == 'directors; Provided that the Board of the top 1000 listed entities ; (b)'
    )


def test_compares_rupee_amounts_in_digits_and_words() -> None:
    assert extract_numbers('₹100 crore') == extract_numbers('one hundred crore rupees')
    assert extract_numbers('Rs 20 lakh') == extract_numbers('twenty lakh rupees')
    assert extract_numbers('Regulation 6(1) of the Regulations, 2016') == []


def test_no_later_than_is_a_time_limit_not_a_negation() -> None:
    assert not is_negated('no later than three days from appointment')
    assert is_negated('shall not trade in securities')


def test_fact_present_accepts_paraphrases_and_rejects_changed_numbers() -> None:
    assert fact_present('Payments connected with foreign trade', 'payments due in connection with foreign trade')
    assert fact_present('stays in India for 182 days', 'one hundred and eighty-two days')
    assert not fact_present('stays in India for 120 days', 'one hundred and eighty-two days')
    assert not fact_present('An LLP needs designated partners', 'at least two designated partners')


# --- version families (titles and file names as in the full corpus) --------

FAMILY_CORPUS = [
    ('act-2022', 'CGST Act, 2017 as amended up to 01.01.2022'),
    ('act-2021', 'CGST-Act-Updated-01082021.pdf'),
    ('igst-act', 'IGST Act, 2017 as amended up to 01.01.2022'),
    ('rules-part-a-2020', '15102020_CGST-Rules-2017-Part-A-Rules.pdf'),
    ('rules-2022', 'CGST Rules, 2017 as amended upto 01.01.2022 (Part-A Rules)'),
    ('rules-2017-08', 'CGST-Rules-as-amended-upto-30082017.pdf'),
    ('rules-2017-07', 'cgst-rules-01july2017.pdf'),
    ('rules-2018', 'cgst-rules-18042018.pdf'),
    ('rules-full-name', 'Central Goods and Services Tax Rules, 2017'),
    ('forms-2020', '15102020_CGST-Rules-2017-Part-B-Forms.pdf'),
    ('forms-2022', '01012022-CGST-Rules-2017-amended-Part-B.pdf'),
    ('return-rules', '03062017-return-rules.pdf'),
    ('maharashtra', 'Maharashtra Goods and Services Tax Rules, 2017.'),
    ('tamil-nadu', 'TAMIL NADU GOODS AND SERVICES TAX RULES, 2017'),
    ('it-1961', 'Income-tax Act, 1961 as amended by Finance Act, 2026'),
    ('it-2025', 'Income-tax Act, 2025 as amended by Finance Act, 2026'),
    ('ocr-1', 'OCR 27.03.2014'),
    ('ocr-2', 'OCR 31.03.2014'),
]
FAMILY = instrument_families(FAMILY_CORPUS)


def same(*ids: str) -> bool:
    return len({FAMILY[identifier] for identifier in ids}) == 1


def test_joins_a_consolidation_whose_file_name_omits_the_year() -> None:
    # Held-out-4 miss ho4-gst-76.
    assert same('act-2021', 'act-2022')


def test_joins_every_consolidation_of_the_cgst_rules() -> None:
    # Held-out-4 miss ho4-gst-75.
    assert same('rules-part-a-2020', 'rules-2022', 'rules-2017-08', 'rules-2017-07', 'rules-2018', 'rules-full-name')


def test_joins_rule_sets_the_cgst_rules_absorbed() -> None:
    # Held-out-4 miss ho4-gst-98.
    assert same('return-rules', 'rules-2022')


def test_keeps_the_forms_apart_from_the_rules() -> None:
    assert same('forms-2020', 'forms-2022')
    assert not same('forms-2020', 'rules-2022')


def test_keeps_state_rules_the_igst_act_and_other_years_apart() -> None:
    for left, right in [
        ('maharashtra', 'rules-2022'),
        ('tamil-nadu', 'rules-2022'),
        ('maharashtra', 'tamil-nadu'),
        ('igst-act', 'act-2022'),
        ('it-1961', 'it-2025'),
        ('rules-2022', 'act-2022'),
    ]:
        assert not same(left, right), (left, right)


def test_keeps_the_date_when_a_title_is_little_more_than_a_date() -> None:
    assert not same('ocr-1', 'ocr-2')


# --- FTS search equals the full join it replaced ---------------------------

WORDS = ['notice', 'member', 'penalty', 'return', 'director', 'auditor', 'tax', 'appeal']
CATEGORIES = ['gst', 'sebi', 'companies']
QUERIES = [
    '"notice"* OR "member"*',
    '"penalty"* AND "return"*',
    '"director"* OR "auditor"* OR "tax"* OR "appeal"*',
    '"rules"*',
    '"absent"*',
]


@pytest.fixture(scope='module')
def fts_database() -> sqlite3.Connection:
    """Synthetic corpus (not law). Rowids of the two tables are deliberately
    out of step, as in the full index, and many texts repeat so scores tie."""
    database = sqlite3.connect(':memory:', check_same_thread=False)
    database.executescript(
        """
        CREATE TABLE corpus_chunks (chunk_id TEXT PRIMARY KEY, document_id TEXT, title TEXT, authority TEXT,
          legal_category TEXT, page_start INTEGER, page_end INTEGER, text TEXT, content_kind TEXT,
          effective_date TEXT, final_pdf_url TEXT, official_landing_url TEXT, source_sha256 TEXT);
        CREATE VIRTUAL TABLE corpus_chunks_fts USING fts5(chunk_id UNINDEXED, title, text, authority, legal_category, document_type);
        """
    )
    seed = 12345

    def next_value(n: int) -> int:
        nonlocal seed
        seed = (seed * 1103515245 + 12345) & 0xFFFFFFFF
        return (seed >> 8) % n

    chunks: list[dict[str, str]] = []
    for index in range(400):
        length = [6, 25, 60, 120][next_value(4)]
        words = [WORDS[next_value(len(WORDS))] for _ in range(length)]
        chunks.append(
            {
                'id': f'chunk_{index}',
                'document': f'doc_{next_value(12)}',
                'title': f'{WORDS[next_value(len(WORDS))]} rules',
                'category': CATEGORIES[next_value(len(CATEGORIES))],
                'kind': 'metadata_only' if next_value(10) == 0 else 'page_text',
                # Every fifth text repeats an earlier one exactly, so scores tie.
                'text': '' if index % 5 == 4 else ' '.join(words),
            }
        )
    for index, chunk in enumerate(chunks):
        if not chunk['text']:
            chunk['text'] = chunks[max(0, index - 4)]['text']
    for chunk in reversed(chunks):
        database.execute(
            "INSERT INTO corpus_chunks VALUES (?, ?, ?, 'a', ?, 1, 1, ?, ?, NULL, NULL, NULL, 's')",
            (chunk['id'], chunk['document'], chunk['title'], chunk['category'], chunk['text'], chunk['kind']),
        )
    for chunk in chunks:
        database.execute(
            'INSERT INTO corpus_chunks_fts (chunk_id, title, text, authority, legal_category, document_type) '
            "VALUES (?, ?, ?, 'a', ?, NULL)",
            (chunk['id'], chunk['title'], chunk['text'], chunk['category']),
        )
    return database


def reference(database: sqlite3.Connection, match: str, where: str, value: str, limit: int) -> list[list[Any]]:
    """The query the retriever used before: joins and scores every match."""
    rows = database.execute(
        f"""SELECT c.chunk_id, bm25(corpus_chunks_fts, 0, 6, 1, 0.5, 0.5, 0.5)
              + CASE WHEN c.content_kind = 'metadata_only' THEN 20 WHEN length(c.text) < 120 THEN 20 WHEN length(c.text) < 300 THEN 8 ELSE 0 END AS score
            FROM corpus_chunks_fts JOIN corpus_chunks c ON c.chunk_id = corpus_chunks_fts.chunk_id
            WHERE corpus_chunks_fts MATCH ? AND {where}
            ORDER BY score, corpus_chunks_fts.rowid LIMIT ?""",
        (match, value, limit),
    ).fetchall()
    return [[chunk_id, score] for chunk_id, score in rows]


def pairs(rows: list[dict[str, Any]]) -> list[list[Any]]:
    return [[row['chunk_id'], row['score']] for row in rows]


@pytest.mark.parametrize('depth', [1, 7, 2_000])
@pytest.mark.parametrize('limit', [1, 5, 36])
def test_fts_returns_exactly_the_rows_and_scores_of_the_full_join(
    fts_database: sqlite3.Connection, depth: int, limit: int
) -> None:
    # A starting depth of 1 forces every expansion step; the default rarely expands.
    search = FtsSearch(fts_database, depth)
    for match in QUERIES:
        for category in CATEGORIES:
            assert pairs(search.general(match, category, limit)) == reference(
                fts_database, match, 'c.legal_category = ?', category, limit
            )
        assert pairs(search.general(match, None, limit)) == reference(
            fts_database, match, '? IS NOT NULL', 'any', limit
        )


def test_fts_searches_several_categories_at_once(fts_database: sqlite3.Connection) -> None:
    search = FtsSearch(fts_database, 1)
    for match in QUERIES:
        assert pairs(search.general(match, ['gst', 'sebi'], 9)) == reference(
            fts_database,
            match,
            'c.legal_category IN (SELECT value FROM json_each(?))',
            json.dumps(['gst', 'sebi']),
            9,
        )


def test_fts_scoped_search_is_restricted_to_the_named_documents(fts_database: sqlite3.Connection) -> None:
    search = FtsSearch(fts_database, 1)
    for match in QUERIES:
        for documents in (['doc_3'], ['doc_1', 'doc_7'], []):
            assert pairs(search.scoped(match, documents, 9)) == reference(
                fts_database,
                match,
                'c.document_id IN (SELECT value FROM json_each(?))',
                json.dumps(documents),
                9,
            )


# --- historical provision store (committed Section 135 history) ------------

STORE_PATH = 'data/history/companies-act-2013.history.json'


def kinds(store: HistoricalProvisionStore, date: str, section: str = '135') -> list[str]:
    return [
        f'{item.kind}:{item.version.version_id}' if item.kind in ('match', 'unverified_version') else item.kind
        for item in store.resolve(section, date)
    ]


def test_selects_the_pre_amendment_proviso_the_day_before_commencement() -> None:
    assert kinds(HistoricalProvisionStore.from_file(STORE_PATH), '2021-01-21')[0] == 'match:s135-5-p2-2014'


def test_selects_the_amended_proviso_from_22_january_2021() -> None:
    store = HistoricalProvisionStore.from_file(STORE_PATH)
    assert kinds(store, '2021-01-22')[0] == 'match:s135-5-p2-2021'
    assert kinds(store, '2021-01-23')[0] == 'match:s135-5-p2-2021'
    assert kinds(store, '2021-01-22')[1] == 'match:s135-6-2021'


def test_not_in_force_before_commencement_and_never_the_unverified_proviso() -> None:
    store = HistoricalProvisionStore.from_file(STORE_PATH)
    assert kinds(store, '2014-03-31')[:2] == ['not_in_force', 'not_in_force']
    assert kinds(store, '2021-06-01')[2] == 'unverified_version:s135-5-set-off-2021'


def test_reports_unknown_sections() -> None:
    assert HistoricalProvisionStore.from_file(STORE_PATH).resolve('149', '2016-01-01')[0].kind == 'unknown_section'


def test_primary_only_policy_excludes_secondary_corroborated_dates() -> None:
    store = HistoricalProvisionStore.from_file(STORE_PATH, minimum_date_evidence='primary_source_verified')
    assert kinds(store, '2020-06-01')[0] == 'unverified_version:s135-5-p2-2014'
    assert kinds(store, '2021-06-01')[0] == 'match:s135-5-p2-2021'


def version(version_id: str, effective_from: str, effective_to: str | None) -> dict[str, Any]:
    locator = {'sourceId': 'gazette-fixture', 'locator': 'p1', 'pageStart': None, 'pageEnd': None, 'excerpt': None}
    return {
        'versionId': version_id,
        'effectiveFrom': effective_from,
        'effectiveTo': effective_to,
        'text': 'Synthetic fixture text long enough to validate.',
        'textEvidence': [locator],
        'textReview': 'primary_source_verified',
        'effectiveFromEvidence': [locator],
        'effectiveToEvidence': [],
        'dateReview': 'primary_source_verified',
        'reviewMethod': 'fixture',
        'reviewedAt': '2026-09-28',
        'ambiguity': None,
    }


BASE_HISTORY: dict[str, Any] = {
    'schemaVersion': 'legal-bot-provision-history-v1',
    'act': 'Fixture Act',
    'documentId': 'fixture',
    'reviewNote': 'Synthetic engineering fixture.',
    'sources': [
        {
            'sourceId': 'gazette-fixture',
            'title': 'Fixture Gazette',
            'publisher': 'Fixture',
            'kind': 'gazette_act',
            'official': True,
            'url': 'https://example.gov/fixture.pdf',
            'retrievedAt': None,
            'sha256': None,
            'note': '',
        }
    ],
    'fragments': [
        {
            'fragmentId': 'fixture-1',
            'section': '1',
            'heading': 'Fixture',
            'label': 'fixture fragment',
            'inForceFrom': None,
            'versions': [version('v-one', '2020-01-01', '2021-01-01'), version('v-two', '2021-01-01', None)],
        }
    ],
}


def history(**changes: Any) -> dict[str, Any]:
    document = copy.deepcopy(BASE_HISTORY)
    if 'second' in changes:
        document['fragments'][0]['versions'][1] = changes['second']
    if 'official' in changes:
        document['sources'][0]['official'] = changes['official']
    return document


def test_accepts_adjacent_half_open_intervals() -> None:
    ProvisionHistoryDocument.model_validate(history())


def test_rejects_overlapping_intervals() -> None:
    with pytest.raises(pydantic.ValidationError):
        ProvisionHistoryDocument.model_validate(history(second=version('v-two', '2020-06-01', None)))


def test_rejects_primary_text_review_without_an_official_source() -> None:
    with pytest.raises(pydantic.ValidationError):
        ProvisionHistoryDocument.model_validate(history(official=False))


def test_leaves_a_gap_between_intervals_unresolved() -> None:
    document = ProvisionHistoryDocument.model_validate(history(second=version('v-two', '2021-06-01', None)))
    assert HistoricalProvisionStore(document).resolve('1', '2021-03-01')[0].kind == 'unknown_date'
