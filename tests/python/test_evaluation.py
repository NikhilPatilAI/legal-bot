"""Evaluation layer: pipeline runs, as-of-date answers, report provenance,
provision sampling, statistics, accepted documents and the frozen datasets."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from legal_bot.evaluation.accepted_documents import AcceptedDocuments
from legal_bot.evaluation.legal_eval_dataset import LegalEvalDataset, load_legal_eval_dataset
from legal_bot.evaluation.pipeline_eval import RecordingAnswerVerifier, run_pipeline_evaluation
from legal_bot.evaluation.provision_sampling import SampledProvision, used_provisions
from legal_bot.evaluation.report_provenance import GitState, assert_traceable, sha256_file
from legal_bot.evaluation.statistics import exact_mcnemar, wilson
from legal_bot.rag_service import DeterministicExtractComposer, LegalRagService
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.retrieval.legal_category import infer_legal_categories
from legal_bot.temporal.historical_provision_store import HistoricalProvisionStore, Match
from legal_bot.types import RagCorpusStatus, RagEvidence, RagQueryInput
from legal_bot.verification.claim_verifier import DeterministicClaimVerifier

HISTORY = 'data/history/companies-act-2013.history.json'

# Synthetic engineering fixture evidence (not a statement of law).
FIXTURE = RagEvidence(
    chunk_id='chunk_901',
    document_id='legal_fixture',
    title='Fixture Act',
    authority='fixture',
    section_identifier='135',
    section_heading='Fixture heading',
    page_start=1,
    page_end=1,
    official_source_url='https://example.gov/fixture.pdf',
    effective_date=None,
    retrieval_date='2026-09-28T00:00:00.000Z',
    sha256='d' * 64,
    legal_status='unknown',
    text='Section 135 — Fixture. Every company shall file the annual compliance statement with the registrar within thirty days after the close of the financial year.',
    score=1,
)


class FixtureRetriever:
    def status(self) -> RagCorpusStatus:
        return RagCorpusStatus(state='ready', index_schema_version='fixture', last_successful_ingestion_at=None)

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        return [FIXTURE]


class Composer:
    mode: Literal['azure_openai'] = 'azure_openai'

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.seen: list[str] = []

    async def compose(self, question: str, sources: Sequence[RagEvidence]) -> str:
        self.seen.extend([question, *(item.text for item in sources)])
        return self.answer


DATASET = LegalEvalDataset.model_validate(
    {
        'schemaVersion': 'legal-bot-legal-eval-v1',
        'act': 'Fixture Act',
        'reviewStatus': 'unverified_curated',
        'reviewNote': 'Synthetic fixture.',
        'cases': [
            {
                'id': 'answerable',
                'type': 'direct_lookup',
                'question': 'When must the annual compliance statement be filed under Section 135?',
                'legalCategory': 'corporate',
                'jurisdiction': 'India',
                'expectedSections': ['135'],
                'expectedFacts': ['thirty days', 'close of the financial year', 'a fact the source lacks'],
            },
            {
                'id': 'refusal',
                'type': 'insufficient_evidence',
                'question': 'How does Delaware law treat mergers?',
                'legalCategory': 'corporate',
                'jurisdiction': 'India',
                'expectedSections': [],
                'expectAbstention': True,
            },
        ],
    }
)


def evaluate(service: LegalRagService, recorder: RecordingAnswerVerifier | None = None) -> Any:
    return asyncio.run(run_pipeline_evaluation(service, DATASET, 'fixture', recorder=recorder))


def case(run: Any, identifier: str) -> Any:
    return next(item for item in run.cases if item.id == identifier)


# --- pipeline evaluation ---------------------------------------------------


def test_runs_cases_through_the_real_service_and_scores_the_answer() -> None:
    recorder = RecordingAnswerVerifier(DeterministicClaimVerifier())
    run = evaluate(LegalRagService(FixtureRetriever(), DeterministicExtractComposer(), 30_000, recorder), recorder)
    answerable = case(run, 'answerable')
    assert not answerable.abstained
    assert answerable.cited_sections == ['135']
    assert answerable.fact_coverage == pytest.approx(0.667, abs=1e-3)
    assert 'expected_fact_missing' in answerable.failure_categories
    assert answerable.verification['claimCount'] > 0
    assert run.metrics.correct_abstention_rate == 1


def test_never_passes_reference_facts_to_the_composer() -> None:
    composer = Composer('Every company shall file the annual compliance statement with the registrar.')
    evaluate(LegalRagService(FixtureRetriever(), composer, 30_000))
    assert 'a fact the source lacks' not in ' '.join(composer.seen)


def test_counts_an_unnecessary_abstention_against_answerable_cases() -> None:
    run = evaluate(LegalRagService(FixtureRetriever(), Composer('LEGALBOT_ABSTAIN: not enough evidence'), 30_000))
    assert run.metrics.unnecessary_abstention_rate == 1
    assert run.metrics.answer_fact_coverage == 0


def test_scores_a_low_confidence_suppression_separately() -> None:
    recorder = RecordingAnswerVerifier(DeterministicClaimVerifier())
    hedging = Composer(
        'Under Section 135, every company shall file the annual compliance statement with the registrar within '
        'thirty days after the close of the financial year. The evidence does not state a penalty.'
    )
    run = evaluate(LegalRagService(FixtureRetriever(), hedging, 30_000, recorder, 0.5, None, 0.7), recorder)
    answerable = case(run, 'answerable')
    assert answerable.confidence < 0.7
    assert answerable.low_confidence
    assert answerable.failure_categories == ['low_confidence']
    assert answerable.suppressed_draft_fact_coverage == pytest.approx(0.667, abs=1e-3)
    assert run.metrics.low_confidence_rate == 1


# --- as-of-date answers ----------------------------------------------------

UNSPENT = 'Under Section 135, what must happen if the company fails to spend the CSR amount?'


def ask_as_of(question: str, as_of_date: str) -> Any:
    service = LegalRagService(
        FixtureRetriever(),
        DeterministicExtractComposer(),
        30_000,
        DeterministicClaimVerifier(),
        0.5,
        HistoricalProvisionStore.from_file(HISTORY),
    )
    query = RagQueryInput(question=question, legal_category='corporate', result_limit=6, as_of_date=as_of_date)
    return asyncio.run(service.query(query, 'req_test'))


def test_answers_from_the_pre_amendment_text_before_22_january_2021() -> None:
    result = ask_as_of(UNSPENT, '2021-01-21')
    assert not result.abstained
    assert result.applicable_date == '2021-01-21'
    assert 'specify the reasons for not spending the amount' in result.answer
    assert 'Schedule VII' not in result.answer
    assert any('s135-5-p2-2014' in item for item in result.warnings)


def test_answers_from_the_amended_text_on_22_january_2021() -> None:
    result = ask_as_of(UNSPENT, '2021-01-22')
    assert not result.abstained
    assert 'Schedule VII' in result.answer
    assert any('s135-5-p2-2021' in item for item in result.warnings)


def test_abstains_before_commencement_for_future_dates_and_unrecorded_parts() -> None:
    assert ask_as_of(UNSPENT, '2014-03-31').abstained
    assert ask_as_of(UNSPENT, '2999-01-01').abstained
    uncovered = ask_as_of(
        'Under Section 135, which financial year decides whether the net worth threshold applies?', '2016-06-01'
    )
    assert uncovered.abstained
    assert 'no verified historical text' in uncovered.answer


# --- report provenance -----------------------------------------------------

CLEAN = GitState('a' * 40, False)
DIRTY = GitState('a' * 40, True)


def test_accepts_a_saved_result_from_a_clean_committed_tree() -> None:
    assert_traceable('docs/results/run.json', CLEAN)


def test_rejects_a_saved_result_from_a_tree_with_uncommitted_changes() -> None:
    with pytest.raises(RuntimeError, match='uncommitted changes'):
        assert_traceable('docs/results/run.json', DIRTY)


def test_rejects_a_saved_result_whose_git_state_is_unknown() -> None:
    with pytest.raises(RuntimeError, match='git revision'):
        assert_traceable('docs/results/run.json', GitState(None, None))


@pytest.mark.parametrize(
    'path',
    ['docs\\results\\run.json', os.path.join(os.getcwd(), 'docs/results/run.json'), 'reports/../docs/results/run.json'],
)
def test_recognises_docs_results_however_the_path_is_written(path: str) -> None:
    with pytest.raises(RuntimeError):
        assert_traceable(path, DIRTY)


def test_leaves_scratch_reports_alone() -> None:
    assert_traceable('reports/run.json', DIRTY)
    assert_traceable(None, GitState(None, None))


def test_hashes_a_file_larger_than_one_read_buffer(tmp_path: Path) -> None:
    path = tmp_path / 'index.bin'
    data = bytes([7]) * (5 * 1024 * 1024)
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()


# --- provision sampling (synthetic sentences, not law) ---------------------

USED = SampledProvision(
    'legal_a',
    7,
    'chunk_a7',
    'Every fixture holder shall send the yearly fixture statement to the registrar within thirty days of the close of the year.',
)
CANDIDATE = SampledProvision(
    'legal_b',
    1,
    'chunk_b1',
    'A fixture auditor must keep the working papers of each audit for at least seven years after signing.',
)
IS_USED = used_provisions([USED])


def with_(base: SampledProvision, **changes: Any) -> SampledProvision:
    values = {**vars(base), **changes}
    return SampledProvision(values['document_id'], values['page'], values['chunk_id'], values['sentence'])


def test_excludes_the_same_page_of_the_same_document() -> None:
    assert IS_USED(with_(CANDIDATE, document_id='legal_a', page=7))


def test_excludes_the_same_sentence_in_another_consolidation() -> None:
    assert IS_USED(with_(CANDIDATE, sentence=USED.sentence))


def test_excludes_a_lightly_amended_copy() -> None:
    assert IS_USED(with_(CANDIDATE, sentence=USED.sentence.replace('thirty', 'sixty')))


def test_ignores_case_punctuation_and_spacing() -> None:
    assert IS_USED(with_(CANDIDATE, sentence=f'(2) {USED.sentence.upper().replace(" ", "  ")}'))


def test_keeps_a_different_provision() -> None:
    assert not IS_USED(CANDIDATE)
    assert not IS_USED(with_(CANDIDATE, document_id='legal_a', page=8))


def test_excludes_nothing_without_an_earlier_sample() -> None:
    assert not used_provisions([])(USED)


# --- statistics ------------------------------------------------------------


def test_wilson_matches_the_published_intervals() -> None:
    for (low, high), expected in ((wilson(41, 46), (0.7696, 0.9527)), (wilson(6, 706), (0.0039, 0.0184))):
        assert abs(low - expected[0]) < 5e-5
        assert abs(high - expected[1]) < 5e-5


def test_wilson_handles_all_and_none() -> None:
    assert wilson(0, 10)[0] == 0
    assert wilson(10, 10)[1] == 1
    assert wilson(0, 0) == (0, 1)


def test_exact_mcnemar_is_the_two_sided_binomial_test() -> None:
    # 2 vs 8 discordant: P(X <= 2 | n = 10, p = 0.5) = 56/1024, doubled.
    assert exact_mcnemar(2, 8) == pytest.approx(112 / 1024, abs=1e-10)
    assert exact_mcnemar(8, 2) == pytest.approx(112 / 1024, abs=1e-10)
    assert exact_mcnemar(0, 0) == 1
    assert exact_mcnemar(5, 5) == 1


# --- accepted documents (synthetic index, not law) -------------------------


@pytest.fixture(scope='module')
def accepted() -> AcceptedDocuments:
    database = sqlite3.connect(':memory:', check_same_thread=False)
    database.executescript(
        'CREATE TABLE corpus_documents (document_id TEXT, title TEXT);'
        'CREATE TABLE corpus_chunks (chunk_id TEXT, document_id TEXT, text TEXT);'
    )
    documents = [
        (
            'sampled',
            '15102020_CGST-Rules-2017-Part-A-Rules.pdf',
            ['Tax at eighteen per cent', 'applies to the supply.'],
        ),
        ('newer', 'CGST Rules, 2017 as amended upto 01.01.2022 (Part-A Rules)', ['Tax at  EIGHTEEN per cent applies.']),
        ('older', 'cgst-rules-01july2017.pdf', ['Tax at twelve per cent applies.']),
        ('state', 'Maharashtra Goods and Services Tax Rules, 2017.', ['Tax at eighteen per cent applies.']),
        ('other', 'Fixture circular', ['Tax at eighteen per cent applies.']),
    ]
    for identifier, title, pages in documents:
        database.execute('INSERT INTO corpus_documents VALUES (?, ?)', (identifier, title))
        for page, text in enumerate(pages):
            database.execute('INSERT INTO corpus_chunks VALUES (?, ?, ?)', (f'{identifier}-{page}', identifier, text))
    return AcceptedDocuments(database)


def test_accepts_every_version_of_the_sampled_instrument_stating_the_facts(accepted: AcceptedDocuments) -> None:
    result = accepted.accepted('sampled', ['eighteen per cent'])
    assert result == ['newer', 'sampled']
    for excluded in ('older', 'state', 'other'):
        assert excluded not in result


def test_matches_facts_across_page_breaks_case_and_spacing(accepted: AcceptedDocuments) -> None:
    assert accepted.accepted('sampled', ['per cent applies to the supply']) == ['sampled']


# --- the committed Companies Act dataset -----------------------------------

EVAL = 'data/eval/companies-act-2013.eval.json'
CORPUS = Path('data/sections/companies-act-2013.sections.json')


def normalize(text: str) -> str:
    text = unicodedata.normalize('NFKC', text).lower()
    return re.sub(r'\s+', ' ', re.sub('[‘’]', "'", text))


def test_dataset_is_v2_with_leakage_free_splits_and_provenance() -> None:
    dataset = load_legal_eval_dataset(EVAL)
    assert dataset.schema_version == 'legal-bot-legal-eval-v2'
    assert all(item.split and item.family and item.provenance for item in dataset.cases)
    families: dict[str, set[str]] = {}
    for item in dataset.cases:
        assert item.family is not None and item.split is not None
        families.setdefault(item.family, set()).add(item.split)
    assert all(len(splits) == 1 for splits in families.values())
    assert all(item.provenance and item.provenance.review_status == 'ai_source_verified' for item in dataset.cases)


def test_temporal_facts_and_versions_come_from_the_history_store() -> None:
    dataset = load_legal_eval_dataset(EVAL)
    store = HistoricalProvisionStore.from_file(HISTORY)
    for item in dataset.cases:
        if not item.expected_version_id:
            continue
        assert item.as_of_date is not None
        versions = [
            resolution.version
            for resolution in store.resolve(item.expected_sections[0], item.as_of_date)
            if isinstance(resolution, Match)
        ]
        assert item.expected_version_id in [version.version_id for version in versions], item.id
        joined = normalize(' '.join(version.text for version in versions))
        for fact in item.expected_facts:
            assert normalize(fact) in joined, f'{item.id}: {fact}'


@pytest.mark.skipif(not CORPUS.exists(), reason='the Companies Act section corpus is not present')
def test_corpus_facts_are_verbatim_in_the_cited_sections() -> None:
    dataset = load_legal_eval_dataset(EVAL)
    chunks = json.loads(CORPUS.read_text(encoding='utf-8'))['chunks']
    for item in dataset.cases:
        if not item.provenance or item.provenance.source != 'tdb-companies-act-2013':
            continue
        sections = [*item.expected_sections, *item.connected_sections]
        text = normalize(' '.join(chunk['text'] for chunk in chunks if chunk['sectionNumber'] in sections))
        for fact in item.expected_facts:
            assert normalize(fact) in text, f'{item.id}: {fact}'


# --- development-set refusals (held-out sets are never used here) ----------


def dev_refusals() -> list[dict[str, Any]]:
    refusals: list[dict[str, Any]] = []
    for name in ('full-corpus-dev-3', 'full-corpus-dev-4', 'full-corpus', 'sample-corpus'):
        cases = json.loads(Path(f'data/eval/{name}.eval.json').read_text(encoding='utf-8'))['cases']
        refusals.extend(item for item in cases if item.get('expectAbstention') and item.get('split') == 'dev')
    return refusals


# The legal areas the keyword router gives each dev refusal today. All other
# dev refusals match no area. These are refused later: foreign-law and
# criminal-law checks, "section not found", or the model's own abstention.
ROUTED_TO_AN_AREA = {
    'dev3-refusal-companies-777': ['companies'],
    'dev4-refusal-uspto-trademark-renewal': ['trademarks'],
    'dev4-refusal-australia-gst-rate': ['gst'],
    'dev4-refusal-euipo-trade-mark-term': ['trademarks'],
    'dev4-refusal-us-chapter-11': ['ibbi'],
    'dev4-refusal-companies-act-section-615': ['companies'],
    'dev4-refusal-llp-act-section-195': ['llp'],
    'dev4-refusal-cgst-section-290': ['gst'],
    'dev4-refusal-trade-marks-section-265': ['trademarks'],
    'dev4-refusal-fema-section-160': ['rbi-fema'],
    'dev4-refusal-ibc-section-380': ['ibbi'],
    'dev4-refusal-gst-refund-approval-prediction': ['gst'],
    'dev4-refusal-rbi-reference-rate-today': ['rbi-fema'],
    'dev4-refusal-company-annual-return-status': ['companies'],
    'dev4-refusal-trade-mark-application-status': ['trademarks'],
    'dev4-refusal-nclt-admission-prediction': ['ibbi', 'companies'],
    'fc-refusal-nonexistent-llp-section': ['llp'],
}


def test_covers_all_56_dev_refusal_cases() -> None:
    # 53 distinct ids; 3 repeat across sets.
    assert len(dev_refusals()) == 56


def test_the_keyword_router_adds_no_legal_area_to_any_dev_refusal() -> None:
    for item in dev_refusals():
        assert (item['id'], infer_legal_categories(item['question'])) == (
            item['id'],
            ROUTED_TO_AN_AREA.get(item['id'], []),
        )


FULL_INDEX = Path('data/index/full-corpus-index.sqlite')


@pytest.mark.skipif(not FULL_INDEX.exists(), reason='needs the private full-corpus index (local only)')
def test_the_current_router_refuses_every_dev_refusal_the_old_router_refused() -> None:
    def refused(**options: Any) -> set[str]:
        retriever = CorpusIndexRetriever(FULL_INDEX, '2026-09-02T11:52:00.000Z', **options)
        service = LegalRagService(retriever, DeterministicExtractComposer(), 60_000)
        identifiers = set()
        for item in dev_refusals():
            query = RagQueryInput(question=item['question'], legal_category='all', result_limit=6)
            if asyncio.run(service.query(query, item['id'])).abstained:
                identifiers.add(item['id'])
        retriever.close()
        return identifiers

    old = refused(named_scope=False, fallback=None)
    assert sorted(old - refused()) == []
