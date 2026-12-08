"""LegalRagService: scope checks, deadlines, limits, verification and
selective answering, with stub retrievers and composers."""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

import pytest

from legal_bot.errors import AppError
from legal_bot.rag_service import MAX_ACTIVE_QUERIES, DeterministicExtractComposer, LegalRagService
from legal_bot.types import CategoryStatus, RagCorpusStatus, RagEvidence, RagQueryInput
from legal_bot.verification.claim_verifier import DeterministicClaimVerifier

STATUS = RagCorpusStatus(
    state='ready',
    index_schema_version='test-v1',
    last_successful_ingestion_at='2026-09-01T12:54:17.027Z',
    categories=[CategoryStatus(category='corporate', documents=1, chunks=3, state='experimental')],
    limitations=['Legal status is unknown.'],
)


def evidence(section: str, **overrides: Any) -> RagEvidence:
    base = RagEvidence(
        chunk_id=f'chunk_{section}',
        document_id='legal_test',
        title='The Companies Act, 2013',
        authority='technology_development_board',
        section_identifier=section,
        section_heading='Test heading',
        page_start=1,
        page_end=2,
        official_source_url='https://www.tdb.gov.in/example.pdf',
        effective_date=None,
        retrieval_date='2026-09-01T12:54:17.027Z',
        sha256='a' * 64,
        legal_status='unknown',
        text=f'Section {section} — Test heading\nVerified source text.',
        score=100,
    )
    return dataclasses.replace(base, **overrides)


class StubRetriever:
    def __init__(
        self,
        results: Sequence[RagEvidence] | None = None,
        status_delay: float = 0,
        search_block: float = 0,
    ) -> None:
        self.results = list(results) if results is not None else [evidence('188')]
        self.status_delay = status_delay
        self.search_block = search_block
        self.searches = 0

    def status(self) -> RagCorpusStatus:
        time.sleep(self.status_delay)
        return STATUS

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        self.searches += 1
        # Searches are synchronous (SQLite); this blocks the worker thread.
        until = time.perf_counter() + self.search_block
        while time.perf_counter() < until:
            pass
        return self.results


class StubComposer:
    mode: Literal['azure_openai'] = 'azure_openai'

    def __init__(self, answer: str | Callable[[], Any] = 'unused') -> None:
        self.answer = answer
        self.calls = 0
        self.cancelled = False

    async def compose(self, question: str, sources: Sequence[RagEvidence]) -> str:
        self.calls += 1
        if callable(self.answer):
            try:
                return str(await self.answer())
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return self.answer


def ask(service: LegalRagService, question: str = 'Explain Section 188', **fields: Any) -> Any:
    query = RagQueryInput(question=question, legal_category='corporate', jurisdiction='India', result_limit=5)
    return asyncio.run(service.query(dataclasses.replace(query, **fields), 'request-test'))


def error_of(service: LegalRagService, **fields: Any) -> AppError:
    with pytest.raises(AppError) as caught:
        ask(service, **fields)
    return caught.value


def test_returns_cited_evidence_without_presenting_it_as_model_generation() -> None:
    result = ask(LegalRagService(StubRetriever(), DeterministicExtractComposer()), 'What does Section 188 cover?')
    assert not result.abstained
    assert result.answer_mode == 'deterministic_extract'
    assert len(result.citations) == 1
    assert result.citations[0].section_identifier == '188'
    assert result.citations[0].authority == 'technology_development_board'
    assert '## Summary' in result.answer
    assert 'not live model generation' in ' '.join(result.warnings)


def test_formats_a_checklist_request_without_leading_ocr_noise() -> None:
    trademark = evidence(
        'Page 63',
        title='Trade Marks Rules, 2017',
        section_heading=None,
        text='1Hkkx II µ[k.M 3 (i) o Hkkjr dk jkti=k. Opposition to Registration 42. Notice of Opposition. (1) A notice of opposition to the registration of a trademark shall be filed in Form TM-O within four months from the date of publication of the trademark journal. (2) Where a notice of opposition has been filed in respect of a single application for different classes of goods and services, it shall bear the fee in respect of each class.',
    )
    result = ask(
        LegalRagService(StubRetriever([trademark]), DeterministicExtractComposer()),
        'Explain the trademark opposition process and give me a compliance checklist.',
        legal_category='all',
    )
    for expected in ('## Summary', '## Compliance checklist', 'Form TM-O', 'four months'):
        assert expected in result.answer
    assert '1Hkkx II' not in result.answer
    assert 'heading unavailable' not in result.answer


@pytest.mark.parametrize(
    ('fields', 'expected'),
    [
        ({'question': 'What is French contract law?', 'jurisdiction': 'France'}, 'outside this test corpus'),
        ({'question': 'What does French company law require?'}, 'foreign jurisdiction'),
        (
            {'question': 'What was Section 188 in 2014?', 'as_of_date': '2014-01-01'},
            'Historical retrieval is unavailable',
        ),
    ],
)
def test_abstains_safely_for_unsupported_scope(fields: dict[str, Any], expected: str) -> None:
    result = ask(LegalRagService(StubRetriever(), DeterministicExtractComposer()), **fields)
    assert result.abstained
    assert expected in result.answer
    assert result.citations == []


def test_abstains_when_a_requested_section_is_absent() -> None:
    result = ask(LegalRagService(StubRetriever([evidence('149')]), DeterministicExtractComposer()))
    assert result.abstained
    assert 'Section 188 was not found' in result.answer


def declines_without_search(question: str) -> bool:
    retriever = StubRetriever()
    result = ask(LegalRagService(retriever, DeterministicExtractComposer()), question)
    return bool(result.abstained and retriever.searches == 0)


@pytest.mark.parametrize(
    ('question', 'declined'),
    [
        ('When must a trade mark be renewed with the USPTO?', True),
        ('How long does an EUIPO trade mark registration last?', True),
        ('Within how many months must a trade mark renewal be filed?', False),
        ('Will my pending GST refund claim be approved this month?', True),
        ('Will the NCLT admit my insolvency application?', True),
        ('What is the current status of my trade mark application number 6123456?', True),
        ("What is today's reference rate for the US dollar?", True),
        ('What rate of interest applies to delayed payment of GST?', False),
        ('Within how many days must the Registrar decide a trade mark application?', False),
        ('Will a company be struck off if it does not file its annual return?', False),
    ],
)
def test_declines_foreign_offices_predictions_and_live_data_before_any_search(question: str, declined: bool) -> None:
    assert declines_without_search(question) is declined


def test_abstains_without_retrieval_for_a_homicide_punishment_question() -> None:
    retriever = StubRetriever()
    result = ask(
        LegalRagService(retriever, DeterministicExtractComposer()),
        'What if I kill someone, what is the punishment in India?',
    )
    assert result.abstained
    assert 'does not contain sufficient relevant criminal-law evidence' in result.answer
    assert result.citations == []
    assert retriever.searches == 0


def test_turns_the_model_abstain_signal_into_a_citation_free_abstention() -> None:
    composer = StubComposer('LEGALBOT_ABSTAIN: The evidence does not cover this question.')
    result = ask(LegalRagService(StubRetriever(), composer), 'A vague unsupported question')
    assert result.abstained
    assert result.answer == 'The evidence does not cover this question.'
    assert result.citations == []


def test_rejects_a_whitespace_only_question() -> None:
    error = error_of(LegalRagService(StubRetriever(), DeterministicExtractComposer()), question='   ')
    assert (error.status_code, error.code) == (422, 'validation_failed')


def test_maps_generation_failures_to_model_unavailable() -> None:
    async def fail() -> str:
        raise RuntimeError('provider detail must not escape')

    error = error_of(LegalRagService(StubRetriever(), StubComposer(fail)))
    assert (error.status_code, error.code) == (503, 'model_unavailable')
    assert 'provider detail' not in error.message


def test_does_not_repeat_a_billable_generation_when_the_response_is_empty() -> None:
    composer = StubComposer('')
    error = error_of(LegalRagService(StubRetriever(), composer))
    assert (error.status_code, error.code) == (502, 'model_invalid_response')
    assert composer.calls == 1


def test_bounds_a_stalled_corpus_check_before_any_generation() -> None:
    composer = StubComposer()
    error = error_of(LegalRagService(StubRetriever(status_delay=0.3), composer, 30))
    assert (error.status_code, error.code) == (504, 'rag_timeout')
    assert composer.calls == 0


def test_reports_a_timeout_when_a_blocking_search_outlasts_the_deadline() -> None:
    retriever = StubRetriever([], search_block=0.08)
    error = error_of(LegalRagService(retriever, StubComposer(), 20))
    assert (error.status_code, error.code) == (504, 'rag_timeout')


def test_does_not_start_generation_after_a_blocking_search_outlasts_the_deadline() -> None:
    composer = StubComposer()
    with pytest.raises(AppError):
        ask(LegalRagService(StubRetriever([evidence('188')], search_block=0.08), composer, 20))
    assert composer.calls == 0


def test_cancels_generation_when_the_request_deadline_expires() -> None:
    async def never() -> str:
        await asyncio.Event().wait()
        return 'unreachable'

    composer = StubComposer(never)
    error = error_of(LegalRagService(StubRetriever(), composer, 30))
    assert error.code == 'rag_timeout'
    assert composer.calls == 1
    assert composer.cancelled


class HeldSearch(StubRetriever):
    """A search that runs until the test releases it, without holding the GIL."""

    def __init__(self) -> None:
        super().__init__([evidence('188')])
        self.started = threading.Semaphore(0)
        self.release = threading.Event()

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        self.started.release()
        self.release.wait(5)
        return self.results


def test_keeps_the_busy_slot_until_an_abandoned_search_finishes() -> None:
    """A timed-out request cannot stop a search already running in a worker
    thread, so its slot is held until that search ends."""

    async def scenario() -> tuple[list[str], str, str]:
        retriever = HeldSearch()
        service = LegalRagService(retriever, StubComposer('unused'), 300)
        query = RagQueryInput(question='Explain Section 188', legal_category='corporate', result_limit=5)

        async def code_of() -> str:
            try:
                await service.query(query, 'request-test')
            except AppError as error:
                return error.code
            return 'answered'

        abandoned = asyncio.gather(*(code_of() for _ in range(MAX_ACTIVE_QUERIES)))
        for _ in range(MAX_ACTIVE_QUERIES):
            assert await asyncio.to_thread(retriever.started.acquire, True, 5)
        timed_out = await abandoned
        while_searching = await code_of()
        retriever.release.set()
        for _ in range(100):
            if service._active_queries == 0:
                break
            await asyncio.sleep(0.02)
        after = await code_of()
        return timed_out, while_searching, after

    timed_out, while_searching, after = asyncio.run(scenario())
    assert timed_out == ['rag_timeout'] * MAX_ACTIVE_QUERIES
    assert while_searching == 'rag_busy'
    assert after != 'rag_busy'


def test_rejects_oversized_input_and_evidence_before_generation() -> None:
    composer = StubComposer()
    service = LegalRagService(StubRetriever([evidence('188', text='a' * 80_001)]), composer)
    assert error_of(service, question='a' * 4001).code == 'validation_failed'
    assert error_of(service, result_limit=11).code == 'validation_failed'
    assert error_of(service).code == 'search_invalid_response'
    assert composer.calls == 0


def test_rejects_oversized_model_output_without_including_it_in_the_error() -> None:
    composer = StubComposer('private-provider-content' * 2000)
    error = error_of(LegalRagService(StubRetriever(), composer))
    assert error.code == 'model_invalid_response'
    assert error.message == 'The answer provider returned an invalid response.'
    assert composer.calls == 1


def test_keeps_all_chunks_but_one_citation_per_section_and_page_range() -> None:
    first = evidence('149')
    second = evidence('149', chunk_id='chunk_149_continued', text='Continued verified source text.')
    result = ask(LegalRagService(StubRetriever([first, second]), DeterministicExtractComposer()), 'Explain Section 149')
    assert len(result.retrieved_sources) == 2
    assert len(result.citations) == 1


def test_reports_only_real_stages_in_order() -> None:
    stages: list[str] = []
    service = LegalRagService(StubRetriever(), DeterministicExtractComposer())
    query = RagQueryInput(question='Explain Section 188', legal_category='corporate', result_limit=5)
    asyncio.run(service.query(query, 'request-progress', lambda event: stages.append(event.stage)))
    assert stages == ['checking_scope', 'retrieving_sources', 'drafting_answer']


# --- post-generation verification and selective answering ------------------

SECTION_188 = evidence(
    '188',
    authority='ministry_of_corporate_affairs',
    section_heading='Related party transactions',
    page_start=117,
    page_end=118,
    official_source_url='https://www.mca.gov.in/example.pdf',
    text='Section 188 — Related party transactions. Except with the consent of the Board of Directors given by a resolution, no company shall enter into a contract with a related party, other than transactions in the ordinary course of business on an arm length basis.',
)
GROUNDED = (
    '## Summary\nUnder Section 188, a company needs the consent of the Board of Directors by resolution for a '
    'related party contract, except transactions in the ordinary course of business on an arm length basis.'
)
HEDGED = f'{GROUNDED}\nThe evidence does not state the approval deadline.'


def verified_service(answer: str, minimum_confidence: float = 0) -> LegalRagService:
    return LegalRagService(
        StubRetriever([SECTION_188]),
        StubComposer(answer),
        30_000,
        DeterministicClaimVerifier(),
        0.5,
        None,
        minimum_confidence,
    )


def test_passes_an_answer_grounded_in_the_evidence() -> None:
    result = ask(verified_service(GROUNDED))
    assert not result.abstained
    assert 'Answer verification' in ' '.join(result.warnings)


def test_withholds_an_answer_citing_a_section_the_evidence_never_provided() -> None:
    result = ask(
        verified_service(
            '## Summary\nUnder Section 402, every company must obtain written approval from the Central Government '
            'before any related party transaction.'
        )
    )
    assert result.abstained
    assert 'could not be verified' in result.answer
    assert result.citations == []


def test_reports_a_confidence_for_every_verified_answer() -> None:
    result = ask(verified_service(GROUNDED))
    assert not result.abstained
    assert 0.5 < result.confidence <= 1


def test_confidence_drops_when_the_answer_admits_the_evidence_is_silent() -> None:
    assert ask(verified_service(HEDGED)).confidence < ask(verified_service(GROUNDED)).confidence


def test_returns_sources_instead_of_the_answer_below_the_threshold() -> None:
    result = ask(verified_service(HEDGED, 0.99))
    assert result.abstained
    assert 'could not be confirmed with enough confidence' in result.answer
    assert [item.section_identifier for item in result.citations] == ['188']
    assert result.confidence is not None


def test_rejects_an_invalid_threshold() -> None:
    with pytest.raises(ValueError, match='Invalid minimum confidence'):
        verified_service(GROUNDED, 1.5)
