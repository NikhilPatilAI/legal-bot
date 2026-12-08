"""The answer pipeline: scope checks, retrieval, drafting, claim verification.

Every stage runs inside one request deadline. Retrieval is synchronous SQLite
work, so it runs in a worker thread; the deadline is also checked on the wall
clock after each blocking stage, so an overrun is always reported as a timeout
and never followed by a billable model call.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from legal_bot.errors import AppError
from legal_bot.jsonable import to_json
from legal_bot.jsregex import js_re, js_slice, lower, matches, nfkc, round3, utf16_length
from legal_bot.questions import extract_section
from legal_bot.temporal.historical_provision_store import (
    HistoricalProvisionStore,
    Match,
    NotInForce,
    describe_interval,
)
from legal_bot.types import RagCorpusStatus, RagEvidence, RagQueryInput
from legal_bot.verification.claim_verifier import (
    AnswerVerificationReport,
    AnswerVerifier,
    content_tokens,
)

ComposerMode = Literal['deterministic_extract', 'azure_openai']


class RagRetriever(Protocol):
    """Synchronous: the service runs it in a worker thread."""

    def search(self, query: RagQueryInput) -> list[RagEvidence]: ...

    def status(self) -> RagCorpusStatus: ...


class RagComposer(Protocol):
    @property
    def mode(self) -> ComposerMode: ...

    async def compose(self, question: str, evidence: Sequence[RagEvidence]) -> str: ...


@dataclass
class Citation:
    document_id: str
    title: str
    authority: str
    section_identifier: str
    section_heading: str | None
    page_start: int
    page_end: int
    official_source_url: str | None
    effective_date: str | None
    retrieval_date: str
    sha256: str


@dataclass
class RetrievedSource:
    chunk_id: str
    section_identifier: str
    score: float


@dataclass
class RagQueryResult:
    answer: str
    abstained: bool
    answer_mode: ComposerMode
    citations: list[Citation]
    retrieved_sources: list[RetrievedSource]
    applicable_date: str | None
    warnings: list[str]
    corpus_limitations: list[str]
    request_id: str
    disclaimer: str
    # 0-1 score of how well the verifier matched the answer to its sources;
    # None when no answer was drafted or no verifier is configured.
    confidence: float | None = None


@dataclass
class RagProgressEvent:
    stage: Literal['checking_scope', 'retrieving_sources', 'drafting_answer']
    message: str


ProgressReporter = Callable[[RagProgressEvent], None]

# Words that name the section rather than its subject; they cannot show that a
# question is about a particular recorded fragment.
TEMPORAL_GENERIC_TOKENS = frozenset(
    token
    for word in ['corporate', 'social', 'responsibility', 'csr', 'board', 'directors', 'companies', 'provision']
    for token in content_tokens(word)
)

DISCLAIMER = (
    'Legal information only; not legal advice. Verify the current official text and consult a '
    'qualified professional for your circumstances.'
)
MAX_ACTIVE_QUERIES = 4


class _QuerySlot:
    """One of the MAX_ACTIVE_QUERIES slots. It is held until the request is
    over and every worker thread the request started has finished: a cancelled
    request cannot stop a SQLite search that is already running."""

    def __init__(self, release: Callable[[], None]) -> None:
        self._lock = threading.Lock()
        self._holders = 1
        self._release = release

    def hold(self) -> None:
        with self._lock:
            self._holders += 1

    def drop(self) -> None:
        with self._lock:
            self._holders -= 1
            free = self._holders == 0
        if free:
            self._release()


class _WorkerShare:
    """A worker call's hold on a slot. Exactly one side drops it: the thread
    when it finishes, or the caller when the call was cancelled before the
    thread started (the thread then never runs the work)."""

    def __init__(self, slot: _QuerySlot) -> None:
        self._slot = slot
        self._lock = threading.Lock()
        self._state: Literal['queued', 'running', 'abandoned'] = 'queued'
        slot.hold()

    def run[T](self, function: Callable[[], T]) -> T:
        with self._lock:
            if self._state == 'abandoned':
                raise RuntimeError('Worker call was cancelled before it started')
            self._state = 'running'
        try:
            return function()
        finally:
            self._slot.drop()

    def abandon(self) -> None:
        with self._lock:
            queued = self._state == 'queued'
            if queued:
                self._state = 'abandoned'
        if queued:
            self._slot.drop()


_current_slot: contextvars.ContextVar[_QuerySlot | None] = contextvars.ContextVar('query_slot', default=None)


async def _in_worker[T](function: Callable[[], T]) -> T:
    """Run blocking work in a worker thread, holding the request's slot until
    the thread is done even if the request is cancelled first."""
    slot = _current_slot.get()
    if slot is None:
        return await asyncio.to_thread(function)
    share = _WorkerShare(slot)
    try:
        return await asyncio.to_thread(share.run, function)
    except asyncio.CancelledError:
        share.abandon()
        raise


def _timeout() -> AppError:
    return AppError(504, 'rag_timeout', 'The legal answer request timed out.')


def _json_bytes(value: Any) -> int:
    return len(json.dumps(to_json(value), ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


@dataclass
class LegalRagService:
    retriever: RagRetriever
    composer: RagComposer
    timeout_ms: int = 30_000
    verifier: AnswerVerifier | None = None
    verification_threshold: float = 0.5
    history: HistoricalProvisionStore | None = None
    # Selective answering: a verified answer whose confidence is below this is
    # replaced by the sources alone. 0 disables it.
    minimum_confidence: float = 0
    _active_queries: int = field(default=0, init=False)
    _slots_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.timeout_ms, int) or self.timeout_ms <= 0:
            raise ValueError('Invalid RAG deadline')
        if not 0 < self.verification_threshold <= 1:
            raise ValueError('Invalid verification threshold')
        if not 0 <= self.minimum_confidence <= 1:
            raise ValueError('Invalid minimum confidence')

    def status(self) -> RagCorpusStatus:
        return self.retriever.status()

    async def query(
        self, query: RagQueryInput, request_id: str, report_progress: ProgressReporter | None = None
    ) -> RagQueryResult:
        with self._slots_lock:
            if self._active_queries >= MAX_ACTIVE_QUERIES:
                raise AppError(429, 'rag_busy', 'The legal answer service is busy. Try again later.')
            self._active_queries += 1
        slot = _QuerySlot(self._release_slot)
        token = _current_slot.set(slot)
        started = time.perf_counter()

        def check_deadline() -> None:
            if (time.perf_counter() - started) * 1000 > self.timeout_ms:
                raise _timeout()

        try:
            async with asyncio.timeout(self.timeout_ms / 1000):
                return await self._query_within_deadline(query, request_id, check_deadline, report_progress)
        except TimeoutError as error:
            raise _timeout() from error
        finally:
            _current_slot.reset(token)
            slot.drop()

    def _release_slot(self) -> None:
        with self._slots_lock:
            self._active_queries -= 1

    async def _query_within_deadline(
        self,
        query: RagQueryInput,
        request_id: str,
        check_deadline: Callable[[], None],
        report_progress: ProgressReporter | None,
    ) -> RagQueryResult:
        question = nfkc(query.question).strip()
        if (
            not question
            or len(question) > 4_000
            or len(question.encode('utf-8')) > 16_000
            or not isinstance(query.result_limit, int)
            or not 1 <= query.result_limit <= 10
        ):
            raise AppError(422, 'validation_failed', 'Question or result limit is outside the supported range.')
        query = replace(query, question=question)
        progress = report_progress or (lambda event: None)
        progress(RagProgressEvent('checking_scope', 'Checking the question against the enabled legal corpus'))
        limitations = (await _in_worker(self.retriever.status)).limitations
        if lower(query.jurisdiction) != 'india' or query.legal_category not in ('all', 'corporate'):
            return self._abstention(
                request_id, 'The requested jurisdiction or legal category is outside this test corpus.', limitations
            )
        if asks_for_case_outcome_or_live_data(query.question):
            return self._abstention(
                request_id,
                'The question asks about a particular case, a prediction or live data. The official texts in '
                'this corpus state the rules but cannot answer that; check the relevant portal or authority.',
                limitations,
            )
        if explicitly_requests_foreign_law(query.question) or names_foreign_authority(query.question):
            return self._abstention(
                request_id,
                'The question explicitly requests a foreign jurisdiction that is outside this India-only test corpus.',
                limitations,
            )
        if explicitly_requests_criminal_violence_law(query.question):
            return self._abstention(
                request_id,
                'The enabled corpus does not contain sufficient relevant criminal-law evidence to answer homicide '
                'or punishment questions reliably. No supported answer or citation is available from this corpus. '
                "If anyone may be in immediate danger, call India's emergency number 112.",
                limitations,
            )
        if query.as_of_date and not self.history:
            return self._abstention(
                request_id,
                'Historical retrieval is unavailable because this source has no verified effective-date interval.',
                limitations,
                query.as_of_date,
            )

        progress(RagProgressEvent('retrieving_sources', 'Retrieving matching legal sources'))
        try:
            evidence = await _in_worker(lambda: self.retriever.search(query))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            raise AppError(503, 'search_unavailable', 'The legal corpus search is temporarily unavailable.') from error
        check_deadline()
        if not evidence:
            return self._abstention(
                request_id, 'The available official evidence is insufficient to answer this question.', limitations
            )

        requested = extract_section(query.question)
        if requested and not any(item.section_identifier == requested for item in evidence):
            return self._abstention(
                request_id, f'Section {requested} was not found in the enabled source.', limitations, query.as_of_date
            )

        # As-of-date questions never use the undated corpus text. The provision
        # is the section named in the question or, failing that, the top
        # retrieved section; only its verified historical versions become evidence.
        temporal_warnings: list[str] = []
        applicable_date: str | None = None
        if query.as_of_date and self.history:
            temporal = self._select_historical_evidence(
                query.question, query.as_of_date, requested or evidence[0].section_identifier, requested is None
            )
            if isinstance(temporal, str):
                return self._abstention(request_id, temporal, limitations, query.as_of_date)
            selected, temporal_warnings = temporal
            applicable_date = query.as_of_date
        else:
            selected = evidence[: query.result_limit]
            amended = set(self.history.amended_sections() if self.history else [])
            for section in dict.fromkeys(item.section_identifier.upper() for item in selected):
                if section in amended:
                    temporal_warnings.append(
                        f'Section {section} has recorded amendments; the indexed text may not be the version in '
                        'force today. Ask with an as-of date to use verified historical text.'
                    )
        if _json_bytes(selected) > 80_000:
            raise AppError(502, 'search_invalid_response', 'The legal corpus returned an unsupported response.')
        warnings = list(
            dict.fromkeys(
                [
                    *(
                        []
                        if applicable_date
                        else [
                            'The enabled source has legalStatus "unknown" and is not verified as a current '
                            'consolidation.'
                        ]
                    ),
                    *temporal_warnings,
                    *(
                        ['This answer is a deterministic evidence summary, not live model generation.']
                        if self.composer.mode == 'deterministic_extract'
                        else []
                    ),
                ]
            )
        )
        progress(RagProgressEvent('drafting_answer', 'Drafting an answer from the retrieved sources'))
        try:
            answer = await self.composer.compose(query.question, selected)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            raise AppError(503, 'model_unavailable', 'The legal answer model is temporarily unavailable.') from error
        if not answer.strip() or len(answer.encode('utf-8')) > 32_000:
            raise AppError(502, 'model_invalid_response', 'The answer provider returned an invalid response.')
        if answer.startswith('LEGALBOT_ABSTAIN:'):
            reason = (
                answer[len('LEGALBOT_ABSTAIN:') :].strip()
                or 'The available official evidence is insufficient to answer this question.'
            )
            return self._abstention(request_id, reason, limitations, applicable_date)

        # Post-generation verification. Every material statement in the drafted
        # answer is checked against the exact evidence given to the composer. A
        # contradicted claim, a fabricated section citation or quotation, or a
        # supported-claim rate below the threshold withholds the answer. Claims
        # the verifier could not check count as not supported: the policy fails
        # closed. This runs inside the shared request deadline.
        confidence: float | None = None
        if self.verifier:
            verification = await self.verifier.verify(answer, selected)
            check_deadline()
            fails = verification.claim_count > 0 and (
                verification.contradicted_claim_count > 0
                or verification.unverified_citation_count > 0
                or verification.unverified_quotation_count > 0
                or verification.supported_claim_rate < self.verification_threshold
            )
            if fails:
                return self._abstention(
                    request_id,
                    'The drafted answer could not be verified against the retrieved official sources, so it was '
                    'withheld. Please rephrase or consult the cited provisions directly.',
                    limitations,
                    applicable_date,
                )
            confidence = answer_confidence(answer, verification)
            if confidence < self.minimum_confidence:
                result = self._abstention(
                    request_id,
                    'The answer could not be confirmed with enough confidence, so it is not shown. The most '
                    'relevant official sources are listed below.',
                    limitations,
                    applicable_date,
                )
                result.citations = citations_of(selected)
                result.confidence = confidence
                return result
            warnings.append(
                f'Answer verification ({verification.verifier_mode}, lexical screen, not legal review): '
                f'{verification.supported_claim_count} of {verification.claim_count} statements were matched '
                'to retrieved sources.'
            )
            if verification.unverified_claim_count > 0:
                warnings.append(
                    f'{verification.unverified_claim_count} statement(s) could not be semantically checked because '
                    'the verifier was unavailable.'
                )
            if verification.qualification_not_mentioned_sections:
                page = js_re(r'^page\s', 'iu')
                named = ', '.join(
                    f'page {js_re(r"^page\s+", "iu").sub("", item, count=1)}'
                    if page.search(item)
                    else f'section {item}'
                    for item in verification.qualification_not_mentioned_sections
                )
                warnings.append(
                    f'The cited text of {named} contains provisos or exceptions that this answer does not mention.'
                )

        return RagQueryResult(
            answer=answer,
            abstained=False,
            answer_mode=self.composer.mode,
            citations=citations_of(selected),
            retrieved_sources=[
                RetrievedSource(item.chunk_id, item.section_identifier, item.score) for item in selected
            ],
            applicable_date=applicable_date,
            warnings=warnings,
            corpus_limitations=limitations,
            request_id=request_id,
            disclaimer=DISCLAIMER,
            confidence=confidence,
        )

    def _select_historical_evidence(
        self, question: str, as_of_date: str, section: str, inferred: bool
    ) -> tuple[list[RagEvidence], list[str]] | str:
        """Verified historical evidence and its warnings, or the reason to abstain."""
        assert self.history is not None
        history = self.history
        label = section.upper()
        if as_of_date > time.strftime('%Y-%m-%d', time.gmtime()):
            return 'The requested date is in the future, so the applicable law cannot be established.'
        resolutions = history.resolve(section, as_of_date)
        if resolutions[0].kind == 'unknown_section':
            return (
                f'No verified historical text is recorded for Section {label}, so its version on {as_of_date} '
                'cannot be established.'
            )
        # A recorded fragment only answers the question if the question is
        # about that fragment. Otherwise a question about an unrecorded part of
        # the same section would be answered from unrelated historical text.
        question_tokens = {token for token in content_tokens(question) if token not in TEMPORAL_GENERIC_TOKENS}

        def relevant(fragment_text: str) -> bool:
            fragment_tokens = set(content_tokens(fragment_text))
            return sum(1 for token in question_tokens if token in fragment_tokens) >= 2

        matched = [
            item
            for item in resolutions
            if isinstance(item, Match) and relevant(f'{item.fragment.label} {item.version.text}')
        ]
        if not matched and any(item.kind == 'match' for item in resolutions):
            return (
                f'The question concerns a part of Section {label} for which no verified historical text is '
                f'recorded, so its version on {as_of_date} cannot be established.'
            )
        not_in_force = [item for item in resolutions if isinstance(item, NotInForce)]
        if not matched:
            if not_in_force and not any(item.kind == 'unverified_version' for item in resolutions):
                earliest = sorted(item.commencement for item in not_in_force)[0]
                return (
                    f'The recorded parts of Section {label} were not in force on {as_of_date}; the earliest '
                    f'recorded commencement is {earliest}.'
                )
            return (
                f'No verified version of Section {label} is recorded for {as_of_date}, so the applicable text '
                'cannot be established.'
            )
        warnings = [
            *(
                [
                    f'The as-of date was applied to Section {label}, the top retrieved provision; name the section '
                    'in the question if a different provision is intended.'
                ]
                if inferred
                else []
            ),
            *(
                f'Applied provision version: {item.version.version_id} (Section {item.fragment.section}, '
                f'{item.fragment.label}; in force {describe_interval(item.version)}; date evidence '
                f'{item.version.date_review.replace("_", " ")}).'
                for item in matched
            ),
            f'Historical text covers only the recorded fragments of Section {label}; other parts of the section '
            f'are not answered for {as_of_date}.',
        ]
        for item in resolutions:
            if item.kind == 'not_in_force':
                warnings.append(f'{item.fragment.label} was not yet in force on {as_of_date}.')
            if item.kind in ('unverified_version', 'unknown_date'):
                warnings.append(
                    f'{item.fragment.label} is excluded because no verified version is recorded for {as_of_date}.'
                )
        return [history.to_evidence(item.fragment, item.version) for item in matched], warnings

    def _abstention(
        self, request_id: str, answer: str, limitations: list[str], applicable_date: str | None = None
    ) -> RagQueryResult:
        return RagQueryResult(
            answer=answer,
            abstained=True,
            answer_mode=self.composer.mode,
            citations=[],
            retrieved_sources=[],
            applicable_date=applicable_date,
            warnings=[],
            corpus_limitations=limitations,
            request_id=request_id,
            disclaimer=DISCLAIMER,
            confidence=None,
        )


def citations_of(selected: Sequence[RagEvidence]) -> list[Citation]:
    unique: dict[str, RagEvidence] = {}
    for item in selected:
        unique.setdefault(f'{item.document_id}|{item.section_identifier}|{item.page_start}|{item.page_end}', item)
    return [
        Citation(
            document_id=item.document_id,
            title=item.title,
            authority=item.authority,
            section_identifier=item.section_identifier,
            section_heading=item.section_heading,
            page_start=item.page_start,
            page_end=item.page_end,
            official_source_url=item.official_source_url,
            effective_date=item.effective_date,
            retrieval_date=item.retrieval_date,
            sha256=item.sha256,
        )
        for item in unique.values()
    ]


# Phrases with which a drafted answer admits that the evidence does not settle
# the question. Such answers are often "correct" about the evidence but do not
# answer the user.
HEDGE_PATTERN = js_re(
    r'\b(?:does not (?:state|specify|say|mention|provide)|do not (?:state|specify|say|mention)|is not (?:stated|specified|clear)|not (?:specified|stated) in|cannot be (?:confirmed|determined)|unclear from)\b',
    'iu',
)


def answer_confidence(answer: str, report: AnswerVerificationReport) -> float:
    """Confidence in a verified answer, from 0 to 1.

    Share of claims supported × mean support score of the supported claims,
    halved when the answer hedges. Every factor is visible in the report."""
    if report.claim_count == 0:
        return 0
    supported = [claim for claim in report.claims if claim.status == 'supported']
    if not supported:
        return 0
    total = 0.0
    for claim in supported:
        total += min(1, max(0, claim.support_score))
    mean_support = total / len(supported)
    hedge_penalty = 0.5 if HEDGE_PATTERN.search(answer) else 1
    return round3(report.supported_claim_rate * mean_support * hedge_penalty)


class DeterministicExtractComposer:
    """Verbatim source sentences ranked by overlap with the question. No model."""

    mode: ComposerMode = 'deterministic_extract'

    async def compose(self, question: str, evidence: Sequence[RagEvidence]) -> str:
        # Question words are weighted by rarity among the candidate sentences,
        # so a word every page repeats (the Act's own name) does not outrank the
        # specific term asked about. Ties keep evidence order.
        question_tokens = list(dict.fromkeys(content_tokens(question)))
        candidates = list(dict.fromkeys(sentence for item in evidence for sentence in readable_sentences(item.text)))
        sentence_tokens = [set(content_tokens(sentence)) for sentence in candidates]
        weight = {
            token: math.log(1 + len(candidates) / max(1, sum(1 for tokens in sentence_tokens if token in tokens)))
            for token in question_tokens
        }

        def overlap(tokens: set[str]) -> float:
            score = 0.0
            for token, value in weight.items():
                if token in tokens:
                    score += value
            return score

        ranked = sorted(
            ((overlap(sentence_tokens[index]), index, sentence) for index, sentence in enumerate(candidates)),
            key=lambda item: (-item[0], item[1]),
        )
        sentences = [sentence for _, _, sentence in ranked[:5]]
        if not sentences:
            return ''
        blocks = ['## Summary', '', *(f'- {sentence}' for sentence in sentences[:3])]
        if js_re(r'\b(?:checklist|steps?|what (?:do|should)|how (?:do|should))\b', 'iu').search(question):
            blocks += [
                '',
                '## Compliance checklist',
                '',
                *(f'- [ ] {item}' for item in compliance_checklist(sentences)),
            ]
        return '\n'.join(blocks)


def readable_sentences(text: str) -> list[str]:
    normalized = js_re(r'\s+', 'gu').sub(' ', nfkc(text)).strip()
    # Statutory text often chains sub-sections with ":" or ";" rather than a
    # full stop; those boundaries are split too so one long page is not a
    # single oversized "sentence" that the length filter discards.
    parts = js_re(r'(?<=[.!?])\s+(?=(?:\(\d+\)\s*)?[A-Z])|(?<=[:;])\s+(?=\(\d{1,3}\)\s|Provided\b)', 'u').split(
        normalized
    )
    sentences = [js_re(r'^\(\d+\)\s*', 'u').sub('', part, count=1).strip() for part in parts]
    return [
        sentence
        for sentence in sentences
        if 35 <= utf16_length(sentence) <= 700 and looks_like_english_legal_text(sentence)
    ]


LEGAL_ENGLISH = frozenset(
    [
        'a',
        'and',
        'application',
        'be',
        'board',
        'class',
        'company',
        'date',
        'directors',
        'each',
        'every',
        'fee',
        'filed',
        'for',
        'form',
        'from',
        'has',
        'heading',
        'in',
        'is',
        'notice',
        'of',
        'on',
        'opposition',
        'publication',
        'registration',
        'section',
        'shall',
        'source',
        'test',
        'text',
        'the',
        'to',
        'trademark',
        'under',
        'verified',
        'where',
        'which',
        'with',
        'within',
    ]
)


def looks_like_english_legal_text(sentence: str) -> bool:
    if js_re(r'(?:Hkk|jkti|vlk|μ|\[[A-Za-z]|=[A-Za-z])', 'u').search(js_slice(sentence, 100)):
        return False
    words = matches(js_re(r'[a-z]{2,}', 'gu'), lower(sentence))
    return len(words) >= 5 and sum(1 for word in words if word in LEGAL_ENGLISH) >= 3


def compliance_checklist(sentences: Sequence[str]) -> list[str]:
    source = ' '.join(sentences)
    checklist: list[str] = []
    if js_re(r'Form\s+TM-O', 'iu').search(source):
        checklist.append('Prepare the notice of opposition in Form TM-O.')
    deadline = js_re(r'within\s+(\w+(?:\s+\w+){0,2})\s+from\s+the\s+date\s+of\s+publication', 'iu').search(source)
    if deadline:
        checklist.append(
            f'Record the Trade Marks Journal publication date and file within {deadline.group(1)} of publication.'
        )
    if js_re(r'fee\s+in\s+respect\s+of\s+each\s+class', 'iu').search(source):
        checklist.append('For a multi-class application, account for the filing fee for every class opposed.')
    if not checklist:
        checklist += [f'Verify and document this source requirement: {sentence}' for sentence in sentences[:4]]
    checklist.append('Verify the current official rule and applicable fee before filing.')
    return list(dict.fromkeys(checklist))


def explicitly_requests_foreign_law(question: str) -> bool:
    return bool(
        js_re(
            r'\b(?:france|french|germany|german|england|english law|united kingdom|uk|uk law|united states|u\.s\. law|us law|american law|delaware|new york law|california law|canada|canadian|australia|australian|singapore|singaporean|hong kong law|european union law|eu law)\b',
            'iu',
        ).search(question)
    )


def names_foreign_authority(question: str) -> bool:
    """Foreign registries and regulators named without a country (dev-4 refusals)."""
    return bool(
        js_re(r'\b(?:uspto|euipo|eu trade ?marks?|us trade ?marks?|companies house|hmrc|acra|asic)\b', 'iu').search(
            question
        )
    )


def asks_for_case_outcome_or_live_data(question: str) -> bool:
    """A particular person's case, a prediction or live data: an official text can
    state the rule but not the outcome, a filing's status or today's figures."""
    return bool(
        js_re(
            r'\bwill\s+(?:my|the\s+(?:nclt|nclat|tribunal|court|registrar|department|officer|authority))\b[^?]{0,80}\b(?:approve|approved|admit|admitted|accept|accepted|reject|rejected|grant|granted)\b',
            'iu',
        ).search(question)
        or js_re(r"\b(?:status of my|my [a-z ]{0,30}application (?:number|no\.?)|today'?s)\b", 'iu').search(question)
    )


def explicitly_requests_criminal_violence_law(question: str) -> bool:
    return bool(js_re(r'\b(?:kill(?:ed|ing)?|murder|homicide|manslaughter)\b', 'iu').search(question))
