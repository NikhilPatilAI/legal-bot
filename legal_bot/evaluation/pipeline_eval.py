"""End-to-end evaluation through the real query service.

Nothing here builds an answer: each case is sent to LegalRagService.query
exactly as an authenticated request would be, so scope checks, retrieval,
composition, verification and abstention all run. The composer receives only
the question and retrieved evidence; reference facts are used after the fact
for scoring and never enter the pipeline.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from legal_bot.errors import AppError
from legal_bot.evaluation.legal_eval_dataset import LegalEvalCase, LegalEvalDataset
from legal_bot.jsregex import js_re, js_slice, lower, nfkc, round3
from legal_bot.rag_service import LegalRagService, RagQueryResult
from legal_bot.types import RagEvidence, RagQueryInput
from legal_bot.verification.claim_verifier import (
    AnswerVerificationReport,
    AnswerVerifier,
    content_tokens,
    extract_numbers,
)

VERIFIER_WITHHELD_PREFIX = 'The drafted answer could not be verified'
LOW_CONFIDENCE_PREFIX = 'The answer could not be confirmed with enough confidence'


class RecordingAnswerVerifier:
    """Captures the verification report of the most recent answer without
    changing what the service does with it. Cases run one at a time."""

    def __init__(self, inner: AnswerVerifier) -> None:
        self.inner = inner
        self.reset()

    def reset(self) -> None:
        self.last: AnswerVerificationReport | None = None
        # The draft and the evidence it was checked against, so a withheld
        # draft can be re-verified offline without calling the model again.
        self.last_answer: str | None = None
        self.last_evidence_chunk_ids: list[str] = []

    async def verify(self, answer: str, evidence: Sequence[RagEvidence]) -> AnswerVerificationReport:
        self.last_answer = answer
        self.last_evidence_chunk_ids = [item.chunk_id for item in evidence]
        self.last = await self.inner.verify(answer, evidence)
        return self.last


@dataclass
class PipelineCaseResult:
    id: str
    split: str | None
    type: str
    attempt: int
    abstained: bool
    expect_abstention: bool
    error_code: str | None
    answer: str
    # Service confidence in a verified answer (None without a verifier).
    confidence: float | None
    # Answer replaced by its sources because confidence was below the threshold.
    low_confidence: bool
    # Fact coverage of that suppressed draft, for a risk-coverage curve. The
    # draft itself never reached a user.
    suppressed_draft_fact_coverage: float | None
    suppressed_draft_document_cited: bool | None
    answer_mode: str | None
    cited_sections: list[str]
    retrieved_sections: list[str]
    expected_sections: list[str]
    connected_sections: list[str]
    expected_provision_recall: float | None
    connected_provision_recall: float | None
    cited_documents: list[str]
    acceptable_document_cited: bool | None
    fact_coverage: float | None
    missing_facts: list[str]
    verification: dict[str, Any] | None
    applicable_date: str | None
    expected_version_id: str | None
    selected_version_id: str | None
    failure_categories: list[str]
    latency_ms: float


@dataclass
class PipelineEvalMetrics:
    case_count: int
    answerable_count: int
    refusal_count: int
    correct_abstention_rate: float | None
    missed_abstention_rate: float | None
    unnecessary_abstention_rate: float | None
    withheld_by_verifier_rate: float | None
    low_confidence_rate: float | None
    cited_provision_recall: float | None
    connected_provision_recall: float | None
    acceptable_document_hit_rate: float | None
    answer_fact_coverage: float | None
    verifier_unsupported_claim_rate: float | None
    temporal_version_accuracy: float | None
    error_rate: float
    latency_ms_p50: float
    latency_ms_p95: float
    failure_counts: dict[str, int]


@dataclass
class PipelineEvalRun:
    label: str
    result_limit: int
    repeats: int
    splits: list[str] | None
    metrics: PipelineEvalMetrics
    cases: list[PipelineCaseResult]


async def run_pipeline_evaluation(
    service: LegalRagService,
    dataset: LegalEvalDataset,
    label: str,
    result_limit: int = 8,
    repeats: int = 1,
    splits: Sequence[str] | None = None,
    recorder: RecordingAnswerVerifier | None = None,
    # Pause between cases, outside the measured latency, so a rate-limited
    # model deployment is not driven into throttling errors by the harness.
    pause_between_cases_ms: int = 0,
    on_case: Callable[[PipelineCaseResult], None] | None = None,
) -> PipelineEvalRun:
    chosen = list(splits) if splits is not None else None
    selected = [case for case in dataset.cases if chosen is None or (case.split or '') in chosen]
    cases: list[PipelineCaseResult] = []
    for attempt in range(1, repeats + 1):
        for case in selected:
            if cases and pause_between_cases_ms:
                await asyncio.sleep(pause_between_cases_ms / 1000)
            result = await evaluate_case(service, case, result_limit, attempt, recorder)
            cases.append(result)
            if on_case:
                on_case(result)
    return PipelineEvalRun(label, result_limit, repeats, chosen, summarize_pipeline(cases), cases)


async def evaluate_case(
    service: LegalRagService,
    case: LegalEvalCase,
    result_limit: int,
    attempt: int,
    recorder: RecordingAnswerVerifier | None = None,
) -> PipelineCaseResult:
    if recorder:
        recorder.reset()
    started = time.perf_counter()
    result: RagQueryResult | None = None
    error_code: str | None = None
    try:
        result = await service.query(
            RagQueryInput(
                question=case.question,
                legal_category=case.legal_category,
                jurisdiction=case.jurisdiction,
                result_limit=result_limit,
                as_of_date=case.as_of_date,
            ),
            f'eval_{case.id}_{attempt}',
        )
    except AppError as error:
        error_code = error.code
    except Exception:  # noqa: BLE001
        error_code = 'unexpected_error'
    latency_ms = round3((time.perf_counter() - started) * 1000)

    abstained = result.abstained if result else False
    answer = result.answer if result else ''
    cited_sections = unique_upper([item.section_identifier for item in (result.citations if result else [])])
    retrieved_sections = unique_upper(
        [item.section_identifier for item in (result.retrieved_sources if result else [])]
    )
    report = recorder.last if recorder else None
    withheld = abstained and answer.startswith(VERIFIER_WITHHELD_PREFIX)
    low_confidence = abstained and answer.startswith(LOW_CONFIDENCE_PREFIX)
    answered = result is not None and not abstained
    suppressed = recorder.last_answer if low_confidence and recorder else None
    suppressed_coverage = (
        None
        if suppressed is None or not case.expected_facts
        else round3(sum(1 for fact in case.expected_facts if fact_present(suppressed, fact)) / len(case.expected_facts))
    )
    expected_recall = (
        recall(cited_sections, case.expected_sections)
        if case.expected_sections and not case.expect_abstention
        else None
    )
    connected_recall = recall(cited_sections, case.connected_sections) if case.connected_sections else None
    missing = (
        [fact for fact in case.expected_facts if not fact_present(answer, fact)]
        if answered
        else list(case.expected_facts)
    )
    coverage = (
        None
        if case.expect_abstention or not case.expected_facts
        else round3(1 - len(missing) / len(case.expected_facts))
    )
    cited_documents = list(dict.fromkeys(item.document_id for item in (result.citations if result else [])))
    acceptable_cited = (
        answered and any(document in cited_documents for document in case.acceptable_documents)
        if case.acceptable_documents
        else None
    )
    suppressed_cited = (
        any(document in cited_documents for document in case.acceptable_documents)
        if low_confidence and case.acceptable_documents
        else None
    )
    selected_version = version_from_result(result) if result else None
    expected_version = case.expected_version_id

    failures: list[str] = []
    if error_code:
        failures.append('error')
    elif case.expect_abstention and not abstained:
        failures.append('missed_abstention')
    elif not case.expect_abstention and abstained:
        failures.append(
            'withheld_by_verifier' if withheld else 'low_confidence' if low_confidence else 'unnecessary_abstention'
        )
    if answered and not case.expect_abstention:
        if expected_recall is not None and expected_recall < 1:
            failures.append('expected_provision_not_cited')
        if connected_recall is not None and connected_recall < 1:
            failures.append('connected_provision_not_cited')
        if acceptable_cited is False:
            failures.append('acceptable_document_not_cited')
        if missing:
            failures.append('expected_fact_missing')
        if report and report.claim_count > report.supported_claim_count:
            failures.append('unsupported_claims')
    if expected_version is not None and selected_version != expected_version and not abstained:
        failures.append('wrong_version')

    verification: dict[str, Any] | None = None
    if report:
        verification = {
            'claimCount': report.claim_count,
            'supportedClaimCount': report.supported_claim_count,
            'unsupportedClaimCount': report.unsupported_claim_count,
            'contradictedClaimCount': report.contradicted_claim_count,
            'unverifiedClaimCount': report.claim_count - report.supported_claim_count,
            'withheld': withheld,
        }
        # Kept only for withheld drafts, which never reach a user.
        if withheld and recorder:
            verification['draft'] = recorder.last_answer
            verification['evidenceChunkIds'] = recorder.last_evidence_chunk_ids
        verification['rejectedClaims'] = [
            {
                'text': claim.text,
                'status': claim.status,
                'reasons': claim.reasons,
                'supportScore': claim.support_score,
                'supportingText': js_slice(claim.supporting_text, 300) if claim.supporting_text is not None else None,
            }
            for claim in report.claims
            if claim.status != 'supported'
        ]

    return PipelineCaseResult(
        id=case.id,
        split=case.split,
        type=case.type,
        attempt=attempt,
        abstained=abstained,
        expect_abstention=case.expect_abstention,
        error_code=error_code,
        answer=answer,
        confidence=result.confidence if result else None,
        low_confidence=low_confidence,
        suppressed_draft_fact_coverage=suppressed_coverage,
        suppressed_draft_document_cited=suppressed_cited,
        answer_mode=result.answer_mode if result else None,
        cited_sections=cited_sections,
        retrieved_sections=retrieved_sections,
        expected_sections=case.expected_sections,
        connected_sections=case.connected_sections,
        expected_provision_recall=expected_recall if answered else None,
        connected_provision_recall=connected_recall if answered else None,
        cited_documents=cited_documents,
        acceptable_document_cited=acceptable_cited,
        fact_coverage=coverage if answered else (None if coverage is None else 0),
        missing_facts=missing,
        verification=verification,
        applicable_date=result.applicable_date if result else None,
        expected_version_id=expected_version,
        selected_version_id=selected_version,
        failure_categories=failures,
        latency_ms=latency_ms,
    )


def summarize_pipeline(cases: Sequence[PipelineCaseResult]) -> PipelineEvalMetrics:
    answerable = [item for item in cases if not item.expect_abstention]
    refusals = [item for item in cases if item.expect_abstention]
    answered = [item for item in answerable if not item.abstained and item.error_code is None]
    verified = [item for item in answered if item.verification is not None]
    failure_counts: dict[str, int] = {}
    for item in cases:
        for failure in item.failure_categories:
            failure_counts[failure] = failure_counts.get(failure, 0) + 1
    claims = sum(item.verification['claimCount'] for item in verified if item.verification)
    unsupported = sum(item.verification['unverifiedClaimCount'] for item in verified if item.verification)
    latencies = [item.latency_ms for item in cases]
    return PipelineEvalMetrics(
        case_count=len(cases),
        answerable_count=len(answerable),
        refusal_count=len(refusals),
        correct_abstention_rate=rate_or_none(refusals, lambda item: item.abstained),
        missed_abstention_rate=rate_or_none(refusals, lambda item: not item.abstained and not item.error_code),
        unnecessary_abstention_rate=rate_or_none(answerable, lambda item: item.abstained),
        withheld_by_verifier_rate=rate_or_none(
            answerable, lambda item: item.verification is not None and item.verification['withheld'] is True
        ),
        low_confidence_rate=rate_or_none(answerable, lambda item: item.low_confidence),
        cited_provision_recall=mean_or_none(
            [item.expected_provision_recall for item in answered if item.expected_provision_recall is not None]
        ),
        connected_provision_recall=mean_or_none(
            [item.connected_provision_recall for item in answered if item.connected_provision_recall is not None]
        ),
        acceptable_document_hit_rate=rate_or_none(
            [item for item in answerable if item.acceptable_document_cited is not None],
            lambda item: item.acceptable_document_cited is True,
        ),
        # Unanswered answerable cases count as zero coverage so an abstention
        # can never raise this number.
        answer_fact_coverage=mean_or_none(
            [item.fact_coverage or 0 for item in answerable if item.fact_coverage is not None]
        ),
        verifier_unsupported_claim_rate=None if claims == 0 else round3(unsupported / claims),
        temporal_version_accuracy=rate_or_none(
            [item for item in cases if item.expected_version_id is not None],
            lambda item: item.selected_version_id == item.expected_version_id,
        ),
        error_rate=0 if not cases else round3(sum(1 for item in cases if item.error_code) / len(cases)),
        latency_ms_p50=percentile(latencies, 50),
        latency_ms_p95=percentile(latencies, 95),
        failure_counts=failure_counts,
    )


def version_from_result(result: RagQueryResult) -> str | None:
    for warning in result.warnings:
        found = js_re(r'^Applied provision version: (\S+)', 'u').search(warning)
        if found:
            return found.group(1)
    return None


# A reference fact counts as present if it appears verbatim, or if a written
# (paraphrased) answer contains at least 80% of the fact's content words and
# every number the fact states. The same rule scores every composer, so
# extractive and model answers are compared on equal terms.
NUMBER_WORDS = js_re(
    r'^(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|lakhs|crore|crores|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)$',
    'u',
)


def fact_present(answer: str, fact: str) -> bool:
    if normalize_text(fact) in normalize_text(answer):
        return True

    # Words are compared by a five-letter stem ("connected" ~ "connection");
    # number words are left to the exact number check below.
    def stems(text: str) -> list[str]:
        return [js_slice(word, 5) for word in content_tokens(text) if not NUMBER_WORDS.search(word)]

    fact_words = list(dict.fromkeys(stems(fact)))
    fact_numbers = extract_numbers(fact)
    # Facts that are mostly a quantity ("one hundred and eighty-two days")
    # need their number and any remaining words.
    if len(fact_words) < 2 and not fact_numbers:
        return False
    answer_words = set(stems(answer))
    shared = sum(1 for word in fact_words if word in answer_words)
    answer_numbers = set(extract_numbers(answer))
    word_share = 1 if not fact_words else shared / len(fact_words)
    return word_share >= 0.8 and all(value in answer_numbers for value in fact_numbers)


def normalize_text(text: str) -> str:
    text = js_re(r'[‘’]', 'gu').sub("'", lower(nfkc(text)))
    return js_re(r'\s+', 'gu').sub(' ', text)


def unique_upper(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value.upper() for value in values))


def recall(found: Sequence[str], expected: Sequence[str]) -> float:
    if not expected:
        return 1
    return round3(sum(1 for item in expected if item.upper() in found) / len(expected))


def rate_or_none[T](items: Sequence[T], predicate: Callable[[T], bool]) -> float | None:
    if not items:
        return None
    return round3(sum(1 for item in items if predicate(item)) / len(items))


def mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    total = 0.0
    for value in values:
        total += value
    return round3(total / len(values))


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1)
    return round3(ordered[max(0, index)])
