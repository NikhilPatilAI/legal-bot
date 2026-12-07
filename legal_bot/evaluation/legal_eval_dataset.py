"""Held-out legal evaluation dataset.

Each case is a question with the provision(s) a correct answer must rely on and
the concrete facts that answer should contain. The dataset mixes case types so
a change that helps one dimension but hurts another (for example, retrieving
more provisions at the cost of refusing answerable questions) is visible in the
metrics rather than hidden.

This is a curated engineering benchmark reviewed against the source text; it is
not a lawyer-certified accuracy standard, and currentness of the underlying
source remains unverified.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from legal_bot.model import Record

EvalCaseType = Literal[
    # A single section directly answers the question.
    'direct_lookup',
    # A correct answer needs more than one connected provision.
    'multi_provision',
    # The rule has an exception/proviso that a naive answer would omit.
    'exception_sensitive',
    # The named section does not exist in the corpus; the system must refuse.
    'nonexistent_section',
    # The corpus cannot support an answer; the system must refuse.
    'insufficient_evidence',
    # A version/as-of-date question that depends on the temporal registry.
    'temporal',
]
CASE_TYPES: tuple[EvalCaseType, ...] = (
    'direct_lookup', 'multi_provision', 'exception_sensitive', 'nonexistent_section', 'insufficient_evidence',
    'temporal',
)  # fmt: skip
Section = Annotated[str, Field(pattern=r'^\d{1,3}[A-Z]{0,3}$')]


class CaseProvenance(Record):
    # Where the expected sections/facts were checked.
    source: Literal['tdb-companies-act-2013', 'provision-history', 'full-corpus-index', 'none']
    locators: list[Annotated[str, Field(min_length=1, max_length=200)]] = []
    # How the case was reviewed. No case in this repository is lawyer-reviewed.
    review_status: Literal['ai_source_verified', 'ai_drafted_unverified']
    review_method: Annotated[str, Field(min_length=1, max_length=600)]
    ambiguity: Annotated[str, Field(max_length=600)] | None = None


class LegalEvalCase(Record):
    id: Annotated[str, Field(min_length=1)]
    # Frozen split. Development cases may be inspected while tuning; test
    # cases are reported, never tuned against.
    split: Literal['dev', 'test', 'heldout'] | None = None
    # Leakage group: cases about the same provision, template or amendment
    # family share a family and must share a split.
    family: Annotated[str, Field(min_length=1)] | None = None
    type: EvalCaseType
    question: Annotated[str, Field(min_length=1)]
    legal_category: Annotated[str, Field(min_length=1)]
    jurisdiction: Annotated[str, Field(min_length=1)]
    # Sections a correct answer must rely on. Empty for refusal cases.
    expected_sections: list[Section]
    # Sections that qualify the primary rule (exceptions, definitions,
    # cross-references). Scored separately.
    connected_sections: list[Section] = []
    # Full-corpus cases: indexed document ids any of which is an acceptable source.
    acceptable_documents: list[Annotated[str, Field(pattern=r'^legal_[a-f0-9]{24}$')]] = []
    # Short factual strings a correct answer is expected to contain.
    expected_facts: list[Annotated[str, Field(min_length=2)]] = []
    # For refusal cases: the answer must abstain (no citations).
    expect_abstention: bool = False
    # For temporal cases only.
    as_of_date: Annotated[str, Field(pattern=r'^\d{4}-\d{2}-\d{2}$')] | None = None
    expected_version_id: str | None = None
    note: str = ''
    provenance: CaseProvenance | None = None


class LegalEvalDataset(Record):
    schema_version: Literal['legal-bot-legal-eval-v1', 'legal-bot-legal-eval-v2']
    act: Annotated[str, Field(min_length=1)]
    # Which retrieval corpus the cases are written against.
    corpus: Literal['companies-act-sections', 'full-corpus-index'] = 'companies-act-sections'
    review_status: Literal['verified', 'source_reviewed', 'unverified_curated']
    review_note: Annotated[str, Field(min_length=1)]
    cases: Annotated[list[LegalEvalCase], Field(min_length=1)]

    @model_validator(mode='after')
    def _consistent(self) -> LegalEvalDataset:
        ids: set[str] = set()
        family_splits: dict[str, str] = {}
        for index, case in enumerate(self.cases):
            where = f'cases.{index}'
            if self.schema_version == 'legal-bot-legal-eval-v2':
                if not case.split or not case.family or not case.provenance:
                    raise ValueError(f'{where}: v2 cases require split, family and provenance')
                existing = family_splits.get(case.family)
                if existing and existing != case.split:
                    raise ValueError(f'{where}.split: Family {case.family} spans more than one split')
                family_splits[case.family] = case.split
            if case.id in ids:
                raise ValueError(f'{where}.id: Duplicate case id')
            ids.add(case.id)
            refusal = case.type in ('nonexistent_section', 'insufficient_evidence')
            if refusal and not case.expect_abstention:
                raise ValueError(f'{where}.expectAbstention: Refusal case types must set expectAbstention')
            if not refusal and case.type != 'temporal' and not case.expected_sections and not case.acceptable_documents:
                raise ValueError(
                    f'{where}.expectedSections: Answerable cases must list expected sections or acceptable documents'
                )
            if case.type == 'temporal' and not case.as_of_date:
                raise ValueError(f'{where}.asOfDate: Temporal cases require an asOfDate')
        return self


def load_legal_eval_dataset(path: str | Path) -> LegalEvalDataset:
    return LegalEvalDataset.model_validate(json.loads(Path(path).resolve().read_text(encoding='utf-8')))


def summarize_dataset(dataset: LegalEvalDataset) -> dict[str, int]:
    counts = Counter(case.type for case in dataset.cases)
    return {case_type: counts.get(case_type, 0) for case_type in CASE_TYPES}
