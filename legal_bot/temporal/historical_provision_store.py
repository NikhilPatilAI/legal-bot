"""Historical provision text for as-of-date questions.

Each record holds the verbatim text of one provision fragment for one half-open
interval [effectiveFrom, effectiveTo), plus separate evidence for the text and
for the interval dates. Text and dates are reviewed separately because a
Gazette amendment Act can prove the wording while the date it took effect comes
from a different commencement notification.

Resolution never guesses: only records whose text is verified against a
primary source and whose dates meet the configured evidence level are used. A
date before the first usable record, inside a gap, or covered only by an
unverified record yields a non-match so the service abstains.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel

from legal_bot.types import RagEvidence

# primary_source_verified: checked verbatim against an official government
#   publication (Gazette text, official consolidated Act).
# secondary_corroborated: consistent across at least two independent reputable
#   secondary sources, and the governing mechanism is itself verified in a
#   primary source. Not independently legal-reviewed.
# unverified: recorded for research only; never used to answer.
EvidenceLevel = Literal['primary_source_verified', 'secondary_corroborated', 'unverified']
LEVEL_RANK = {'unverified': 0, 'secondary_corroborated': 1, 'primary_source_verified': 2}


def _calendar_date(value: str) -> str:
    if len(value) != 10 or value[4] != '-' or value[7] != '-':
        raise ValueError('Expected a real calendar date')
    try:
        dt.date.fromisoformat(value)
    except ValueError as error:
        raise ValueError('Expected a real calendar date') from error
    return value


def _url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ('http', 'https') or not parts.netloc:
        raise ValueError('Expected a URL')
    return value


def _instant(value: str) -> str:
    if not value.endswith('Z'):
        raise ValueError('Expected an ISO 8601 UTC time')
    dt.datetime.fromisoformat(value)
    return value


CalendarDate = Annotated[str, AfterValidator(_calendar_date)]
Url = Annotated[str, AfterValidator(_url)]
Instant = Annotated[str, AfterValidator(_instant)]
Identifier = Annotated[str, Field(pattern=r'^[a-z0-9-]{3,80}$')]


class _Model(BaseModel):
    model_config = ConfigDict(extra='forbid', alias_generator=to_camel, populate_by_name=True, frozen=True)


class Source(_Model):
    source_id: Identifier
    title: Annotated[str, Field(min_length=1, max_length=300)]
    publisher: Annotated[str, Field(min_length=1, max_length=200)]
    kind: Literal[
        'gazette_act',
        'gazette_notification',
        'official_reproduction',
        'secondary_reproduction',
        'secondary_report',
    ]
    official: bool
    url: Url
    retrieved_at: Instant | None
    sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')] | None
    note: Annotated[str, Field(max_length=600)] = ''


class Locator(_Model):
    source_id: str
    locator: Annotated[str, Field(min_length=1, max_length=200)]
    page_start: Annotated[int, Field(gt=0)] | None = None
    page_end: Annotated[int, Field(gt=0)] | None = None
    excerpt: Annotated[str, Field(max_length=600)] | None = None


class HistoricalVersion(_Model):
    version_id: Identifier
    effective_from: CalendarDate
    effective_to: CalendarDate | None
    text: Annotated[str, Field(min_length=20, max_length=8_000)]
    text_evidence: Annotated[list[Locator], Field(min_length=1)]
    text_review: EvidenceLevel
    effective_from_evidence: Annotated[list[Locator], Field(min_length=1)]
    effective_to_evidence: list[Locator] = []
    date_review: EvidenceLevel
    review_method: Annotated[str, Field(min_length=1, max_length=600)]
    reviewed_at: CalendarDate
    ambiguity: Annotated[str, Field(max_length=800)] | None

    @model_validator(mode='after')
    def _ordered(self) -> HistoricalVersion:
        if self.effective_to and not self.effective_from < self.effective_to:
            raise ValueError('effectiveFrom must precede effectiveTo')
        return self


class InForceFrom(_Model):
    date: CalendarDate
    review: EvidenceLevel
    evidence: list[Locator]


class ProvisionFragment(_Model):
    fragment_id: Identifier
    section: Annotated[str, Field(pattern=r'^\d{1,3}[A-Z]{0,3}$')]
    heading: Annotated[str, Field(min_length=1, max_length=300)]
    label: Annotated[str, Field(min_length=1, max_length=200)]
    # Date the fragment itself came into force (section commencement, or the
    # date an inserted sub-section commenced). Earlier dates are reported as
    # "not in force" rather than "unknown".
    in_force_from: InForceFrom | None
    versions: Annotated[list[HistoricalVersion], Field(min_length=1)]


class ProvisionHistoryDocument(_Model):
    schema_version: Literal['legal-bot-provision-history-v1']
    act: Annotated[str, Field(min_length=1)]
    document_id: Annotated[str, Field(min_length=1)]
    review_note: Annotated[str, Field(min_length=1, max_length=2_000)]
    sources: Annotated[list[Source], Field(min_length=1)]
    fragments: Annotated[list[ProvisionFragment], Field(min_length=1)]

    @model_validator(mode='after')
    def _consistent(self) -> ProvisionHistoryDocument:
        sources = {source.source_id: source for source in self.sources}
        version_ids: set[str] = set()
        for fragment in self.fragments:
            ordered = sorted(fragment.versions, key=lambda version: version.effective_from)
            for previous, current in zip(ordered, ordered[1:], strict=False):
                if previous.effective_to is None or previous.effective_to > current.effective_from:
                    raise ValueError(f'Overlapping intervals in {fragment.fragment_id}')
            for version in fragment.versions:
                if version.version_id in version_ids:
                    raise ValueError(f'Duplicate versionId {version.version_id}')
                version_ids.add(version.version_id)
                for locator in [
                    *version.text_evidence,
                    *version.effective_from_evidence,
                    *version.effective_to_evidence,
                ]:
                    if locator.source_id not in sources:
                        raise ValueError(f'Unknown sourceId {locator.source_id}')
                if version.text_review == 'primary_source_verified' and not any(
                    sources[locator.source_id].official for locator in version.text_evidence
                ):
                    raise ValueError(
                        f'{version.version_id} claims primary text review without an official source'
                    )
        return self


@dataclass(frozen=True)
class Match:
    fragment: ProvisionFragment
    version: HistoricalVersion
    next_version: HistoricalVersion | None
    kind: Literal['match'] = 'match'


@dataclass(frozen=True)
class NotInForce:
    fragment: ProvisionFragment
    commencement: str
    kind: Literal['not_in_force'] = 'not_in_force'


@dataclass(frozen=True)
class UnverifiedVersion:
    fragment: ProvisionFragment
    version: HistoricalVersion
    kind: Literal['unverified_version'] = 'unverified_version'


@dataclass(frozen=True)
class UnknownDate:
    fragment: ProvisionFragment
    kind: Literal['unknown_date'] = 'unknown_date'


@dataclass(frozen=True)
class UnknownSection:
    section: str
    kind: Literal['unknown_section'] = 'unknown_section'


HistoricalResolution = Match | NotInForce | UnverifiedVersion | UnknownDate | UnknownSection
MinimumDateEvidence = Literal['primary_source_verified', 'secondary_corroborated']


class HistoricalProvisionStore:
    def __init__(
        self,
        document: ProvisionHistoryDocument,
        minimum_date_evidence: MinimumDateEvidence = 'secondary_corroborated',
    ) -> None:
        self.document = document
        # Minimum evidence level accepted for interval dates. Text must always
        # be verified against a primary source.
        self.minimum_date_evidence = minimum_date_evidence
        self.by_section: dict[str, list[ProvisionFragment]] = {}
        for fragment in document.fragments:
            ordered = fragment.model_copy(
                update={'versions': sorted(fragment.versions, key=lambda version: version.effective_from)}
            )
            self.by_section.setdefault(fragment.section.upper(), []).append(ordered)

    @classmethod
    def from_file(
        cls, path: str | Path, minimum_date_evidence: MinimumDateEvidence = 'secondary_corroborated'
    ) -> HistoricalProvisionStore:
        document = ProvisionHistoryDocument.model_validate(
            json.loads(Path(path).resolve().read_text(encoding='utf-8'))
        )
        return cls(document, minimum_date_evidence)

    def covers(self, section: str) -> bool:
        return section.upper() in self.by_section

    def fragments(self, section: str) -> list[ProvisionFragment]:
        return self.by_section.get(section.upper(), [])

    def is_usable(self, version: HistoricalVersion) -> bool:
        return (
            version.text_review == 'primary_source_verified'
            and LEVEL_RANK[version.date_review] >= LEVEL_RANK[self.minimum_date_evidence]
        )

    def resolve(self, section: str, as_of_date: str) -> list[HistoricalResolution]:
        """Resolves every recorded fragment of a section for an ISO date."""
        fragments = self.fragments(section)
        if not fragments:
            return [UnknownSection(section.upper())]
        return [self._resolve_fragment(fragment, as_of_date) for fragment in fragments]

    def _resolve_fragment(self, fragment: ProvisionFragment, as_of_date: str) -> HistoricalResolution:
        commencement = fragment.in_force_from
        if (
            commencement
            and LEVEL_RANK[commencement.review] >= LEVEL_RANK[self.minimum_date_evidence]
            and as_of_date < commencement.date
        ):
            return NotInForce(fragment, commencement.date)
        for index, version in enumerate(fragment.versions):
            if as_of_date >= version.effective_from and (
                version.effective_to is None or as_of_date < version.effective_to
            ):
                if not self.is_usable(version):
                    return UnverifiedVersion(fragment, version)
                following = fragment.versions[index + 1] if index + 1 < len(fragment.versions) else None
                return Match(fragment, version, following)
        return UnknownDate(fragment)

    def amended_sections(self) -> list[str]:
        """Sections with more than one usable version: provisions known to be amended.

        Used to warn when an undated question retrieves text from a corpus whose
        currentness is unknown."""
        return [
            section
            for section, fragments in self.by_section.items()
            if any(sum(1 for version in fragment.versions if self.is_usable(version)) > 1 for fragment in fragments)
        ]

    def to_evidence(self, fragment: ProvisionFragment, version: HistoricalVersion) -> RagEvidence:
        locator = version.text_evidence[0]
        source = next(source for source in self.document.sources if source.source_id == locator.source_id)
        return RagEvidence(
            chunk_id=f'history_{version.version_id}',
            document_id=self.document.document_id,
            title=f'{self.document.act} ({fragment.label}, version in force {describe_interval(version)})',
            authority=source.publisher,
            section_identifier=fragment.section,
            section_heading=f'{fragment.heading} ({fragment.label})',
            page_start=locator.page_start or 1,
            page_end=locator.page_end or locator.page_start or 1,
            official_source_url=source.url,
            effective_date=version.effective_from,
            retrieval_date=source.retrieved_at or version.reviewed_at,
            sha256=source.sha256 or '0' * 64,
            legal_status='unknown' if version.effective_to is None else 'historical',
            text=f'Section {fragment.section} — {fragment.heading} ({fragment.label})\n{version.text}',
            score=1,
        )


def describe_interval(version: HistoricalVersion) -> str:
    if version.effective_to:
        return f'from {version.effective_from} until {version.effective_to}'
    return f'from {version.effective_from}; no later version recorded'
