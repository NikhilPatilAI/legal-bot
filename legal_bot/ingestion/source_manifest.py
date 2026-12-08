"""Provenance record for one official legal source (the bundled statute corpora)."""

from __future__ import annotations

import datetime as dt
import hashlib
import unicodedata
from collections.abc import Sequence
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import AfterValidator, Field, model_validator

from legal_bot.model import Record

OFFICIAL_HOSTS_BY_AUTHORITY: dict[str, tuple[str, ...]] = {
    'india_code': ('indiacode.gov.in',),
    'ministry_of_corporate_affairs': ('mca.gov.in', 'www.mca.gov.in'),
    'gazette_of_india': ('egazette.gov.in', 'www.egazette.gov.in'),
    'technology_development_board': ('tdb.gov.in', 'www.tdb.gov.in'),
    'sebi': ('sebi.gov.in', 'www.sebi.gov.in'),
    'cbic': ('cbic.gov.in', 'www.cbic.gov.in'),
    'gst': ('gst.gov.in', 'www.gst.gov.in'),
    'ip_india': ('ipindia.gov.in', 'www.ipindia.gov.in'),
    'ibbi': ('ibbi.gov.in', 'www.ibbi.gov.in'),
    'rbi': ('rbi.org.in', 'www.rbi.org.in'),
    'income_tax_department': ('incometax.gov.in', 'www.incometax.gov.in'),
}
Authority = Literal[
    'india_code',
    'ministry_of_corporate_affairs',
    'gazette_of_india',
    'technology_development_board',
    'sebi',
    'cbic',
    'gst',
    'ip_india',
    'ibbi',
    'rbi',
    'income_tax_department',
]


def _calendar_date(value: str) -> str:
    try:
        if len(value) != 10:
            raise ValueError
        dt.date.fromisoformat(value)
    except ValueError as error:
        raise ValueError('Expected a real ISO calendar date') from error
    return value


def _date_time(value: str) -> str:
    dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    return value


def _https_url(value: str) -> str:
    parts = urlsplit(value)
    if not parts.hostname:
        raise ValueError('Expected a URL')
    if parts.scheme != 'https':
        raise ValueError('Official source URLs must use HTTPS')
    if parts.username or parts.password:
        raise ValueError('Official source URLs must not contain credentials')
    if parts.port and parts.port != 443:
        raise ValueError('Official source URLs must use the default HTTPS port')
    return value


def is_safe_pdf_filename(value: str) -> bool:
    if not 5 <= len(value) <= 255 or not value.lower().endswith('.pdf') or '/' in value or '\\' in value:
        return False
    return all(ord(character) >= 32 and ord(character) != 127 for character in value)


def _safe_pdf_filename(value: str) -> str:
    if not is_safe_pdf_filename(value):
        raise ValueError('Expected a safe leaf PDF filename')
    return value


CalendarDate = Annotated[str, AfterValidator(_calendar_date)]
DocumentId = Annotated[str, Field(pattern=r'^legal_[a-f0-9]{24}$')]
HttpsUrl = Annotated[str, AfterValidator(_https_url)]
Trimmed = Annotated[str, Field(min_length=1, max_length=200)]


class SourceManifest(Record):
    document_id: DocumentId
    title: Annotated[str, Field(min_length=1, max_length=500)]
    authority: Authority
    jurisdiction: Trimmed
    legal_category: Literal['corporate', 'llp', 'sebi', 'gst', 'trademark', 'ibbi', 'rbi', 'tax']
    document_type: Literal[
        'act', 'rules', 'regulation', 'circular', 'notification', 'order', 'instruction', 'manual', 'faq',
        'form_guidance',
    ]  # fmt: skip
    official_landing_url: HttpsUrl
    original_download_url: HttpsUrl
    publication_date: CalendarDate | None
    effective_date: CalendarDate | None
    amendment_date: CalendarDate | None
    retrieved_at: Annotated[str, AfterValidator(_date_time)] | None
    version: Trimmed
    legal_status: Literal['current', 'historical', 'amended', 'superseded', 'unknown']
    supersedes: list[DocumentId]
    superseded_by: list[DocumentId]
    sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')] | None
    mime_type: Literal['application/pdf'] | None
    original_filename: Annotated[str, AfterValidator(_safe_pdf_filename)]
    page_count: Annotated[int, Field(gt=0)] | None
    source_access_status: Literal['authorized', 'blocked', 'failed', 'downloaded']
    local_path: Annotated[str, Field(min_length=1)] | None
    azure_blob_path: Annotated[str, Field(min_length=1)] | None
    extraction_status: Literal['not_started', 'extracted', 'ocr_required', 'failed', 'blocked']
    indexing_status: Literal['not_started', 'indexed', 'failed', 'blocked']
    known_gaps: list[Annotated[str, Field(min_length=1, max_length=1_000)]]

    @model_validator(mode='before')
    @classmethod
    def _trim(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            for key in ('title', 'jurisdiction', 'version'):
                if isinstance(data.get(key), str):
                    data[key] = data[key].strip()
            if isinstance(data.get('knownGaps'), list):
                data['knownGaps'] = [item.strip() if isinstance(item, str) else item for item in data['knownGaps']]
        return data

    @model_validator(mode='after')
    def _consistent(self) -> SourceManifest:
        allowed = OFFICIAL_HOSTS_BY_AUTHORITY[self.authority]
        for name, value in (
            ('officialLandingUrl', self.official_landing_url),
            ('originalDownloadUrl', self.original_download_url),
        ):
            if (urlsplit(value).hostname or '').lower() not in allowed:
                raise ValueError(f'{name}: Host is not approved for authority {self.authority}')
        if self.document_id in self.supersedes or self.document_id in self.superseded_by:
            raise ValueError('A document cannot supersede itself')
        if self.source_access_status == 'downloaded':
            if not self.sha256 or not self.retrieved_at or not self.local_path:
                raise ValueError('Downloaded documents require checksum, retrieval time, and local path')
            if not self.local_path.endswith(f'/{self.sha256}.pdf'):
                raise ValueError('Downloaded local path must end with its immutable checksum filename')
        if self.source_access_status == 'blocked' and not self.known_gaps:
            raise ValueError('Blocked sources require a recorded reason')
        if self.local_path:
            _check_artifact_path(self.local_path, ('.rag-corpus/',), 'localPath')
        if self.azure_blob_path:
            _check_artifact_path(
                self.azure_blob_path, ('legal-raw/', 'legal-extracted/', 'legal-manifests/'), 'azureBlobPath'
            )
        return self


def _check_artifact_path(value: str, prefixes: Sequence[str], name: str) -> None:
    normalized = value.replace('\\', '/')
    segments = normalized.split('/')
    if (
        normalized != value
        or normalized.startswith('/')
        or '..' in segments
        or '.' in segments
        or '' in segments
        or not any(normalized.startswith(prefix) for prefix in prefixes)
    ):
        raise ValueError(f'Unsafe or unexpected {name}')


def _canonical_url(value: str) -> str:
    """``new URL(value).toString()`` for the simple official URLs used here."""
    parts = urlsplit(value)
    path = parts.path or '/'
    query = f'?{parts.query}' if parts.query else ''
    fragment = f'#{parts.fragment}' if parts.fragment else ''
    return f'{parts.scheme.lower()}://{(parts.hostname or "").lower()}{path}{query}{fragment}'


def create_document_id(authority: str, official_landing_url: str, version: str) -> str:
    canonical = f'{authority}\n{_canonical_url(official_landing_url)}\n{unicodedata.normalize("NFC", version)}'
    return f'legal_{hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]}'


def parse_source_manifest(data: Any) -> SourceManifest:
    parsed = SourceManifest.model_validate(data)
    if create_document_id(parsed.authority, parsed.official_landing_url, parsed.version) != parsed.document_id:
        raise ValueError('Manifest documentId is not deterministic for its authority, landing URL, and version')
    return parsed.model_copy(
        update={
            'supersedes': sorted(set(parsed.supersedes)),
            'superseded_by': sorted(set(parsed.superseded_by)),
            'known_gaps': sorted(set(parsed.known_gaps)),
        }
    )


def validate_manifest_collection(inputs: Sequence[Any]) -> list[SourceManifest]:
    manifests = [parse_source_manifest(item) for item in inputs]
    ids: set[str] = set()
    versions: set[str] = set()
    contents: set[str] = set()
    for manifest in manifests:
        if manifest.document_id in ids:
            raise ValueError(f'Duplicate documentId: {manifest.document_id}')
        ids.add(manifest.document_id)
        version = f'{manifest.authority}|{manifest.official_landing_url}|{manifest.version}'
        if version in versions:
            raise ValueError(f'Duplicate authoritative version: {version}')
        versions.add(version)
        if manifest.sha256:
            content = f'{manifest.authority}|{manifest.sha256}'
            if content in contents:
                raise ValueError(f'Duplicate authoritative content: {content}')
            contents.add(content)
    return sorted(manifests, key=lambda manifest: manifest.document_id)
