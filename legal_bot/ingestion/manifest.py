"""The ingestion manifest lists every PDF to index with its provenance. A
document is only indexed when its source is recorded, so every answer can cite
where the text came from."""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AfterValidator, Field

from legal_bot.jsregex import js_re
from legal_bot.model import Record

# Hosts that publish Indian primary legal texts.
OFFICIAL_LEGAL_HOSTS = frozenset(
    [
        'cbic-gst.gov.in', 'cbic.gov.in', 'egazette.gov.in', 'gst.gov.in', 'gstcouncil.gov.in', 'ibbi.gov.in',
        'indiacode.gov.in', 'indiacode.nic.in', 'incometax.gov.in', 'incometaxindia.gov.in', 'ipindia.gov.in',
        'legislative.gov.in', 'mca.gov.in', 'nclat.nic.in', 'nclt.gov.in', 'rbi.org.in', 'rbidocs.rbi.org.in',
        'sci.gov.in', 'sebi.gov.in', 'tdb.gov.in',
    ]
)  # fmt: skip

# Legal areas understood by the question router (see legal_category.py).
LegalCategory = Literal['companies', 'llp', 'sebi', 'gst', 'trademarks', 'ibbi', 'rbi-fema', 'income-tax', 'case-law']


def is_official_legal_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
        host = js_re(r'^www\.', 'u').sub('', (parts.hostname or '').lower(), count=1)
    except ValueError:
        return False
    return parts.scheme == 'https' and host in OFFICIAL_LEGAL_HOSTS


def _date(value: str) -> str:
    if len(value) != 10:
        raise ValueError('Expected an ISO date')
    dt.date.fromisoformat(value)
    return value


def _url(value: str) -> str:
    parts = urlsplit(value)
    if not parts.scheme or not parts.netloc:
        raise ValueError('Expected a URL')
    return value


def _inside(value: str) -> str:
    if '..' in js_re(r'[\\/]', 'u').split(value):
        raise ValueError('file must stay inside the folder')
    return value


IsoDate = Annotated[str, AfterValidator(_date)]
Url = Annotated[str, AfterValidator(_url)]
NonEmpty = Annotated[str, Field(min_length=1)]


class ManifestEntry(Record):
    # PDF path relative to the manifest file.
    file: Annotated[str, Field(min_length=1), AfterValidator(_inside)]
    title: Annotated[str, Field(min_length=1, max_length=300)]
    authority: Annotated[str, Field(min_length=1, max_length=200)]
    legal_category: LegalCategory
    document_type: NonEmpty | None = None
    document_number: NonEmpty | None = None
    publication_date: IsoDate | None = None
    effective_date: IsoDate | None = None
    amendment_date: IsoDate | None = None
    language: NonEmpty = 'English'
    # Direct link to the PDF on the publisher's site.
    final_pdf_url: Url | None = None
    # The publisher's page for the document.
    official_landing_url: Url | None = None
    notes: str | None = None


class Manifest(Record):
    schema_version: Literal['legal-bot-manifest-v1']
    documents: Annotated[list[ManifestEntry], Field(min_length=1)]


def provenance_problems(entry: ManifestEntry, allow_unofficial: bool) -> list[str]:
    """By default every document needs an official HTTPS source; allow_unofficial
    accepts other sources (still recorded, and flagged in the chunk metadata)."""
    urls = [url for url in (entry.final_pdf_url, entry.official_landing_url) if url is not None]
    if not urls:
        return ['no source URL recorded']
    if not allow_unofficial and not any(is_official_legal_url(url) for url in urls):
        return ['no official https source on the allow-list (use --allow-unofficial to override)']
    return []
