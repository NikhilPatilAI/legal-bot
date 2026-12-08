"""Splits an extracted PDF into page-aware chunks for the search index. Each
chunk keeps its page number, the source's SHA-256 and its official URLs, so
every citation can be traced back to an exact page of an exact file."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, model_validator

from legal_bot.ingestion.document_extractor import ExtractedDocument
from legal_bot.jsregex import js_re
from legal_bot.model import Record


@dataclass
class SourceDocument:
    """One PDF listed in the ingestion manifest, after hashing."""

    document_id: str
    sha256: str
    title: str
    authority: str
    legal_category: str
    document_type: str | None
    document_number: str | None
    publication_date: str | None
    effective_date: str | None
    amendment_date: str | None
    language: str
    relative_file_path: str
    official_landing_url: str | None
    final_pdf_url: str | None
    notes: str | None
    warnings: list[str]


ContentKind = Literal['page_text', 'ocr_text', 'metadata_only']


class PageChunk(Record):
    chunk_id: Annotated[str, Field(pattern=r'^chunk_[a-f0-9]{32}$')]
    document_id: Annotated[str, Field(pattern=r'^legal_[a-f0-9]{24}$')]
    title: Annotated[str, Field(min_length=1)]
    authority: Annotated[str, Field(min_length=1)]
    legal_category: Annotated[str, Field(min_length=1)]
    document_type: str | None
    document_number: str | None
    publication_date: str | None
    effective_date: str | None
    amendment_date: str | None
    language: str
    legal_status: Literal['unknown']
    page_start: Annotated[int, Field(gt=0)]
    page_end: Annotated[int, Field(gt=0)]
    text: Annotated[str, Field(min_length=1)]
    content_kind: ContentKind
    source_sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
    extraction_sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
    relative_file_path: Annotated[str, Field(min_length=1)]
    official_landing_url: str | None
    final_pdf_url: str | None
    metadata_warnings: list[Annotated[str, Field(min_length=1)]]

    @model_validator(mode='after')
    def _pages_ordered(self) -> PageChunk:
        if self.page_end < self.page_start:
            raise ValueError('pageEnd must not precede pageStart')
        return self


def create_page_chunks(
    record: SourceDocument, extracted: ExtractedDocument, max_characters: int = 4_000, overlap_characters: int = 300
) -> list[PageChunk]:
    if record.document_id != extracted.document_id:
        raise ValueError('Source document and extracted document identity do not match')
    if not js_re(r'^[a-f0-9]{64}$').search(record.sha256):
        raise ValueError('Source document has no SHA-256 digest')
    if not 500 <= max_characters <= 20_000:
        raise ValueError('maxCharacters must be an integer from 500 to 20000')
    if not 0 <= overlap_characters < max_characters / 2:
        raise ValueError('overlapCharacters must be a non-negative integer below half of maxCharacters')
    chunks = []
    for page in extracted.pages:
        ocr = page.extraction_method == 'ocr_tesseract'
        for index, text in enumerate(split_text(page.text, max_characters, overlap_characters)):
            chunks.append(
                _build_chunk(
                    record,
                    extracted.source_sha256,
                    page.page_number,
                    text,
                    'ocr_text' if ocr else 'page_text',
                    index,
                    [*record.warnings, 'OCR_TESSERACT_TEXT_UNVALIDATED'] if ocr else record.warnings,
                )
            )
    if not chunks:
        metadata = '\n'.join(
            value
            for value in (
                record.title,
                record.document_number,
                record.authority,
                record.legal_category,
                record.document_type,
                record.notes,
            )  # fmt: skip
            if value
        )
        chunks.append(
            _build_chunk(
                record,
                extracted.source_sha256,
                1,
                metadata or record.relative_file_path,
                'metadata_only',
                0,
                [*record.warnings, 'OCR_REQUIRED_NO_EXTRACTABLE_TEXT'],
            )
        )
    return chunks


def split_text(value: str, max_characters: int, overlap_characters: int) -> list[str]:
    """Windows of at most max_characters, broken at a paragraph, sentence or
    word boundary when one lies in the last 40% of the window, overlapping by
    about overlap_characters."""
    text = js_re(r'\r\n?', 'gu').sub('\n', value)
    text = js_re(r'[ \t]+', 'gu').sub(' ', text)
    text = js_re(r'\n{3,}', 'gu').sub('\n\n', text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_characters, len(text))
        if end < len(text):
            minimum = start + math.floor(max_characters * 0.6)
            paragraph = _last_index(text, '\n\n', end)
            sentence = max(_last_index(text, '. ', end), _last_index(text, '; ', end))
            whitespace = _last_index(text, ' ', end)
            for candidate in (paragraph, sentence + 1 if sentence >= 0 else -1, whitespace):
                if candidate >= minimum:
                    end = candidate
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        following = max(start + 1, end - overlap_characters)
        space = text.find(' ', following)
        start = space + 1 if 0 <= space < end else following
    return chunks


def _last_index(text: str, needle: str, position: int) -> int:
    """``text.lastIndexOf(needle, position)``: a match may start at position."""
    return text.rfind(needle, 0, position + len(needle))


def _build_chunk(
    record: SourceDocument,
    extraction_sha256: str,
    page_number: int,
    text: str,
    content_kind: ContentKind,
    index: int,
    warnings: list[str],
) -> PageChunk:
    digest = hashlib.sha256(
        f'{record.document_id}\n{record.sha256}\n{page_number}\n{index}\n{text}'.encode()
    ).hexdigest()
    return PageChunk(
        chunk_id=f'chunk_{digest[:32]}',
        document_id=record.document_id,
        title=record.title,
        authority=record.authority,
        legal_category=record.legal_category,
        document_type=record.document_type,
        document_number=record.document_number,
        publication_date=record.publication_date,
        effective_date=record.effective_date,
        amendment_date=record.amendment_date,
        language=record.language,
        legal_status='unknown',
        page_start=page_number,
        page_end=page_number,
        text=text,
        content_kind=content_kind,
        source_sha256=record.sha256,
        extraction_sha256=extraction_sha256,
        relative_file_path=record.relative_file_path.replace('\\', '/'),
        official_landing_url=record.official_landing_url,
        final_pdf_url=record.final_pdf_url,
        metadata_warnings=sorted(set(warnings)),
    )
