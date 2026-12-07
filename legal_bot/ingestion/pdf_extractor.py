"""Embedded-text extraction from local PDFs with pypdf.

Scanned PDFs (too few pages with text) are marked "ocr_required"; OCR itself
is not done here.

The indexes used for the published results were built by the earlier
TypeScript implementation with pdf.js. On the bundled sample PDFs, pypdf's
page text has a median word-sequence similarity of 99.6% to pdf.js's (351
pages; 127 identical), so an index rebuilt from the same PDFs can rank a few
pages differently.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

from legal_bot.ingestion.document_extractor import ExtractedDocument, ExtractedPage
from legal_bot.jsregex import js_re, nfkc


class LocalPdfExtractor:
    def __init__(
        self,
        max_pages: int = 2_000,
        minimum_characters_per_page: int = 40,
        minimum_text_page_ratio: float = 0.6,
        max_bytes: int = 64 * 1024 * 1024,
        max_text_characters: int = 8_000_000,
    ) -> None:
        for value in (max_pages, max_bytes, max_text_characters):
            if not isinstance(value, int) or value <= 0:
                raise ValueError('PDF limits must be positive integers')
        self.max_pages = max_pages
        self.minimum_characters_per_page = minimum_characters_per_page
        self.minimum_text_page_ratio = minimum_text_page_ratio
        self.max_bytes = max_bytes
        self.max_text_characters = max_text_characters

    def extract(self, document_id: str, source_path: str, source_sha256: str) -> ExtractedDocument:
        if not js_re(r'^legal_[a-f0-9]{24}$').search(document_id):
            raise ValueError('Invalid document identifier')
        if not js_re(r'^[a-f0-9]{64}$').search(source_sha256):
            raise ValueError('Invalid source SHA-256')
        if not source_path:
            raise ValueError('Source path is required')
        path = Path(source_path)
        if not path.is_file() or path.stat().st_size > self.max_bytes:
            raise ValueError('PDF input exceeds the configured byte limit')
        with path.open('rb') as handle:
            data = handle.read(self.max_bytes + 1)
        if len(data) > self.max_bytes:
            raise ValueError('PDF input exceeds the configured byte limit')
        if hashlib.sha256(data).hexdigest() != source_sha256:
            raise ValueError('Source PDF checksum does not match the manifest')

        reader = PdfReader(io.BytesIO(data))
        count = len(reader.pages)
        if not 0 < count <= self.max_pages:
            raise ValueError(f'PDF page count is outside the configured range: {count}')
        pages: list[ExtractedPage] = []
        total = 0
        for number, page in enumerate(reader.pages, start=1):
            text = normalize_extracted_text(page.extract_text())
            if len(text) > self.max_text_characters - total:
                raise ValueError('PDF text exceeds the configured character limit')
            total += len(text)
            if total > self.max_text_characters:
                raise ValueError('PDF text exceeds the configured character limit')
            pages.append(
                ExtractedPage(
                    page_number=number,
                    text=text,
                    text_character_count=len(text),
                    extraction_method='embedded_text',
                    confidence=None,
                )
            )
        text_pages = sum(1 for page in pages if page.text_character_count >= self.minimum_characters_per_page)
        warnings = ['Local embedded-text extraction does not provide OCR confidence scores.']
        status: Literal['extracted', 'ocr_required'] = (
            'ocr_required' if text_pages / len(pages) < self.minimum_text_page_ratio else 'extracted'
        )
        if status == 'ocr_required':
            warnings.append(
                f'Only {text_pages}/{len(pages)} pages met the embedded-text threshold; cloud OCR is required.'
            )
        return ExtractedDocument(
            schema_version='1.0.0',
            document_id=document_id,
            source_sha256=source_sha256,
            extractor='pypdf',
            extracted_at=dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
            page_count=len(pages),
            status=status,
            pages=pages,
            warnings=warnings,
        )


def normalize_extracted_text(value: str) -> str:
    text = nfkc(value).replace('\u0000', '').replace(' ', ' ')
    text = js_re(r'([\p{L}])-[ \t]*\r?\n[ \t]*([\p{Ll}])', 'gu').sub(r'\1\2', text)
    text = js_re(r'[ \t]+', 'g').sub(' ', text)
    text = js_re(r' *\r?\n *', 'g').sub('\n', text)
    return js_re(r'\n{3,}', 'g').sub('\n\n', text).strip()
