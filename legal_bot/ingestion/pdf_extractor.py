"""Embedded-text extraction from local PDFs with pypdf.

Scanned PDFs (too few pages with text) are marked "ocr_required"; OCR itself
is not done here.

The indexes used for the published results were built by the earlier
TypeScript implementation with pdf.js. Plain pypdf output glues raised
footnote markers to the next word ("date1", "2[section", "]119in"), which
pdf.js kept apart. page_text() adds a space wherever the baseline shifts
inside a line, and nothing else. On the bundled sample PDFs (353 pages) this
cut glued tokens from 140 to 5 (pdf.js text: 5) and raised the median
word-sequence similarity to pdf.js from 0.9970 to 1.0000; no page moved
further from pdf.js (docs/results/pdf-text-baseline-spacing.json).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import math
from pathlib import Path
from typing import Literal

from pypdf import PageObject, PdfReader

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
            text = normalize_extracted_text(page_text(page))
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


# A run whose baseline differs from the previous run on the same line by at
# least MIN_BASELINE_SHIFT points, and by less than this share of the larger
# font size, is a superscript or subscript; a bigger jump is a new line.
MIN_BASELINE_SHIFT = 1.0
MAX_BASELINE_SHIFT_RATIO = 0.8


def page_text(page: PageObject) -> str:
    """pypdf's page text, plus a space where a raised or lowered run (a
    footnote marker) meets the text beside it without whitespace. Small
    capitals share the baseline, so they stay joined."""
    pieces: list[str] = []
    previous: tuple[float, float] | None = None  # baseline y and font size of the last run on this line

    def visit(text: str, cm: list[float], tm: list[float], _font: object, font_size: float) -> None:
        nonlocal previous
        if not text:
            return
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        size = (font_size or 0.0) * math.hypot(tm[2], tm[3]) * math.hypot(cm[2], cm[3])
        positioned = not (x == 0 and y == 0 and not text.strip())
        if (
            previous is not None
            and positioned
            and pieces
            and not pieces[-1][-1:].isspace()
            and not text[:1].isspace()
            and MIN_BASELINE_SHIFT <= abs(y - previous[0]) < MAX_BASELINE_SHIFT_RATIO * max(size, previous[1])
        ):
            pieces.append(' ')
        pieces.append(text)
        if '\n' in text:
            previous = None
        elif positioned:
            previous = (y, size)

    raw = page.extract_text(visitor_text=visit)
    spaced = ''.join(pieces)
    # Only spaces may differ; if pypdf ever passes the visitor other text, keep its own output.
    return spaced if spaced.replace(' ', '') == raw.replace(' ', '') else raw


def normalize_extracted_text(value: str) -> str:
    text = nfkc(value).replace('\u0000', '').replace(' ', ' ')
    text = js_re(r'([\p{L}])-[ \t]*\r?\n[ \t]*([\p{Ll}])', 'gu').sub(r'\1\2', text)
    text = js_re(r'[ \t]+', 'g').sub(' ', text)
    text = js_re(r' *\r?\n *', 'g').sub('\n', text)
    return js_re(r'\n{3,}', 'g').sub('\n\n', text).strip()
