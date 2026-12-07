"""Text extracted from one PDF, page by page."""

from __future__ import annotations

from typing import Annotated, Literal, Protocol

from pydantic import Field, model_validator

from legal_bot.model import Record

Sha256 = Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
DocumentId = Annotated[str, Field(pattern=r'^legal_[a-f0-9]{24}$')]


class ExtractedPage(Record):
    page_number: Annotated[int, Field(gt=0)]
    text: str
    text_character_count: Annotated[int, Field(ge=0)]
    extraction_method: Literal['embedded_text', 'ocr_tesseract']
    confidence: Annotated[float, Field(ge=0, le=1)] | None


class ExtractedDocument(Record):
    schema_version: Literal['1.0.0']
    document_id: DocumentId
    source_sha256: Sha256
    extractor: Literal['pdfjs-dist', 'pdfjs-dist+tesseract', 'pypdf', 'pypdf+tesseract']
    extracted_at: str
    page_count: Annotated[int, Field(gt=0)]
    status: Literal['extracted', 'ocr_required']
    pages: list[ExtractedPage]
    warnings: list[Annotated[str, Field(min_length=1)]]

    @model_validator(mode='after')
    def _pages_complete(self) -> ExtractedDocument:
        if len(self.pages) != self.page_count:
            raise ValueError('Page count does not match extracted pages')
        for index, page in enumerate(self.pages):
            if page.page_number != index + 1:
                raise ValueError('Pages must be sequential')
        return self


def assert_extraction_source(document: ExtractedDocument, document_id: str, source_sha256: str) -> None:
    if document.document_id != document_id or document.source_sha256 != source_sha256:
        raise ValueError('Cached extraction identity does not match the requested source')


class DocumentExtractor(Protocol):
    def extract(self, document_id: str, source_path: str, source_sha256: str) -> ExtractedDocument: ...
