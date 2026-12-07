"""Shared data types of the answer pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

LegalStatus = Literal['current', 'historical', 'amended', 'superseded', 'unknown']


@dataclass
class RagEvidence:
    chunk_id: str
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
    legal_status: LegalStatus
    text: str
    score: float


@dataclass
class RagQueryInput:
    question: str
    legal_category: str = 'all'
    jurisdiction: str = 'India'
    result_limit: int = 6
    as_of_date: str | None = None
    conversation_id: str | None = None


@dataclass
class CategoryStatus:
    category: str
    documents: int
    chunks: int
    state: Literal['enabled', 'experimental', 'blocked']


@dataclass
class RagCorpusStatus:
    state: Literal['ready', 'not_ready']
    index_schema_version: str
    last_successful_ingestion_at: str | None
    categories: list[CategoryStatus] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
