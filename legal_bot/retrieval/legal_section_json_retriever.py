"""Keyword search over the bundled Companies Act, 2013 section corpus."""

from __future__ import annotations

from pathlib import Path

from legal_bot.ingestion.legal_section_chunker import LegalChunk
from legal_bot.jsregex import js_re, lower, matches, nfkc
from legal_bot.questions import extract_section
from legal_bot.retrieval.provision_graph import ProvisionCorpus
from legal_bot.types import CategoryStatus, RagCorpusStatus, RagEvidence, RagQueryInput

STOP_WORDS = frozenset(
    ['about', 'and', 'does', 'explain', 'for', 'from', 'is', 'of', 'requirement', 'the', 'under', 'what']
)


class LegalSectionJsonRetriever:
    def __init__(self, schema_version: str, chunks: list[LegalChunk], retrieved_at: str) -> None:
        self.schema_version = schema_version
        self.chunks = chunks
        self.retrieved_at = retrieved_at

    @classmethod
    def open(cls, corpus_path: str | Path, retrieved_at: str) -> LegalSectionJsonRetriever:
        corpus = ProvisionCorpus.from_file(corpus_path)
        return cls(corpus.schema_version, corpus.chunks, retrieved_at)

    def status(self) -> RagCorpusStatus:
        return RagCorpusStatus(
            state='ready',
            index_schema_version=self.schema_version,
            last_successful_ingestion_at=self.retrieved_at,
            categories=[CategoryStatus('corporate', 1, len(self.chunks), 'experimental')],
            limitations=[
                'Coverage is limited to one official-government reproduction of the Companies Act, 2013.',
                'The source is not verified as a current consolidation; legal status and effective dates remain '
                'unknown.',
                'Historical and non-corporate questions are not supported by this test corpus.',
            ],
        )

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        section = extract_section(query.question)
        tokens = searchable_tokens(query.question)
        scored = [(chunk, score_chunk(chunk, section, tokens)) for chunk in self.chunks]
        scored = [item for item in scored if item[1] > 0]
        scored.sort(key=lambda item: (-item[1], natural_key(item[0].section_number)))
        return [
            RagEvidence(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.act_or_regulation,
                authority=chunk.authority,
                section_identifier=chunk.section_number,
                section_heading=chunk.section_heading,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                official_source_url=chunk.official_source_url,
                effective_date=chunk.effective_date,
                retrieval_date=self.retrieved_at,
                sha256=chunk.sha256,
                legal_status=chunk.legal_status,
                text=chunk.text,
                score=score,
            )
            for chunk, score in scored[: query.result_limit]
        ]


def searchable_tokens(question: str) -> list[str]:
    tokens = matches(js_re(r'[\p{L}\p{N}]{3,}', 'gu'), lower(nfkc(question)))
    return list(dict.fromkeys(token for token in tokens if token not in STOP_WORDS))


def score_chunk(chunk: LegalChunk, section: str | None, tokens: list[str]) -> int:
    if section:
        return 10_000 + lexical_score(chunk, tokens) if chunk.section_number == section else 0
    return lexical_score(chunk, tokens)


def lexical_score(chunk: LegalChunk, tokens: list[str]) -> int:
    heading = lower(chunk.section_heading)
    text = lower(chunk.text)
    return sum((20 if token in heading else 0) + min(5, text.count(token)) for token in tokens)


def natural_key(section: str) -> tuple[int | str, ...]:
    """``localeCompare(..., { numeric: true })`` for section numbers: 2 < 10 < 10A."""
    return tuple(int(part) if part.isdigit() else part for part in js_re(r'\d+|\D+', 'gu').findall(section))
