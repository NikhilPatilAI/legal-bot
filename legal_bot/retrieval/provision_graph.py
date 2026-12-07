"""A read-only index over parsed legal-section chunks.

It answers the questions a connected-provision retriever needs: which chunks
belong to a section, what the section's cross-references and defined terms
are, and which sections a definition chunk points back into.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import Field

from legal_bot.ingestion.legal_section_chunker import LegalChunk, numeric_section_key
from legal_bot.jsregex import js_re, js_slice, lower, nfkc
from legal_bot.model import Record

DEFINITIONS_SECTION = '2'


class ProvisionCorpus(Record):
    schema_version: Annotated[str, Field(min_length=1)]
    document_id: Annotated[str, Field(pattern=r'^legal_[a-f0-9]{24}$')]
    source_sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
    chunks: Annotated[list[LegalChunk], Field(min_length=1)]

    @classmethod
    def from_file(cls, path: str | Path) -> ProvisionCorpus:
        return cls.model_validate(json.loads(Path(path).resolve().read_text(encoding='utf-8')))


@dataclass(frozen=True)
class DefinitionClause:
    term: str
    clause: str
    text: str
    chunk: LegalChunk


class ProvisionGraph:
    def __init__(self, chunks: list[LegalChunk]) -> None:
        self.chunks = chunks
        self.by_section: dict[str, list[LegalChunk]] = {}
        self.definition_targets: set[str] = set()
        for chunk in chunks:
            key = chunk.section_number.upper()
            self.by_section.setdefault(key, []).append(chunk)
            if key == DEFINITIONS_SECTION:
                self.definition_targets.update(reference.upper() for reference in chunk.cross_references)
        for pieces in self.by_section.values():
            pieces.sort(key=_piece_order)
        self._definitions: dict[str, DefinitionClause] | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> ProvisionGraph:
        return cls(ProvisionCorpus.from_file(path).chunks)

    def has_section(self, section: str) -> bool:
        return section.upper() in self.by_section

    def section_chunks(self, section: str) -> list[LegalChunk]:
        return self.by_section.get(section.upper(), [])

    def representative(self, section: str) -> LegalChunk | None:
        chunks = self.section_chunks(section)
        return chunks[0] if chunks else None

    def cross_references(self, section: str) -> list[str]:
        references: dict[str, None] = {}
        for chunk in self.section_chunks(section):
            for reference in chunk.cross_references:
                key = reference.upper()
                if key != section.upper() and key in self.by_section:
                    references[key] = None
        return sorted(references, key=numeric_section_key)

    def definitions_for(self, section: str) -> list[LegalChunk]:
        """Section 2 (Definitions) when it explicitly cross-references the section.

        Only one representative chunk: Section 2 is split into several, and all
        of them would crowd out the provisions that matter more."""
        if section.upper() == DEFINITIONS_SECTION or section.upper() not in self.definition_targets:
            return []
        first = self.section_chunks(DEFINITIONS_SECTION)
        return first[:1]

    def section_count(self) -> int:
        return len(self.by_section)

    @property
    def document_id(self) -> str | None:
        return self.chunks[0].document_id if self.chunks else None

    def definition_index(self) -> dict[str, DefinitionClause]:
        """Section 2 clauses keyed by the defined term, with the verbatim clause
        text (including any proviso inside it) and the chunk it came from."""
        if self._definitions is not None:
            return self._definitions
        index: dict[str, DefinitionClause] = {}
        for chunk in self.section_chunks(DEFINITIONS_SECTION):
            for clause in js_re(r'\n(?=\(\d{1,3}[A-Z]{0,2}\)\s)', 'u').split(chunk.text):
                head = js_re(r'^\((\d{1,3}[A-Z]{0,2})\)\s*(.{0,160})', 'su').search(clause)
                if not head:
                    continue
                terms = [
                    normalize_term(match.group(1))
                    for match in js_re(
                        r'(?:[―“"‘]|̳)+\s*([A-Za-z][A-Za-z \'-]{1,60}?)\s*[‖”"‘’]+', 'gu'
                    ).finditer(head.group(2))
                ]
                terms = [term for term in terms if len(term) >= 3]
                if not terms or not js_re(r'\b(?:means|includes)\b', 'u').search(js_slice(clause, 300)):
                    continue
                for term in terms:
                    if term not in index:
                        index[term] = DefinitionClause(
                            term=term,
                            clause=head.group(1),
                            text=f'Section 2({head.group(1)}) — Definitions\n{clause.strip()}',
                            chunk=chunk,
                        )
        self._definitions = index
        return index


def normalize_term(term: str) -> str:
    text = js_re(r'[^a-z ]+', 'gu').sub(' ', lower(nfkc(term)))
    return js_re(r'\s+', 'gu').sub(' ', text).strip()


def _piece_order(chunk: LegalChunk) -> int:
    leading = js_re(r'^\s*[+-]?\d+', 'u').match(chunk.subsection or '')
    return int(leading.group(0)) if leading else 0
