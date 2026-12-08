"""Splits an extracted statute into section-level chunks.

Each chunk is one section (or a run of its sub-sections when the section is
long), prefixed with "Section <n> — <heading>", with its page span and the
sections it cross-references. Text offsets assume Basic Multilingual Plane
characters, which is what the statute PDFs contain.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, model_validator

from legal_bot.ingestion.document_extractor import ExtractedDocument
from legal_bot.ingestion.source_manifest import SourceManifest
from legal_bot.jsregex import js_re
from legal_bot.model import Record

SectionNumber = Annotated[str, Field(pattern=r'^\d{1,3}[A-Z]{0,3}$')]


class LegalChunk(Record):
    chunk_id: Annotated[str, Field(pattern=r'^chunk_[a-f0-9]{32}$')]
    document_id: Annotated[str, Field(pattern=r'^legal_[a-f0-9]{24}$')]
    act_or_regulation: Annotated[str, Field(min_length=1)]
    chapter: str | None
    part: str | None
    section_number: SectionNumber
    section_heading: Annotated[str, Field(min_length=1)]
    subsection: str | None
    clause: str | None
    page_start: Annotated[int, Field(gt=0)]
    page_end: Annotated[int, Field(gt=0)]
    text: Annotated[str, Field(min_length=1)]
    effective_date: str | None
    legal_status: Literal['current', 'historical', 'amended', 'superseded', 'unknown']
    authority: Annotated[str, Field(min_length=1)]
    official_source_url: Annotated[str, Field(pattern=r'^[a-z][a-z0-9+.-]*://\S+$')]
    sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
    parent_chunk_id: Annotated[str, Field(pattern=r'^parent_[a-f0-9]{32}$')] | None
    cross_references: list[SectionNumber]

    @model_validator(mode='after')
    def _pages_ordered(self) -> LegalChunk:
        if self.page_end < self.page_start:
            raise ValueError('pageEnd must not precede pageStart')
        return self


@dataclass
class SectionSpan:
    section_number: str
    heading: str
    body: str
    chapter: str | None
    page_start: int
    page_end: int


DASH = r'(?:—|–|�)'


def create_legal_chunks(
    manifest: SourceManifest, extracted: ExtractedDocument, max_characters: int = 5_000
) -> list[LegalChunk]:
    if manifest.document_id != extracted.document_id or manifest.sha256 != extracted.source_sha256:
        raise ValueError('Manifest and extracted document identity do not match')
    if not isinstance(max_characters, int) or max_characters < 500:
        raise ValueError('maxCharacters must be an integer of at least 500')
    sections = parse_sections(extracted)
    if not sections:
        raise ValueError('No operative legal sections were detected')
    return [chunk for section in sections for chunk in _chunk_section(manifest, section, max_characters)]


def parse_sections(extracted: ExtractedDocument) -> list[SectionSpan]:
    text, page_at = _join_pages(extracted)
    candidates = list(
        js_re(rf'(?:^|\n)(\d{{1,3}}[A-Z]{{0,3}})\.\s+([^\n]{{2,260}}?)\.\s*{DASH}\s*', 'gu').finditer(text)
    )
    first = next((index for index, match in enumerate(candidates) if match.group(1) == '1'), -1)
    if first < 0:
        return []
    operative = []
    previous = 0
    for candidate in candidates[first:]:
        leading = js_re(r'^\d+', 'u').match(candidate.group(1))
        value = int(leading.group(0)) if leading else 0
        if value < previous:
            continue
        operative.append(candidate)
        previous = value
    sections: list[SectionSpan] = []
    for index, match in enumerate(operative):
        number = match.group(1)
        heading = match.group(2).strip()
        start = match.start() + match.group(0).index(number)
        end = operative[index + 1].start() if index + 1 < len(operative) else len(text)
        sections.append(
            SectionSpan(
                section_number=number,
                heading=heading,
                body=_clean_section_text(text[match.end() : end]),
                chapter=_find_chapter(text[:start]),
                page_start=page_at(start),
                page_end=page_at(max(start, end - 1)),
            )
        )
    return [
        section
        for index, section in enumerate(sections)
        if index == 0 or section.section_number != sections[index - 1].section_number
    ]


def _chunk_section(manifest: SourceManifest, section: SectionSpan, max_characters: int) -> list[LegalChunk]:
    prefix = f'Section {section.section_number} — {section.heading}\n'
    pieces: list[str] = []
    current = ''
    for unit in _split_at_subsections(section.body):
        if current and len(f'{prefix}{current}\n{unit}') > max_characters:
            pieces.append(current.strip())
            current = unit
        else:
            current = f'{current}\n{unit}' if current else unit
    if current:
        pieces.append(current.strip())
    parent = (
        deterministic_id('parent', [manifest.document_id, manifest.sha256 or '', section.section_number])
        if len(pieces) > 1
        else None
    )
    chunks = []
    for index, piece in enumerate(pieces):
        text = f'{prefix}{piece}'.strip()
        subsection = js_re(r'^\((\d+[A-Z]?)\)', 'u').search(piece)
        chunks.append(
            LegalChunk(
                chunk_id=deterministic_id(
                    'chunk',
                    [manifest.document_id, manifest.sha256 or '', section.section_number, str(index), text],
                ),
                document_id=manifest.document_id,
                act_or_regulation=manifest.title,
                chapter=section.chapter,
                part=None,
                section_number=section.section_number,
                section_heading=section.heading,
                subsection=subsection.group(1) if subsection else None,
                clause=None,
                page_start=section.page_start,
                page_end=section.page_end,
                text=text,
                effective_date=manifest.effective_date,
                legal_status=manifest.legal_status,
                authority=manifest.authority,
                official_source_url=manifest.original_download_url,
                sha256=manifest.sha256,  # type: ignore[arg-type]
                parent_chunk_id=parent,
                cross_references=_extract_cross_references(piece, section.section_number),
            )
        )
    return chunks


def _join_pages(extracted: ExtractedDocument) -> tuple[str, Callable[[int], int]]:
    text = ''
    starts: list[tuple[int, int]] = []
    for page in extracted.pages:
        starts.append((len(text), page.page_number))
        text += f'{_remove_page_artifacts(page.text)}\n'

    def page_at(offset: int) -> int:
        page_number = 1
        for start, number in starts:
            if start > offset:
                break
            page_number = number
        return page_number

    return text, page_at


HEADING_END = js_re(rf'\.\s*{DASH}\s*', 'u')


def _remove_page_artifacts(value: str) -> str:
    lines = [
        js_re(r'^(\d{1,3}[A-Z]{0,3})\.\s+(\[[^\]]+\])\s+Omitted by\s+', 'u').sub(
            r'\1. \2. — Omitted by ', line, count=1
        )
        for line in (line.strip() for line in value.split('\n'))
        if not js_re(r'^\d{1,4}$').search(line) and line != 'THE COMPANIES ACT, 2013'
    ]
    output: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not js_re(r'^\d{1,3}[A-Z]{0,3}\.\s+[A-Za-z[]', 'u').search(line) or HEADING_END.search(line):
            output.append(line)
            index += 1
            continue
        joined = line
        cursor = index + 1
        while cursor < len(lines) and len(joined) < 500:
            following = lines[cursor]
            if js_re(r'^(?:\d{1,3}[A-Z]{0,3}\.\s|CHAPTER\b|PART\b|SCHEDULES?\b)', 'u').search(following):
                break
            joined += f' {following}'
            cursor += 1
            if HEADING_END.search(joined):
                break
        if HEADING_END.search(joined):
            output.append(joined)
            index = cursor
        else:
            output.append(line)
            index += 1
    return '\n'.join(output)


def _clean_section_text(value: str) -> str:
    value = js_re(r'\nCHAPTER\s+[IVXLCDM]+\b[\s\S]*$', 'u').sub('', value, count=1)
    value = js_re(r'\nSCHEDULES?\b[\s\S]*$', 'u').sub('', value, count=1)
    value = js_re(r'[ \t]+', 'g').sub(' ', value)
    return js_re(r'\n{3,}', 'g').sub('\n\n', value).strip()


def _find_chapter(prefix: str) -> str | None:
    found = list(js_re(r'(?:^|\n)(CHAPTER\s+[IVXLCDM]+)\s*\n([^\n]{2,160})', 'gu').finditer(prefix))
    if not found:
        return None
    match = found[-1]
    heading = js_re(r'\b([A-Z])\s+([A-Z]{2,})\b', 'gu').sub(r'\1\2', match.group(2).strip())
    return f'{match.group(1)} — {heading}'


def _split_at_subsections(value: str) -> list[str]:
    parts = [part.strip() for part in js_re(r'(?=\s\(\d+[A-Z]?\)\s)', 'gu').split(value)]
    parts = [part for part in parts if part]
    return parts or [value.strip()]


def _extract_cross_references(value: str, own_section: str) -> list[str]:
    references: dict[str, None] = {}
    for match in js_re(r'\bsections?\s+((?:\d{1,3}[A-Z]?(?:\s*(?:,|and|or|to|-)\s*)?)+)', 'giu').finditer(value):
        for section in js_re(r'\d{1,3}[A-Z]?', 'gu').findall(match.group(1)):
            if section != own_section:
                references[section.upper()] = None
    return sorted(references, key=numeric_section_key)


def deterministic_id(prefix: Literal['chunk', 'parent'], values: list[str]) -> str:
    return f'{prefix}_{hashlib.sha256(chr(10).join(values).encode("utf-8")).hexdigest()[:32]}'


def numeric_section_key(section: str) -> tuple[int, str]:
    """Orders "2" < "10" < "10A": by leading number, then by the whole text."""
    leading = js_re(r'^\d+', 'u').match(section)
    return (int(leading.group(0)) if leading else 0, section)
