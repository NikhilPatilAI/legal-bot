"""Retrieval over the SQLite FTS5 index built by ``legal-bot ingest``.

Search pipeline for one question:
  1. router: a keyword legal area, a named instrument the index holds, or a
     strong whole-index BM25 match; otherwise no evidence (the service declines);
  2. text-quality filter: garbled or near-empty pages are skipped;
  3. definition lookup for "what does X mean" questions;
  4. named-instrument routing: the named instrument's pages fill up to half
     the budget;
  5. general BM25 search for the rest;
  6. version families: only the newest consolidation of an instrument is kept.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from legal_bot.jsregex import js_re, lower, matches, nfkc
from legal_bot.questions import extract_section
from legal_bot.retrieval.fts_query import build_fts_query
from legal_bot.retrieval.fts_search import FtsSearch, IndexRow
from legal_bot.retrieval.legal_category import infer_legal_categories, infer_legal_category
from legal_bot.retrieval.version_family import instrument_families
from legal_bot.types import CategoryStatus, RagCorpusStatus, RagEvidence, RagQueryInput

_UNSET: Any = object()


@dataclass
class DocumentVersion:
    # Normalized title with version dates and "as amended/updated" phrases removed.
    family: str
    # Version date as yyyymmdd when the title or file name states one.
    date: int | None
    # Group used by the newest-version filter.
    version_group: str | None = None


class CorpusIndexRetriever:
    def __init__(
        self,
        database_path: str | Path,
        indexed_at: str,
        *,
        version_families: Literal['title', 'instrument'] = 'title',
        named_scope: bool = True,
        multi_area: bool = False,
        fallback: dict[str, float] | None = _UNSET,
    ) -> None:
        self.indexed_at = indexed_at
        self.named_scope = named_scope
        self.multi_area = multi_area
        # Router B: on by default at -40 (chosen on dev-3 and dev-4); None turns it off.
        self.fallback = {'max_top_score': -40.0} if fallback is _UNSET else fallback
        self.database_path = Path(database_path).resolve()
        if not self.database_path.exists():
            raise FileNotFoundError(f'Corpus index not found at {self.database_path}; run legal-bot ingest')
        self.database = sqlite3.connect(
            f'file:{self.database_path.as_posix()}?mode=ro', uri=True, check_same_thread=False
        )
        self.lock = threading.Lock()
        self.fts = FtsSearch(self.database)
        self.documents: dict[str, DocumentVersion] = {}
        titles: dict[str, str] = {}
        for document_id, title, relative_path in self.database.execute(
            'SELECT document_id, title, relative_file_path FROM corpus_documents'
        ):
            self.documents[document_id] = document_version(title, relative_path)
            titles[document_id] = title
        # A family without a year joins the dated family of the same name only
        # when exactly one year exists.
        years: dict[str, dict[str, None]] = {}
        for version in self.documents.values():
            found = js_re(r'^(.*) ((?:19|20)\d{2})$', 'u').search(version.family)
            if found:
                years.setdefault(found.group(1), {})[found.group(2)] = None
        for version in self.documents.values():
            only = years.get(version.family)
            if only is not None and len(only) == 1:
                version.family = f'{version.family} {next(iter(only))}'
            version.version_group = version.family
        if version_families == 'instrument':
            for document_id, family in instrument_families(titles.items()).items():
                self.documents[document_id].version_group = family
        self._status: RagCorpusStatus | None = None

    def status(self) -> RagCorpusStatus:
        if self._status is not None:
            return self._status
        with self.lock:
            (documents,) = self.database.execute('SELECT COUNT(*) FROM corpus_documents').fetchone()
            categories = self.database.execute(
                'SELECT legal_category, COUNT(DISTINCT document_id) AS documents, COUNT(*) '
                'FROM corpus_chunks GROUP BY legal_category ORDER BY documents DESC'
            ).fetchall()
        self._status = RagCorpusStatus(
            state='ready' if documents > 0 else 'not_ready',
            index_schema_version='legal-bot-corpus-index-v1',
            last_successful_ingestion_at=self.indexed_at,
            categories=[CategoryStatus(name, docs, chunks, 'enabled') for name, docs, chunks in categories],
            limitations=[
                f'Corpus index of {documents} documents.',
                'Every document has legalStatus "unknown"; currentness is not verified.',
            ],
        )
        return self._status

    def warm_up(self) -> float:
        """Reads the index once so the OS caches it, then builds the row map.
        Returns the milliseconds it took."""
        started = time.perf_counter()
        try:
            with open(self.database_path, 'rb') as handle:
                while handle.read(4 * 1024 * 1024):
                    pass
            with self.lock:
                self.fts.rows_by_document()
        except OSError:
            pass
        return (time.perf_counter() - started) * 1000

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        with self.lock:
            return self._search(query)

    def _search(self, query: RagQueryInput) -> list[RagEvidence]:
        question = query.question
        areas = (
            infer_legal_categories(question)
            if self.multi_area
            else [area for area in [infer_legal_category(question)] if area is not None]
        )
        named = self._named_instrument_documents(instrument_names(question))
        in_scope = (
            named
            if named or not self.named_scope
            else self._named_instrument_documents(instrument_names(question, parentheses=True))
        )
        categories: list[str] | None
        if query.legal_category != 'all':
            categories = ['companies' if query.legal_category == 'corporate' else query.legal_category]
        elif areas:
            categories = areas
        elif in_scope:
            categories = [area for area in [self._category_of(in_scope[0])] if area is not None]
        elif self.fallback is not None and self._strong_whole_index_match(question):
            categories = None
        else:
            return []
        limit = query.result_limit
        pool = min(80, limit * 6)
        hindi_question = is_devanagari_dominant(question)
        candidates: list[IndexRow] = []
        seen: set[str] = set()

        def add(row: IndexRow) -> None:
            if row['chunk_id'] in seen or not (hindi_question or text_quality(row['text']) == 'usable'):
                return
            seen.add(row['chunk_id'])
            candidates.append(row)

        term = defined_term_asked(question)
        if term and named:
            cleaned_term = js_re(r'[^a-z0-9 ]', 'gu').sub('', term).replace(' ', r'\s+')
            pattern = js_re(
                rf'[“"―‖\'‘]\s*{cleaned_term}\s*[”"‖’\']\s*(?:,[^,]{{0,60}},\s*)?(?:means|includes)\b', 'iu'
            )
            cursor = self.database.execute(
                'SELECT c.chunk_id, c.document_id, c.title, c.authority, c.page_start, c.page_end, c.text, '
                'c.effective_date, c.final_pdf_url, c.official_landing_url, c.source_sha256, 0 AS score '
                'FROM corpus_chunks c WHERE c.document_id IN (SELECT value FROM json_each(?)) '
                "AND lower(c.text) LIKE ? AND (lower(c.text) LIKE '%means%' OR lower(c.text) LIKE '%includes%') "
                'ORDER BY c.page_start LIMIT 40',
                (json.dumps(named[:3]), f'%{term.split(" ")[0]}%'),
            )
            names = [column[0] for column in cursor.description]
            for values in cursor.fetchall():
                row = dict(zip(names, values, strict=True))
                if pattern.search(nfkc(row['text'])):
                    add(row)
        operators: tuple[Literal['AND', 'OR'], ...] = ('AND', 'OR')
        if named:
            for operator in operators:
                for row in self.fts.scoped(build_fts_query(question, operator), named, pool):
                    add(row)
        routed = len(candidates)
        for operator in operators:
            for row in self.fts.general(build_fts_query(question, operator), categories, pool):
                add(row)

        # Version preference: only the newest version's pages are kept.
        newest: dict[str, tuple[int, str]] = {}
        for row in candidates:
            version = self.documents.get(row['document_id'])
            if version is None or not version.date:
                continue
            group = version.version_group or version.family
            best = newest.get(group)
            if best is None or version.date > best[0]:
                newest[group] = (version.date, row['document_id'])

        def is_current(row: IndexRow) -> bool:
            version = self.documents.get(row['document_id'])
            if version is None or not version.date:
                return True
            best = newest.get(version.version_group or version.family)
            return best is not None and best[1] == row['document_id']

        question_words = heading_words(question)

        def by_heading(rows: list[IndexRow]) -> list[IndexRow]:
            ranked = [
                (
                    1 if js_re(r'arrangement\s+of\s+sections', 'iu').search(row['text']) else 0,
                    -heading_match(row['text'], question_words),
                    index,
                    row,
                )
                for index, row in enumerate(rows)
            ]
            ranked.sort(key=lambda item: (item[0], item[1], item[2]))
            return [item[3] for item in ranked]

        routed_rows = by_heading([row for row in candidates[:routed] if is_current(row)])
        general_rows = by_heading([row for row in candidates[routed:] if is_current(row)])
        half = math.ceil(limit / 2)
        rows = [*routed_rows[:half], *general_rows, *routed_rows[half:]][:limit]
        requested = extract_section(question)
        evidence: list[RagEvidence] = []
        for row in rows:
            source = row['final_pdf_url'] if row['final_pdf_url'] is not None else row['official_landing_url']
            names_section = requested is not None and (
                js_re(rf'\bsection\s+{requested}\b', 'iu').search(f'{row["title"]}\n{row["text"]}') is not None
            )
            evidence.append(
                RagEvidence(
                    chunk_id=row['chunk_id'],
                    document_id=row['document_id'],
                    title=row['title'],
                    authority=row['authority'],
                    section_identifier=requested if names_section and requested else f'Page {row["page_start"]}',
                    section_heading=None,
                    page_start=row['page_start'],
                    page_end=row['page_end'],
                    official_source_url=source if source and js_re(r'^https:\/\/', 'iu').search(source) else None,
                    effective_date=row['effective_date'],
                    retrieval_date=self.indexed_at,
                    sha256=row['source_sha256'],
                    legal_status='unknown',
                    text=row['text'],
                    score=-row['score'] if math.isfinite(row['score']) else 0,
                )
            )
        return evidence

    def _named_instrument_documents(self, names: list[str]) -> list[str]:
        """Documents whose own title is one of the named instruments, newest first."""
        if not names:
            return []
        year = js_re(r' (?:19|20)\d{2}$', 'u')
        found = [
            (document_id, version.date or 0)
            for document_id, version in self.documents.items()
            if any(
                version.family == name or (not year.search(name) and year.sub('', version.family, count=1) == name)
                for name in names
            )
        ]
        found.sort(key=lambda item: -item[1])
        return [document_id for document_id, _ in found]

    def _strong_whole_index_match(self, question: str) -> bool:
        """Router B's gate: the best BM25 match in the whole index must be strong enough."""
        top = self.fts.general(build_fts_query(question, 'OR'), None, 1)
        return bool(top) and top[0]['score'] <= self.fallback['max_top_score']  # type: ignore[index]

    def _category_of(self, document_id: str) -> str | None:
        found = self.database.execute(
            'SELECT legal_category FROM corpus_chunks WHERE document_id = ? LIMIT 1', (document_id,)
        ).fetchone()
        return found[0] if found else None

    def close(self) -> None:
        self.database.close()


HEADING_STOP_WORDS = frozenset(
    [
        'what',
        'which',
        'when',
        'where',
        'must',
        'shall',
        'have',
        'does',
        'under',
        'with',
        'from',
        'that',
        'this',
        'many',
        'much',
        'there',
        'their',
        'india',
    ]
)


def heading_words(text: str) -> set[str]:
    return {
        js_re(r'(?:ies|es|s)$', 'u').sub('', word, count=1)
        for word in matches(js_re(r'[a-z]{4,}', 'gu'), lower(text))
        if word not in HEADING_STOP_WORDS
    }


HEADINGS = js_re(r'(?:^|\s)\d{1,3}[A-Z]{0,2}\.\s+([A-Z][A-Za-z ,\'()-]{2,90}?)\s*\.?\s*[—–-]', 'gu')
DEFINED = js_re(r'[“"―‖]\s*([A-Za-z][A-Za-z ,\'()-]{2,80}?)\s*[”"‖’]\s*(?:,[^,]{0,60},\s*)?(?:means|includes)\b', 'gu')


def heading_match(text: str, question_words: set[str]) -> int:
    """Largest number of question words found in one heading on the page."""
    best = 0
    normalized = nfkc(text)
    for found in [*HEADINGS.finditer(normalized), *DEFINED.finditer(normalized)]:
        best = max(best, sum(1 for word in heading_words(found.group(1)) if word in question_words))
    return best


MONTHS = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6, 'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12}  # fmt: skip


def document_version(title: str, relative_path: str) -> DocumentVersion:
    """Version family and date from a title and file name."""
    source = f'{title} {relative_path.split("/")[-1]}'
    date: int | None = None
    numeric = js_re(r'(?:^|\D)(\d{2})[.\-/]?(\d{2})[.\-/]?((?:19|20)\d{2})(?!\d)', 'u').search(source)
    if numeric:
        day, month, year = int(numeric.group(1)), int(numeric.group(2)), int(numeric.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            date = year * 10_000 + month * 100 + day
    if date is None:
        worded = js_re(
            r'\b(\d{1,2})?(?:st|nd|rd|th)?\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*(\d{1,2})?,?\s*((?:19|20)\d{2})\b',
            'iu',
        ).search(source)
        if worded:
            day_text = worded.group(1) if worded.group(1) is not None else worded.group(3)
            date = (
                int(worded.group(4)) * 10_000
                + MONTHS[lower(worded.group(2))] * 100
                + (int(day_text) if day_text is not None else 1)
            )
    text = js_re(r'\.pdf$', 'iu').sub('', title, count=1)
    text = js_re(
        r'\s*[([]?\s*(?:up\s*to|upto|updated(?:\s+as)?\s+on|last\s+amended\s+on|as\s+amended\s+(?:up\s*to|by)|as\s+on)\b.*$',
        'iu',
    ).sub('', text, count=1)
    text = js_re(r'(?:^|[-_\s])\d{8}(?=[-_\s]|$)', 'gu').sub(' ', text)
    text = js_re(r'[-_]?\b(?:updated|amended)\b', 'giu').sub(' ', text)
    family = js_re(r'^the\s+', 'u').sub('', normalize_title(text), count=1)
    family = ' '.join(dict.fromkeys(family.split(' ')))
    return DocumentVersion(family=family, date=date)


def normalize_title(text: str) -> str:
    text = js_re(r'([a-z])([A-Z])', 'gu').sub(r'\1 \2', nfkc(text))
    text = js_re(r'([A-Za-z])(\d)', 'gu').sub(r'\1 \2', text)
    return js_re(r'[^a-z0-9]+', 'gu').sub(' ', lower(text)).strip()


def defined_term_asked(question: str) -> str | None:
    """The term a definition question asks about."""
    text = js_re(r'[“”"‘’\']', 'gu').sub('', nfkc(question))
    found = (
        js_re(
            r'\b(?:who|what)\s+(?:is|are)\s+(?:an?\s+|the\s+)?([a-z][a-z -]{2,60}?)\s+(?:under|in|as per|according to|for the purposes of)\b',
            'iu',
        ).search(text)
        or js_re(r'\bwhat\s+does\s+(?:an?\s+|the\s+)?([a-z][a-z -]{2,60}?)\s+mean\b', 'iu').search(text)
        or js_re(
            r'\b(?:meaning|definition)\s+of\s+(?:an?\s+|the\s+)?([a-z][a-z -]{2,60}?)(?:\s+(?:under|in)\b|[?.]|$)',
            'iu',
        ).search(text)
    )
    term = lower(found.group(1).strip()) if found and found.group(1) else None
    return term if term and len(term.split(' ')) <= 6 else None


# Standard abbreviations of Indian legal instruments, expanded to the words
# their official titles use. Only abbreviations seen in the development sets.
INSTRUMENT_ABBREVIATIONS = [
    (js_re(r'\bNCLT\b', 'gu'), 'National Company Law Tribunal'),
    (js_re(r'\bCIRP Regulations\b', 'gu'), 'IBBI Insolvency Resolution Process for Corporate Persons Regulations'),
    (
        js_re(r'\b(?:SEBI )?LODR Regulations\b', 'gu'),
        'Securities and Exchange Board of India Listing Obligations and Disclosure Requirements Regulations',
    ),
    (
        js_re(r'\b(?:SEBI )?(?:PIT|Insider Trading) Regulations\b', 'gu'),
        'Securities and Exchange Board of India Prohibition of Insider Trading Regulations',
    ),
    (js_re(r'\bFEMA\b(?= [A-Z(])', 'gu'), 'Foreign Exchange Management'),
]
NAMES_PARENTHESES = js_re(
    r'((?:[A-Z][A-Za-z-]*\s+)(?:(?:[A-Z][A-Za-z-]*|of|and|for|the|\([^()]{1,120}\))\s+)*?(?:Act|Rules|Regulations|Code))(?:,?\s*((?:19|20)\d{2}))?',
    'gu',
)
NAMES = js_re(
    r'((?:[A-Z][A-Za-z-]*\s+)(?:(?:[A-Z][A-Za-z-]*|of|and|for|the)\s+)*?(?:Act|Rules|Regulations|Code))(?:,?\s*((?:19|20)\d{2}))?',
    'gu',
)


def instrument_names(question: str, *, parentheses: bool = False) -> list[str]:
    """Instrument names a question mentions, normalized like titles.

    With ``parentheses``, names that put part of the title in parentheses are
    read too; that reading decides scope only.
    """
    pattern = NAMES_PARENTHESES if parentheses else NAMES
    names: dict[str, None] = {}
    normalized = nfkc(question)
    expanded = normalized
    for abbreviation, full in INSTRUMENT_ABBREVIATIONS:
        expanded = abbreviation.sub(full, expanded)
    for found in [*pattern.finditer(normalized), *pattern.finditer(expanded)]:
        base = js_re(r'^(?:under|as of|as per|per|in|what|how|does|do|is|are|can)\s+', 'u').sub(
            '', normalize_title(found.group(1)), count=1
        )
        base = js_re(r'^the\s+', 'u').sub('', base, count=1)
        if len(base.split(' ')) < 2:
            continue
        names[f'{base} {found.group(2)}' if found.group(2) else base] = None
    return list(names)


LEGACY_FONT_WORD = js_re(r'^(?:Hkk[a-z]*|[a-z]*kk[A-Z][a-z]*|ljdkj|dEiuh|izk[a-z]*|[a-z]*[A-Z][a-z]*[A-Z][a-z]*)$', 'u')


def text_quality(text: str) -> Literal['usable', 'devanagari', 'garbled', 'near_empty']:
    """Hindi, legacy-font garbage and near-empty chunks cannot answer an English question."""
    devanagari = len(matches(js_re(r'[ऀ-ॿ]', 'gu'), text))
    latin = len(matches(js_re(r'[A-Za-z]', 'gu'), text))
    if devanagari + latin < 50:
        return 'near_empty'
    if devanagari / (devanagari + latin) > 0.3:
        return 'devanagari'
    words = matches(js_re(r'[A-Za-z]{3,}', 'gu'), text)
    legacy = sum(1 for word in words if LEGACY_FONT_WORD.search(word))
    if words and legacy / len(words) > 0.08:
        return 'garbled'
    return 'usable'


def is_devanagari_dominant(text: str) -> bool:
    return len(matches(js_re(r'[ऀ-ॿ]', 'gu'), text)) > len(matches(js_re(r'[A-Za-z]', 'gu'), text))
