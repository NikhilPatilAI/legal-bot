"""BM25 search over the corpus index.

An OR query over a long question matches most of the corpus. Joining every
match to its text just to apply the short-chunk penalty took seconds, so the
matches are ranked inside FTS5 first and only the best are joined. The depth
grows until no unseen row could still enter the results, so the rows, scores
and order are exactly those of the full join.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from typing import Any

ROW_COLUMNS = (
    'c.chunk_id, c.document_id, c.title, c.authority, c.page_start, c.page_end, c.text, '
    'c.effective_date, c.final_pdf_url, c.official_landing_url, c.source_sha256'
)
# BM25 over title (weight 6) and text (weight 1). Lower is better.
BM25 = 'bm25(corpus_chunks_fts, 0, 6, 1, 0.5, 0.5, 0.5)'
# Metadata-only and very short chunks are pushed down. Never negative.
PENALTY = (
    "CASE WHEN c.content_kind = 'metadata_only' THEN 20 WHEN length(c.text) < 120 THEN 20 "
    'WHEN length(c.text) < 300 THEN 8 ELSE 0 END'
)
DEPTH_GROWTH = 4

IndexRow = dict[str, Any]


class FtsSearch:
    def __init__(self, database: sqlite3.Connection, initial_depth: int = 2_000) -> None:
        self.database = database
        self.initial_depth = initial_depth
        self._document_rows: Mapping[str, list[int]] | None = None

    def _all(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        cursor = self.database.execute(sql, params)
        names = [column[0] for column in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def general(self, match: str, category: str | Sequence[str] | None, limit: int) -> list[IndexRow]:
        """Best rows of the whole index, or of the given legal categories."""
        categories = (
            None if category is None else json.dumps([category] if isinstance(category, str) else list(category))
        )
        depth = self.initial_depth
        while True:
            found = self._all(
                f'SELECT rowid AS id, {BM25} AS raw FROM corpus_chunks_fts '
                'WHERE corpus_chunks_fts MATCH ? ORDER BY raw, id LIMIT ?',
                match,
                depth,
            )
            rows = self._rows_of(found, categories, limit)
            # Every match was considered, or no unseen row can beat the last result.
            complete = len(found) < depth
            if complete or (len(rows) == limit and rows[limit - 1]['score'] < found[-1]['raw']):
                return rows
            depth *= DEPTH_GROWTH

    def scoped(self, match: str, document_ids: Sequence[str], limit: int) -> list[IndexRow]:
        """Best rows of the given documents only."""
        rows_by_document = self.rows_by_document()
        ids = [row for document in document_ids for row in rows_by_document.get(document, [])]
        if not ids:
            return []
        found = self._all(
            f'SELECT rowid AS id, {BM25} AS raw FROM corpus_chunks_fts '
            'WHERE corpus_chunks_fts MATCH ? AND +rowid IN (SELECT value FROM json_each(?))',
            match,
            json.dumps(ids),
        )
        return self._rows_of(found, None, limit)

    def rows_by_document(self) -> Mapping[str, list[int]]:
        """FTS row numbers of each document, linked through chunk_id. Built once."""
        if self._document_rows is not None:
            return self._document_rows
        rows: dict[str, list[int]] = {}
        for row_id, document in self.database.execute(
            'SELECT f.rowid, c.document_id FROM corpus_chunks_fts f '
            'JOIN corpus_chunks c ON c.chunk_id = f.chunk_id'
        ):
            rows.setdefault(document, []).append(row_id)
        self._document_rows = rows
        return rows

    def _rows_of(self, found: list[dict[str, Any]], categories: str | None, limit: int) -> list[IndexRow]:
        raw = {item['id']: item['raw'] for item in found}
        looked_up = self._all(
            f'SELECT f.rowid AS id, {PENALTY} AS score, {ROW_COLUMNS} '
            'FROM json_each(?) j '
            'CROSS JOIN corpus_chunks_fts f ON f.rowid = j.value '
            'CROSS JOIN corpus_chunks c ON c.chunk_id = f.chunk_id '
            'WHERE (? IS NULL OR c.legal_category IN (SELECT value FROM json_each(?)))',
            json.dumps(list(raw)),
            categories,
            categories,
        )
        for row in looked_up:
            row['score'] = raw[row['id']] + row['score']
        looked_up.sort(key=lambda row: (row['score'], row['id']))
        result = []
        for row in looked_up[:limit]:
            row.pop('id')
            result.append(row)
        return result
