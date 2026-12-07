"""PDF -> SQLite FTS5 index.

  manifest.json --validate--> hash each PDF --extract text--> page chunks
  --one transaction per document--> corpus_documents, corpus_chunks,
  corpus_chunks_fts (BM25 full-text index)

Re-running is incremental: a PDF whose SHA-256 is already indexed is skipped.
A failing PDF is reported and does not stop the run.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from legal_bot.ingestion.document_extractor import DocumentExtractor, ExtractedDocument
from legal_bot.ingestion.manifest import Manifest, ManifestEntry, provenance_problems
from legal_bot.ingestion.page_chunker import PageChunk, SourceDocument, create_page_chunks
from legal_bot.ingestion.pdf_extractor import LocalPdfExtractor

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS index_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS corpus_documents (
  source_sha256 TEXT PRIMARY KEY,
  document_id TEXT NOT NULL UNIQUE,
  title TEXT NOT NULL,
  authority TEXT NOT NULL,
  legal_category TEXT NOT NULL,
  document_type TEXT,
  relative_file_path TEXT NOT NULL,
  final_pdf_url TEXT,
  official_landing_url TEXT,
  extraction_status TEXT NOT NULL CHECK (extraction_status IN ('extracted', 'ocr_required')),
  page_count INTEGER NOT NULL,
  text_characters INTEGER NOT NULL,
  legal_status TEXT NOT NULL CHECK (legal_status = 'unknown'),
  metadata_warnings_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS corpus_chunks (
  chunk_id TEXT PRIMARY KEY,
  source_sha256 TEXT NOT NULL REFERENCES corpus_documents(source_sha256) ON DELETE CASCADE,
  document_id TEXT NOT NULL,
  title TEXT NOT NULL,
  authority TEXT NOT NULL,
  legal_category TEXT NOT NULL,
  document_type TEXT,
  document_number TEXT,
  publication_date TEXT,
  effective_date TEXT,
  amendment_date TEXT,
  language TEXT NOT NULL,
  legal_status TEXT NOT NULL,
  page_start INTEGER NOT NULL,
  page_end INTEGER NOT NULL,
  text TEXT NOT NULL,
  content_kind TEXT NOT NULL,
  relative_file_path TEXT NOT NULL,
  official_landing_url TEXT,
  final_pdf_url TEXT,
  metadata_warnings_json TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS corpus_chunks_fts USING fts5(
  chunk_id UNINDEXED, title, text, authority, legal_category, document_type,
  tokenize = 'unicode61 remove_diacritics 2'
);
CREATE INDEX IF NOT EXISTS corpus_chunks_document_id ON corpus_chunks(document_id);
CREATE INDEX IF NOT EXISTS corpus_chunks_category ON corpus_chunks(legal_category);
"""


@dataclass
class IngestReport:
    manifest_documents: int
    indexed: int = 0
    already_indexed: int = 0
    ocr_required: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)
    total_documents: int = 0
    total_chunks: int = 0
    built_at: str = ''


def create_index_schema(database: sqlite3.Connection) -> None:
    database.executescript(SCHEMA)


def ingest(
    manifest_path: str | Path,
    index_path: str | Path,
    allow_unofficial: bool = False,
    on_progress: Callable[[str, str], None] | None = None,
    extractor: DocumentExtractor | None = None,
    now: Callable[[], dt.datetime] | None = None,
) -> IngestReport:
    manifest_file = Path(manifest_path).resolve()
    root = manifest_file.parent
    manifest = Manifest.model_validate(json.loads(manifest_file.read_text(encoding='utf-8')))
    Path(index_path).resolve().parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(Path(index_path).resolve(), isolation_level=None)
    create_index_schema(database)
    existing = {row[0] for row in database.execute('SELECT source_sha256 FROM corpus_documents')}
    extractor = extractor or LocalPdfExtractor(max_pages=2_000)
    report = IngestReport(manifest_documents=len(manifest.documents))
    progress = on_progress or (lambda file, outcome: None)
    try:
        for entry in manifest.documents:
            file = entry.file.replace('\\', '/')
            try:
                problems = provenance_problems(entry, allow_unofficial)
                if problems:
                    raise ValueError('; '.join(problems))
                path = (root / file).resolve()
                if not path.is_relative_to(root):
                    raise ValueError('file is outside the manifest folder')
                sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
                if sha256 in existing:
                    report.already_indexed += 1
                    progress(file, 'skipped')
                    continue
                source = _source_document(entry, file, sha256, allow_unofficial)
                extracted = extractor.extract(source.document_id, str(path), sha256)
                _write_document(database, source, extracted, create_page_chunks(source, extracted))
                existing.add(sha256)
                report.indexed += 1
                if extracted.status == 'ocr_required':
                    report.ocr_required += 1
                progress(file, 'indexed')
            except Exception as error:  # noqa: BLE001
                report.failures.append({'file': file, 'error': str(error)})
                progress(file, 'failed')
        database.execute("INSERT INTO corpus_chunks_fts(corpus_chunks_fts) VALUES ('optimize')")
        built = (now or (lambda: dt.datetime.now(dt.UTC)))()
        report.built_at = built.astimezone(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z')
        database.execute(
            "INSERT INTO index_metadata (key, value) VALUES ('built_at', ?) "
            'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
            (report.built_at,),
        )
        report.total_documents = database.execute('SELECT COUNT(*) FROM corpus_documents').fetchone()[0]
        report.total_chunks = database.execute('SELECT COUNT(*) FROM corpus_chunks').fetchone()[0]
        # Fold the write-ahead log back into one self-contained file, so the
        # index can be copied, shipped in an image and opened read-only.
        database.execute('PRAGMA journal_mode = DELETE')
    finally:
        database.close()
    return report


def _source_document(entry: ManifestEntry, file: str, sha256: str, allow_unofficial: bool) -> SourceDocument:
    return SourceDocument(
        # Content-addressed: the same PDF always gets the same id.
        document_id=f'legal_{sha256[:24]}',
        sha256=sha256,
        title=entry.title,
        authority=entry.authority,
        legal_category=entry.legal_category,
        document_type=entry.document_type,
        document_number=entry.document_number,
        publication_date=entry.publication_date,
        effective_date=entry.effective_date,
        amendment_date=entry.amendment_date,
        language=entry.language,
        relative_file_path=file,
        official_landing_url=entry.official_landing_url,
        final_pdf_url=entry.final_pdf_url,
        notes=entry.notes,
        warnings=['SOURCE_NOT_ON_OFFICIAL_ALLOW_LIST'] if allow_unofficial else [],
    )


def _write_document(
    database: sqlite3.Connection, source: SourceDocument, extracted: ExtractedDocument, chunks: list[PageChunk]
) -> None:
    """One transaction per document: a crash never leaves a half-indexed PDF."""
    database.execute('BEGIN IMMEDIATE')
    try:
        database.execute(
            'INSERT INTO corpus_documents (source_sha256, document_id, title, authority, legal_category, '
            'document_type, relative_file_path, final_pdf_url, official_landing_url, extraction_status, '
            "page_count, text_characters, legal_status, metadata_warnings_json) VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unknown', ?)",
            (
                source.sha256, source.document_id, source.title, source.authority, source.legal_category,
                source.document_type, source.relative_file_path, source.final_pdf_url, source.official_landing_url,
                extracted.status, extracted.page_count, sum(page.text_character_count for page in extracted.pages),
                json.dumps(source.warnings, separators=(',', ':')),
            ),
        )  # fmt: skip
        for chunk in chunks:
            database.execute(
                'INSERT INTO corpus_chunks (chunk_id, source_sha256, document_id, title, authority, legal_category, '
                'document_type, document_number, publication_date, effective_date, amendment_date, language, '
                'legal_status, page_start, page_end, text, content_kind, relative_file_path, official_landing_url, '
                'final_pdf_url, metadata_warnings_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '
                '?, ?, ?, ?)',
                (
                    chunk.chunk_id, chunk.source_sha256, chunk.document_id, chunk.title, chunk.authority,
                    chunk.legal_category, chunk.document_type, chunk.document_number, chunk.publication_date,
                    chunk.effective_date, chunk.amendment_date, chunk.language, chunk.legal_status,
                    chunk.page_start, chunk.page_end, chunk.text, chunk.content_kind, chunk.relative_file_path,
                    chunk.official_landing_url, chunk.final_pdf_url,
                    json.dumps(chunk.metadata_warnings, ensure_ascii=False, separators=(',', ':')),
                ),
            )  # fmt: skip
            database.execute(
                'INSERT INTO corpus_chunks_fts (chunk_id, title, text, authority, legal_category, document_type) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (chunk.chunk_id, chunk.title, chunk.text, chunk.authority, chunk.legal_category, chunk.document_type),
            )
        database.execute('COMMIT')
    except BaseException:
        database.execute('ROLLBACK')
        raise
