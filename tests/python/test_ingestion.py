"""Ingestion: PDF extraction (pypdf), page and section chunking, the manifest,
end-to-end indexing, and linked-provision expansion.

The TypeScript extractor took an injectable pdf.js loader, so its tests could
stall or flood the parser. pypdf is called directly here, so those cases are
tested with real PDFs instead, and the parser deadline has no Python
equivalent. Fixture text is synthetic unless it comes from a bundled official
PDF."""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from pypdf import PdfReader, PdfWriter

from legal_bot.ingestion.document_extractor import ExtractedDocument
from legal_bot.ingestion.ingest import ingest
from legal_bot.ingestion.legal_section_chunker import LegalChunk, create_legal_chunks
from legal_bot.ingestion.manifest import Manifest, is_official_legal_url
from legal_bot.ingestion.page_chunker import SourceDocument, create_page_chunks, split_text
from legal_bot.ingestion.pdf_extractor import LocalPdfExtractor, normalize_extracted_text, page_text
from legal_bot.ingestion.source_manifest import create_document_id, parse_source_manifest
from legal_bot.rag_service import DeterministicExtractComposer, LegalRagService
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.retrieval.provision_expansion_retriever import ProvisionExpansionRetriever
from legal_bot.retrieval.provision_graph import ProvisionGraph
from legal_bot.types import RagCorpusStatus, RagEvidence, RagQueryInput

SAMPLE_PDF = Path('data/sample-pdfs/llp-act-2008.pdf')
DOCUMENT_ID = 'legal_1234567890abcdef12345678'

# --- PDF extraction ----------------------------------------------------------


def write_pdf(path: Path, data: bytes) -> str:
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def blank_pdf(pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_rejects_oversized_input_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / 'fixture.pdf'
    sha = write_pdf(path, b'%PDF-limit-fixture')
    with pytest.raises(ValueError, match='byte limit'):
        LocalPdfExtractor(max_bytes=8).extract(DOCUMENT_ID, str(path), sha)


@pytest.mark.parametrize('max_bytes', [0, -1, 0.5])
def test_rejects_invalid_parser_budgets(max_bytes: Any) -> None:
    with pytest.raises(ValueError, match='positive integers'):
        LocalPdfExtractor(max_bytes=max_bytes)


def test_rejects_checksum_drift_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / 'fixture.pdf'
    write_pdf(path, b'%PDF-checksum-fixture')
    with pytest.raises(ValueError, match='checksum'):
        LocalPdfExtractor().extract(DOCUMENT_ID, str(path), '0' * 64)


def test_marks_image_only_documents_as_requiring_ocr(tmp_path: Path) -> None:
    path = tmp_path / 'blank.pdf'
    sha = write_pdf(path, blank_pdf(2))
    result = LocalPdfExtractor().extract(DOCUMENT_ID, str(path), sha)
    assert result.status == 'ocr_required'
    assert 'cloud ocr' in ' '.join(result.warnings).lower()


def test_extracts_page_scoped_embedded_text_from_an_official_pdf() -> None:
    sha = hashlib.sha256(SAMPLE_PDF.read_bytes()).hexdigest()
    result = LocalPdfExtractor().extract(DOCUMENT_ID, str(SAMPLE_PDF), sha)
    assert result.status == 'extracted'
    assert result.page_count == len(result.pages) > 20
    assert [page.page_number for page in result.pages] == list(range(1, result.page_count + 1))
    assert any('designated partners' in page.text for page in result.pages)


def test_separates_raised_footnote_markers_but_keeps_small_capitals_joined() -> None:
    # Page 5 of the LLP Act: footnote markers sit 4 pt above the baseline at 6.96 pt.
    page = PdfReader(SAMPLE_PDF).pages[4]
    plain = normalize_extracted_text(page.extract_text())
    spaced = normalize_extracted_text(page_text(page))
    assert 'such date1' in plain and '2[section' in plain
    assert 'such date 1' in spaced and '2 [section' in spaced
    assert 'PRELIMINARY' in spaced and 'P RELIMINARY' not in spaced


def test_baseline_spacing_only_adds_spaces() -> None:
    for page in PdfReader(SAMPLE_PDF).pages:
        assert page_text(page).replace(' ', '') == page.extract_text().replace(' ', '')


def test_bounds_cumulative_extracted_text() -> None:
    sha = hashlib.sha256(SAMPLE_PDF.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='character limit'):
        LocalPdfExtractor(max_text_characters=10).extract(DOCUMENT_ID, str(SAMPLE_PDF), sha)


def test_repairs_only_lowercase_line_break_hyphenation() -> None:
    assert normalize_extracted_text('trans-\nactions') == 'transactions'
    assert normalize_extracted_text('Section-\nTwo') == 'Section-\nTwo'
    assert normalize_extracted_text('a  b \n\n\n\n c') == 'a b\n\nc'


# --- page chunking -----------------------------------------------------------


def record() -> SourceDocument:
    return SourceDocument(
        document_id=f'legal_{"a" * 24}',
        sha256='a' * 64,
        title='Synthetic Act',
        authority='India Code',
        legal_category='companies',
        document_type='act',
        document_number=None,
        publication_date='2013-08-29',
        effective_date=None,
        amendment_date=None,
        language='English',
        relative_file_path='folder\\act.pdf',
        official_landing_url='https://indiacode.gov.in/handle/example',
        final_pdf_url='https://indiacode.gov.in/example.pdf',
        notes=None,
        warnings=['MISSING_REUSE_PERMISSION_REFERENCE'],
    )


def extracted(*texts: str) -> ExtractedDocument:
    return ExtractedDocument.model_validate(
        {
            'schemaVersion': '1.0.0',
            'documentId': f'legal_{"a" * 24}',
            'sourceSha256': 'b' * 64,
            'extractor': 'pdfjs-dist',
            'extractedAt': '2026-09-02T00:00:00.000Z',
            'pageCount': len(texts),
            'status': 'extracted' if any(texts) else 'ocr_required',
            'pages': [
                {
                    'pageNumber': index + 1,
                    'text': text,
                    'textCharacterCount': len(text),
                    'extractionMethod': 'embedded_text',
                    'confidence': None,
                }
                for index, text in enumerate(texts)
            ],
            'warnings': [],
        }
    )


def test_creates_deterministic_page_bounded_chunks() -> None:
    first = create_page_chunks(record(), extracted('A ' * 900, 'B ' * 100), 800, 100)
    second = create_page_chunks(record(), extracted('A ' * 900, 'B ' * 100), 800, 100)
    assert len(first) > 2
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert all(chunk.page_start == chunk.page_end for chunk in first)
    assert all(chunk.source_sha256 == 'a' * 64 and chunk.legal_status == 'unknown' for chunk in first)
    assert {chunk.page_start for chunk in first} == {1, 2}


def test_creates_a_labelled_metadata_only_chunk_without_text() -> None:
    chunks = create_page_chunks(record(), extracted('', ''))
    assert len(chunks) == 1
    assert (chunks[0].content_kind, chunks[0].page_start, chunks[0].page_end) == ('metadata_only', 1, 1)
    assert 'OCR_REQUIRED_NO_EXTRACTABLE_TEXT' in chunks[0].metadata_warnings


def test_validates_chunk_bounds_and_overlap() -> None:
    split_text('text', 499, 0)
    with pytest.raises(ValueError, match='maxCharacters'):
        create_page_chunks(record(), extracted('text'), max_characters=499)
    with pytest.raises(ValueError, match='overlapCharacters'):
        create_page_chunks(record(), extracted('text'), max_characters=1_000, overlap_characters=500)


def test_accepts_labelled_tesseract_page_output() -> None:
    document = extracted('OCR legal text')
    document.extractor = 'pypdf+tesseract'
    document.pages[0].extraction_method = 'ocr_tesseract'
    revalidated = ExtractedDocument.model_validate(document.to_json())
    assert revalidated.pages[0].extraction_method == 'ocr_tesseract'
    chunks = create_page_chunks(record(), document)
    assert (chunks[0].content_kind, chunks[0].page_start, chunks[0].page_end) == ('ocr_text', 1, 1)
    assert 'OCR_TESSERACT_TEXT_UNVALIDATED' in chunks[0].metadata_warnings


# --- legal section chunking ----------------------------------------------------

IDENTITY = {
    'authority': 'technology_development_board',
    'officialLandingUrl': 'https://www.tdb.gov.in/',
    'version': 'fixture-version',
}
SECTION_DOCUMENT = create_document_id('technology_development_board', 'https://www.tdb.gov.in/', 'fixture-version')
SECTION_SHA = 'a' * 64
SECTION_MANIFEST = parse_source_manifest(
    {
        **IDENTITY,
        'documentId': SECTION_DOCUMENT,
        'title': 'The Companies Act, 2013',
        'jurisdiction': 'India',
        'legalCategory': 'corporate',
        'documentType': 'act',
        'originalDownloadUrl': 'https://www.tdb.gov.in/sites/default/files/fixture.pdf',
        'publicationDate': '2013-08-29',
        'effectiveDate': None,
        'amendmentDate': None,
        'retrievedAt': '2026-09-01T00:00:00.000Z',
        'legalStatus': 'unknown',
        'supersedes': [],
        'supersededBy': [],
        'sha256': SECTION_SHA,
        'mimeType': 'application/pdf',
        'originalFilename': 'fixture.pdf',
        'pageCount': 3,
        'sourceAccessStatus': 'downloaded',
        'localPath': f'.rag-corpus/raw/technology_development_board/{SECTION_DOCUMENT}/fixture-version/{SECTION_SHA}.pdf',
        'azureBlobPath': None,
        'extractionStatus': 'extracted',
        'indexingStatus': 'not_started',
        'knownGaps': ['Synthetic structure fixture; not release evidence.'],
    }
)
CONSENT = 'The Board must consent to the disclosed related-party arrangement. ' * 5
AGENDA = 'The agenda shall disclose the relationship and relevant terms. ' * 5
SECTION_PAGES = [
    'ARRANGEMENT OF SECTIONS\n149. Company to have Board of Directors.\nCHAPTER XI\n'
    'APPOINTMENT AND QUALIFICATIONS OF DIRECTORS',
    'CHAPTER XI\nAPPOINTMENT AND QUALIFICATIONS OF DIRECTORS\n1. Short title. — (1) This is the operative start.\n'
    '149. Company to have Board of Directors. — (1) Every company shall have a Board. (2) Section 149 applies '
    'with section 150.',
    'CHAPTER XII\nM EETINGS OF BOARD AND ITS POWERS\n173. Meetings of Board. — (1) The Board shall meet. (2) '
    f'Participation may be electronic.\n188. Related party\ntransactions. — (1) {CONSENT} (2) {AGENDA} (3) The '
    'minutes shall preserve the decision. (a) Sale or supply. (b) Leasing.',
]
SECTION_EXTRACTED = ExtractedDocument.model_validate(
    {
        'schemaVersion': '1.0.0',
        'documentId': SECTION_DOCUMENT,
        'sourceSha256': SECTION_SHA,
        'extractor': 'pdfjs-dist',
        'extractedAt': '2026-09-01T00:00:00.000Z',
        'pageCount': 3,
        'status': 'extracted',
        'warnings': [],
        'pages': [
            {
                'pageNumber': index + 1,
                'extractionMethod': 'embedded_text',
                'confidence': None,
                'textCharacterCount': len(text),
                'text': text,
            }
            for index, text in enumerate(SECTION_PAGES)
        ],
    }
)


def test_finds_operative_sections_not_the_arrangement_entry() -> None:
    chunks = create_legal_chunks(SECTION_MANIFEST, SECTION_EXTRACTED, max_characters=500)
    assert list(dict.fromkeys(chunk.section_number for chunk in chunks)) == ['1', '149', '173', '188']
    s149 = next(chunk for chunk in chunks if chunk.section_number == '149')
    assert s149.page_start == 2
    assert s149.chapter == 'CHAPTER XI — APPOINTMENT AND QUALIFICATIONS OF DIRECTORS'
    assert s149.cross_references == ['150']
    s173 = next(chunk for chunk in chunks if chunk.section_number == '173')
    assert s173.chapter == 'CHAPTER XII — MEETINGS OF BOARD AND ITS POWERS'
    assert '(b) Leasing' in '\n'.join(chunk.text for chunk in chunks if chunk.section_number == '188')


def test_produces_stable_ids_and_parent_links_for_long_sections() -> None:
    first = create_legal_chunks(SECTION_MANIFEST, SECTION_EXTRACTED, max_characters=500)
    assert create_legal_chunks(SECTION_MANIFEST, SECTION_EXTRACTED, max_characters=500) == first
    long = [chunk for chunk in first if chunk.section_number == '188']
    assert len(long) > 1
    assert long[0].parent_chunk_id is not None
    assert len({chunk.parent_chunk_id for chunk in long}) == 1


# --- end-to-end ingestion over an official PDF ---------------------------------

LLP_URL = 'https://indiacode.gov.in/server/api/core/bitstreams/eebd9c23-655b-4e6e-a0ab-25033a8e3834/content'
LLP = {
    'file': 'llp.pdf',
    'title': 'The Limited Liability Partnership Act, 2008',
    'authority': 'India Code',
    'legalCategory': 'llp',
    'documentType': 'act',
    'finalPdfUrl': LLP_URL,
}


@pytest.fixture(scope='module')
def corpus_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp('ingest')
    shutil.copyfile(SAMPLE_PDF, folder / 'llp.pdf')
    return folder


def manifest(folder: Path, name: str, entries: list[dict[str, Any]]) -> Path:
    path = folder / f'manifest-{name}.json'
    body = {'schemaVersion': 'legal-bot-manifest-v1', 'documents': entries}
    path.write_text(json.dumps(body), encoding='utf-8', newline='\n')
    return path


def test_indexes_an_official_pdf_and_answers_with_a_page_citation(corpus_folder: Path) -> None:
    index = corpus_folder / 'index.sqlite'
    built = dt.datetime(2026, 9, 30, tzinfo=dt.UTC)
    report = ingest(manifest(corpus_folder, 'one', [LLP]), index, now=lambda: built)
    assert (report.indexed, report.failures, report.total_documents) == (1, [], 1)
    assert report.total_chunks > 20
    assert report.built_at == '2026-09-30T00:00:00.000Z'

    retriever = CorpusIndexRetriever(index, report.built_at)
    try:
        service = LegalRagService(retriever, DeterministicExtractComposer())
        query = RagQueryInput(
            question='How many designated partners must a limited liability partnership have?',
            legal_category='all',
            result_limit=5,
        )
        result = asyncio.run(service.query(query, 'request-1'))
        assert not result.abstained
        # Section 7 of the Act, found by its heading "Designated partners".
        assert 'at least two designated partners' in result.answer
        assert result.citations[0].title == 'The Limited Liability Partnership Act, 2008'
        assert result.citations[0].official_source_url == LLP_URL
        assert result.citations[0].section_identifier.startswith('Page ')
        assert retriever.status().last_successful_ingestion_at == report.built_at
    finally:
        retriever.close()

    again = ingest(manifest(corpus_folder, 'again', [LLP]), index)
    assert (again.indexed, again.already_indexed, again.total_documents) == (0, 1, 1)


def test_refuses_unofficial_sources_unless_allowed(corpus_folder: Path) -> None:
    unofficial = {**LLP, 'finalPdfUrl': 'https://example.com/llp.pdf'}
    path = manifest(corpus_folder, 'unofficial', [unofficial])
    refused = ingest(path, corpus_folder / 'refused.sqlite')
    assert refused.indexed == 0
    assert 'official' in refused.failures[0]['error']
    assert ingest(path, corpus_folder / 'allowed.sqlite', allow_unofficial=True).indexed == 1


def test_reports_a_missing_file_without_stopping(corpus_folder: Path) -> None:
    path = manifest(corpus_folder, 'partial', [{**LLP, 'file': 'missing.pdf'}, LLP])
    report = ingest(path, corpus_folder / 'partial.sqlite')
    assert report.indexed == 1
    assert len(report.failures) == 1
    assert report.failures[0]['file'] == 'missing.pdf'


def test_accepts_only_https_urls_on_the_official_allow_list() -> None:
    assert is_official_legal_url('https://indiacode.gov.in/x.pdf')
    assert is_official_legal_url('https://www.cbic-gst.gov.in/x.pdf')
    assert not is_official_legal_url('http://indiacode.gov.in/x.pdf')
    assert not is_official_legal_url('https://indiacode.gov.in.evil.test/x.pdf')


@pytest.mark.parametrize(
    'document',
    [
        {'title': 'T', 'authority': 'A', 'legalCategory': 'llp', 'file': '../secret.pdf'},
        {'title': 'T', 'authority': 'A', 'legalCategory': 'astrology', 'file': 'a.pdf'},
    ],
)
def test_rejects_escaping_paths_and_unknown_legal_areas(document: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        Manifest.model_validate({'schemaVersion': 'legal-bot-manifest-v1', 'documents': [document]})


# --- linked-provision expansion ------------------------------------------------


def chunk(section: str, text: str, cross_references: list[str] | None = None) -> LegalChunk:
    # Synthetic ids outside the production id pattern, as in the TypeScript test.
    return LegalChunk.model_construct(
        chunk_id=f'chunk_{section}',
        document_id='legal_fixture',
        act_or_regulation='Fixture Act',
        chapter=None,
        part=None,
        section_number=section,
        section_heading=f'Heading {section}',
        subsection=None,
        clause=None,
        page_start=1,
        page_end=1,
        text=text,
        effective_date=None,
        legal_status='unknown',
        authority='fixture',
        official_source_url='https://example.gov/fixture.pdf',
        sha256='c' * 64,
        parent_chunk_id=None,
        cross_references=cross_references or [],
    )


CHUNKS = [
    chunk(
        '2',
        'Section 2 — Definitions\n(1) ―board meeting‖ means a meeting of the Board;\n(85) ―small company‖ means a '
        'company, other than a public company, whose capital is small:\nProvided that nothing in this clause shall '
        'apply to a holding company or a subsidiary company;\n(86) ―subscribed capital‖ means capital subscribed '
        'by members;',
    ),
    chunk(
        '173',
        'Section 173 — Meetings of Board. A small company shall hold one meeting in each half of a calendar year, '
        'subject to section 174.',
        ['174'],
    ),
    chunk(
        '174',
        'Section 174 — Quorum for meetings of Board. The quorum for a meeting of the Board shall be one third of its '
        'total strength.',
    ),
    chunk('300', 'Section 300 — Unrelated provision about winding up.'),
]
GRAPH = ProvisionGraph(CHUNKS)
EXPANSION_QUERY = RagQueryInput(
    question='Does a small company need four board meetings of the quorum?', legal_category='corporate', result_limit=4
)


def to_evidence(item: LegalChunk, score: float, **changes: str) -> RagEvidence:
    return RagEvidence(
        chunk_id=changes.get('chunk_id', item.chunk_id),
        document_id=changes.get('document_id', item.document_id),
        title=item.act_or_regulation,
        authority=item.authority,
        section_identifier=item.section_number,
        section_heading=item.section_heading,
        page_start=1,
        page_end=1,
        official_source_url=item.official_source_url,
        effective_date=None,
        retrieval_date='2026-09-28T00:00:00.000Z',
        sha256=item.sha256,
        legal_status='unknown',
        text=item.text,
        score=score,
    )


class FixedRetriever:
    def __init__(self, results: list[RagEvidence]) -> None:
        self.results = results

    def status(self) -> RagCorpusStatus:
        return RagCorpusStatus(state='ready', index_schema_version='fixture', last_successful_ingestion_at=None)

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        return self.results


def expand(results: list[RagEvidence]) -> list[RagEvidence]:
    return ProvisionExpansionRetriever(FixedRetriever(results), GRAPH, 'x').search(EXPANSION_QUERY)


def test_indexes_section_2_definitions_by_defined_term() -> None:
    assert GRAPH.definition_index()['small company'].clause == '85'


def test_adds_the_used_definition_and_a_relevant_cross_reference() -> None:
    results = expand([to_evidence(CHUNKS[1], 10)])
    assert [item.chunk_id for item in results] == ['chunk_173', 'chunk_2#def-85', 'chunk_174']
    assert 'holding company or a subsidiary company' in results[1].text
    assert 'subscribed capital' not in results[1].text


def test_never_exceeds_the_budget_and_keeps_half_for_base_results() -> None:
    results = expand(
        [
            to_evidence(CHUNKS[1], 10),
            to_evidence(CHUNKS[3], 9),
            to_evidence(CHUNKS[3], 8, chunk_id='chunk_300b'),
            to_evidence(CHUNKS[3], 7, chunk_id='chunk_300c'),
        ]
    )
    assert len(results) == 4
    assert [item.chunk_id for item in results[:2]] == ['chunk_173', 'chunk_300']


def test_does_not_expand_evidence_from_another_document() -> None:
    assert len(expand([to_evidence(CHUNKS[1], 10, document_id='legal_other')])) == 1


def test_returns_an_empty_result_unchanged() -> None:
    assert expand([]) == []
