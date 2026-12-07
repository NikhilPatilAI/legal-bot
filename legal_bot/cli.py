"""Command-line entry point: ``legal-bot serve | ingest | ask``.

  legal-bot serve                                     # the HTTP API and web page
  legal-bot ingest                                    # index the bundled sample Acts
  legal-bot ingest --manifest path/to/manifest.json --index data/index/legal-bot.sqlite
  legal-bot ask "How many designated partners must an LLP have?" --retriever index
  legal-bot ask "What does section 188 cover?"        # Companies Act sections

``ask`` uses the same configuration and pipeline as the server. See
docs/DATA.md for the manifest format.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

from legal_bot.jsonable import dumps


def _ingest(values: argparse.Namespace) -> int:
    from legal_bot.ingestion.ingest import ingest

    started = time.perf_counter()
    report = ingest(
        values.manifest,
        values.index,
        allow_unofficial=values.allow_unofficial,
        on_progress=lambda file, outcome: print(f'{outcome:<8} {file}'),
    )
    report_path = Path(values.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(
        f'\nIndexed {report.indexed}, already present {report.already_indexed}, failed {len(report.failures)}'
        f' ({report.ocr_required} need OCR). Index: {report.total_documents} documents, {report.total_chunks} chunks,'
        f' built in {time.perf_counter() - started:.1f} s.'
    )
    for failure in report.failures:
        print(f'  failed: {failure["file"]}: {failure["error"]}', file=sys.stderr)
    return 1 if report.failures else 0


def _ask(values: argparse.Namespace) -> int:
    from legal_bot.config import load_config
    from legal_bot.service_factory import create_rag_service
    from legal_bot.types import RagQueryInput

    question = ' '.join(values.question).strip()
    if not question:
        print('Usage: legal-bot ask "your question" [--retriever sections|index] [--as-of YYYY-MM-DD]', file=sys.stderr)
        return 2
    environment = dict(os.environ)
    if values.retriever:
        environment['RETRIEVER'] = values.retriever
    service = create_rag_service(load_config(environment))
    result = asyncio.run(
        service.query(RagQueryInput(question=question, result_limit=6, as_of_date=values.as_of), str(uuid.uuid4()))
    )
    if values.json:
        print(dumps(result, indent=2))
        return 0
    print(f'\n{"[declined] " if result.abstained else ""}{result.answer}\n')
    for index, citation in enumerate(result.citations, start=1):
        source = f'  {citation.official_source_url}' if citation.official_source_url else ''
        print(f'  [{index}] {citation.title}, {citation.section_identifier}{source}')
    for warning in result.warnings:
        print(f'  note: {warning}')
    return 0


def _serve(_: argparse.Namespace) -> int:
    from legal_bot.server import main as serve

    serve()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='legal-bot', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest='command', required=True)

    serve = commands.add_parser('serve', help='run the HTTP API')
    serve.set_defaults(run=_serve)

    ingest = commands.add_parser('ingest', help='build or update the search index from a folder of PDFs')
    ingest.add_argument('--manifest', default='data/sample-pdfs/manifest.json')
    ingest.add_argument('--index', default='data/index/legal-bot.sqlite')
    ingest.add_argument('--report', default='reports/ingest-report.json')
    ingest.add_argument('--allow-unofficial', action='store_true')
    ingest.set_defaults(run=_ingest)

    ask = commands.add_parser('ask', help='answer one question with the server pipeline')
    ask.add_argument('question', nargs='*')
    ask.add_argument('--retriever', choices=['sections', 'index'])
    ask.add_argument('--as-of')
    ask.add_argument('--json', action='store_true')
    ask.set_defaults(run=_ask)

    values = parser.parse_args(argv)
    # Statute text has dashes and quotes the Windows console code page cannot show.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    code: int = values.run(values)
    return code


if __name__ == '__main__':
    sys.exit(main())
