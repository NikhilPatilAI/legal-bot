"""Extracts the sections of the bundled sample Acts (LLP, Trade Marks, FEMA,
CGST) into data/eval/unseen-laws.sections.json. The claim verifier was designed
and tuned on the Companies Act only, so benchmark items built from these Acts
measure how it generalises to laws it has never seen.

  uv run python scripts/build_unseen_sections.py [--out path]

The committed file was made with the pdf.js extractor of the TypeScript
version. pypdf extracts slightly different text, so a rebuild here is a new
benchmark, not the frozen one: write it elsewhere with --out and do not compare
its numbers with the frozen results.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Sequence
from pathlib import Path

from legal_bot.evaluation.statute_sections import split_statute_sections
from legal_bot.ingestion.manifest import Manifest
from legal_bot.ingestion.pdf_extractor import LocalPdfExtractor
from legal_bot.jsonable import dumps


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', default='data/sample-pdfs/manifest.json')
    parser.add_argument('--out', required=True)
    values = parser.parse_args(argv)
    manifest_path = Path(values.manifest).resolve()
    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding='utf-8'))
    acts = []
    for entry in manifest.documents:
        path = manifest_path.parent / entry.file
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        document_id = f'legal_{sha256[:24]}'
        extracted = LocalPdfExtractor().extract(document_id, str(path), sha256)
        sections = split_statute_sections([page.text for page in extracted.pages])
        acts.append(
            {
                'act': entry.title,
                'documentId': document_id,
                'sha256': sha256,
                'officialSourceUrl': entry.final_pdf_url or entry.official_landing_url,
                'sections': [vars(section) for section in sections],
            }
        )
        print(f'{entry.title}: {len(sections)} sections')
    Path(values.out).write_text(
        dumps({'schemaVersion': 'legal-bot-unseen-sections-v1', 'acts': acts}, indent=2) + '\n',
        encoding='utf-8',
        newline='\n',
    )


if __name__ == '__main__':
    main()
