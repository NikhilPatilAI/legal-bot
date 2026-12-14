"""Compares pypdf page text with the page text recorded from pdf.js, which
built every published index, on the bundled sample PDFs.

It measures plain pypdf output and the extractor's page_text(), which adds a
space where the baseline shifts inside a line (raised footnote markers). For
each it counts glued tokens (a letter or bracket followed by digits and then a
letter, or a lowercase letter or bracket followed by two or more digits) and
the word-sequence similarity to the pdf.js text of the same page.

  uv run python scripts/compare_pdf_text.py --out docs/results/pdf-text-baseline-spacing.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import gzip
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import pypdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file  # noqa: E402
from legal_bot.ingestion import pdf_extractor  # noqa: E402
from legal_bot.ingestion.pdf_extractor import normalize_extracted_text, page_text  # noqa: E402
from legal_bot.jsonable import dumps  # noqa: E402

GOLDEN = ROOT / 'tests/golden/sample-pdfjs-extraction.json.gz'
SAMPLE_PDFS = ROOT / 'data/sample-pdfs'
GLUED = re.compile(r'[A-Za-z\]\)][0-9]+[A-Za-z]|[a-z\]][0-9]{2,}\b')


def similarity(text: str, reference: str) -> float:
    return difflib.SequenceMatcher(None, text.split(), reference.split(), autojunk=False).ratio()


def summary(ratios: list[float], glued: int, identical: int) -> dict[str, Any]:
    return {
        'gluedTokens': glued,
        'pagesIdenticalToPdfjs': identical,
        'wordSimilarityMedian': round(statistics.median(ratios), 4),
        'wordSimilarityMean': round(statistics.mean(ratios), 4),
        'wordSimilarityMin': round(min(ratios), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    values = parser.parse_args()
    git = git_state()
    assert_traceable(values.out, git)

    with gzip.open(GOLDEN, 'rt', encoding='utf-8') as handle:
        golden = json.load(handle)
    pdfs = {hashlib.sha256(path.read_bytes()).hexdigest(): path for path in sorted(SAMPLE_PDFS.glob('*.pdf'))}
    plain_ratios: list[float] = []
    spaced_ratios: list[float] = []
    counts = {'plain': 0, 'spaced': 0, 'pdfjs': 0, 'plainIdentical': 0, 'spacedIdentical': 0}
    pages = {'closer': 0, 'same': 0, 'further': 0}
    documents = []
    for sha, document in golden['documents'].items():
        path = pdfs[sha]
        reader = pypdf.PdfReader(path)
        documents.append({'file': path.name, 'sha256': sha, 'pages': len(reader.pages)})
        for page, recorded in zip(reader.pages, document['pages'], strict=True):
            reference = recorded['text']
            plain = normalize_extracted_text(page.extract_text())
            spaced = normalize_extracted_text(page_text(page))
            plain_ratio, spaced_ratio = similarity(plain, reference), similarity(spaced, reference)
            plain_ratios.append(plain_ratio)
            spaced_ratios.append(spaced_ratio)
            counts['plain'] += len(GLUED.findall(plain))
            counts['spaced'] += len(GLUED.findall(spaced))
            counts['pdfjs'] += len(GLUED.findall(reference))
            counts['plainIdentical'] += plain == reference
            counts['spacedIdentical'] += spaced == reference
            key = 'closer' if spaced_ratio > plain_ratio else 'further' if spaced_ratio < plain_ratio else 'same'
            pages[key] += 1

    record = {
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'evidenceClass': 'local comparison of pypdf page text with page text recorded from pdf.js',
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'config': {
            'pypdfVersion': pypdf.__version__,
            'minBaselineShiftPt': pdf_extractor.MIN_BASELINE_SHIFT,
            'maxBaselineShiftRatio': pdf_extractor.MAX_BASELINE_SHIFT_RATIO,
            'gluedTokenPattern': GLUED.pattern,
            'similarity': 'difflib.SequenceMatcher ratio over whitespace-split words, autojunk off',
            'textNormalisation': 'normalize_extracted_text on both pypdf variants; pdf.js text as recorded',
        },
        'reference': {'path': str(GOLDEN.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha256_file(GOLDEN)},
        'documents': documents,
        'pageCount': len(plain_ratios),
        'pypdfPlain': summary(plain_ratios, counts['plain'], counts['plainIdentical']),
        'pypdfBaselineSpaced': summary(spaced_ratios, counts['spaced'], counts['spacedIdentical']),
        'pdfjsGluedTokens': counts['pdfjs'],
        'pagesComparedWithPlain': pages,
    }
    out = Path(values.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(record, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(
        json.dumps({k: record[k] for k in ('pageCount', 'pypdfPlain', 'pypdfBaselineSpaced', 'pagesComparedWithPlain')})
    )


if __name__ == '__main__':
    main()
