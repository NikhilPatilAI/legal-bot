"""Draws a seeded random sample of provisions from a corpus index, as the
starting point for an evaluation set. Questions are then written for the
sampled provisions, so the set is not biased towards provisions the author
already knows the system answers well.

  uv run python scripts/sample_provisions.py --index <path> --seed 20260929 --per-area 12

Sampling frame: pages of primary instruments (titles with Act, Rules,
Regulations or Code, excluding amendment notifications) in each legal area
except case law; usable English text; not an arrangement-of-sections page.
Candidate sentences state a rule ("shall" or "must") with a number, or define a
term ("means"). At most one provision per document.

--exclude takes earlier sample files (comma-separated). Provisions they used
are dropped before one is drawn, so the new sample is disjoint from them.

The random generator is mulberry32, as in the TypeScript version, so a seed
draws the same sample in both.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from legal_bot.evaluation.provision_sampling import SampledProvision, used_provisions
from legal_bot.jsonable import dumps
from legal_bot.jsregex import js_re, nfkc, utf16_length
from legal_bot.retrieval.corpus_index_retriever import text_quality

AREAS = ('companies', 'llp', 'sebi', 'gst', 'trademarks', 'ibbi', 'rbi-fema', 'income-tax')
RULE = js_re(
    r'\b(?:shall|must)\b[^.;]*\b(?:\d+|one|two|three|four|five|six|seven|ten|fifteen|twenty|thirty|forty|'
    r'forty-five|sixty|ninety|hundred|lakh|crore|per cent)\b',
    'iu',
)
DEFINITION = js_re(r'[“"][^”"]{3,60}[”"]\s+means\b', 'u')
MASK = 0xFFFFFFFF


def _imul(left: int, right: int) -> int:
    """``Math.imul``: 32-bit multiplication, as an unsigned result."""
    return (left * right) & MASK


def mulberry32(seed: int) -> Callable[[], float]:
    """Small, seedable, reproducible across machines and languages."""
    state = seed & MASK

    def next_value() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & MASK
        value = state
        value = _imul(value ^ (value >> 15), value | 1)
        value ^= (value + _imul(value ^ (value >> 7), value | 61)) & MASK
        return ((value ^ (value >> 14)) & MASK) / 4_294_967_296

    return next_value


def shuffle[T](items: Sequence[T], random: Callable[[], float]) -> list[T]:
    copy = list(items)
    for index in range(len(copy) - 1, 0, -1):
        other = math.floor(random() * (index + 1))
        copy[index], copy[other] = copy[other], copy[index]
    return copy


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', required=True)
    parser.add_argument('--seed', default='20260929')
    parser.add_argument('--per-area', default='12')
    parser.add_argument('--spares', default='6')
    parser.add_argument('--exclude', default='')
    parser.add_argument('--out', default='reports/sampled-provisions.json')
    values = parser.parse_args(argv)

    excluded = []
    for path in filter(None, values.exclude.split(',')):
        for item in json.loads(Path(path).read_text(encoding='utf-8'))['sample']:
            excluded.append(SampledProvision(item['documentId'], item['page'], item['chunkId'], item['sentence']))
    is_used = used_provisions(excluded)
    per_area = int(values.per_area) + int(values.spares)
    random = mulberry32(int(values.seed))

    database = sqlite3.connect(f'file:{Path(values.index).resolve().as_posix()}?mode=ro', uri=True)
    split = js_re(r'(?<=[.;:])\s+(?=\(?[A-Z0-9“"])', 'u')
    arrangement = js_re(r'arrangement\s+of\s+sections', 'iu')
    sample: list[dict[str, Any]] = []
    for area in AREAS:
        documents = database.execute(
            """SELECT document_id, title FROM corpus_documents
               WHERE legal_category = ?
                 AND (title LIKE '%Act%' OR title LIKE '%Rules%' OR title LIKE '%Regulations%' OR title LIKE '%Code%')
                 AND title NOT LIKE '%mendment%'
               ORDER BY document_id""",
            (area,),
        ).fetchall()
        taken = 0
        for document_id, title in shuffle(documents, random):
            if taken >= per_area:
                break
            candidates = []
            pages = database.execute(
                'SELECT chunk_id, page_start, text FROM corpus_chunks WHERE document_id = ? '
                "AND content_kind = 'page_text' ORDER BY page_start, chunk_id",
                (document_id,),
            ).fetchall()
            for chunk_id, page_start, text in pages:
                if text_quality(text) != 'usable' or arrangement.search(text):
                    continue
                for sentence in split.split(js_re(r'\s+', 'gu').sub(' ', nfkc(text))):
                    clean = sentence.strip()
                    if not 80 <= utf16_length(clean) <= 360:
                        continue
                    if not RULE.search(clean) and not DEFINITION.search(clean):
                        continue
                    if not is_used(SampledProvision(document_id, page_start, chunk_id, clean)):
                        candidates.append({'chunkId': chunk_id, 'page': page_start, 'sentence': clean})
            if not candidates:
                continue
            chosen = candidates[math.floor(random() * len(candidates))]
            sample.append({'area': area, 'documentId': document_id, 'title': title, **chosen})
            taken += 1

    text = dumps({'seed': values.seed, 'sample': sample}, indent=2) + '\n'
    Path(values.out).write_text(text, encoding='utf-8', newline='\n')
    # Counts and a hash only, so a sample can be reserved without anyone reading it.
    counts = ', '.join(f'{area} {sum(1 for item in sample if item["area"] == area)}' for area in AREAS)
    print(f'Sampled {len(sample)} provisions ({counts})')
    print(f'sha256 {hashlib.sha256(text.encode("utf-8")).hexdigest()}')


if __name__ == '__main__':
    main()
