"""Re-runs the current claim verifier on drafts that an evaluation run withheld,
against the same evidence, without calling the model again. Used for error
analysis on development sets only.

  uv run python scripts/reverify_withheld.py --report reports/dev.json --index <index>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from legal_bot.jsregex import js_slice
from legal_bot.types import RagEvidence
from legal_bot.verification.claim_verifier import DeterministicClaimVerifier

BLOCKING = ('contradicted', 'unverified_citation', 'unverified_quotation')


async def run(report_path: str, index: str) -> None:
    report = json.loads(Path(report_path).read_text(encoding='utf-8'))
    database = sqlite3.connect(f'file:{Path(index).resolve().as_posix()}?mode=ro', uri=True)
    verifier = DeterministicClaimVerifier()
    passing = 0
    total = 0
    for run_report in report['runs']:
        for item in run_report['cases']:
            verification = item.get('verification') or {}
            draft = verification.get('draft')
            if not draft:
                continue
            total += 1
            evidence = []
            for chunk_id in verification.get('evidenceChunkIds') or []:
                row = database.execute(
                    'SELECT chunk_id, document_id, title, authority, page_start, page_end, text, source_sha256 '
                    'FROM corpus_chunks WHERE chunk_id = ?',
                    (chunk_id,),
                ).fetchone()
                evidence.append(
                    RagEvidence(
                        chunk_id=row[0],
                        document_id=row[1],
                        title=row[2],
                        authority=row[3],
                        section_identifier=f'Page {row[4]}',
                        section_heading=None,
                        page_start=row[4],
                        page_end=row[5],
                        official_source_url=None,
                        effective_date=None,
                        retrieval_date='2026-09-02T11:52:00.000Z',
                        sha256=row[7],
                        legal_status='unknown',
                        text=row[6],
                        score=1,
                    )
                )
            result = await verifier.verify(draft, evidence)
            blocking = [claim for claim in result.claims if claim.status in BLOCKING]
            passes = not blocking and result.supported_claim_count >= result.claim_count * 0.5
            passing += int(passes)
            print(f'{"PASS" if passes else "HOLD"} {item["id"]} ({result.supported_claim_count}/{result.claim_count})')
            for claim in result.claims:
                if claim.status != 'supported':
                    print(f'   {claim.status} {",".join(claim.reasons)} | {js_slice(claim.text, 150)}')
    print(f'\n{passing}/{total} withheld drafts would now pass.')


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report', required=True)
    parser.add_argument('--index', required=True)
    values = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    asyncio.run(run(values.report, values.index))


if __name__ == '__main__':
    main()
