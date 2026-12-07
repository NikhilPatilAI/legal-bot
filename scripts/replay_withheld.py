"""Replays the drafts a saved Azure run withheld through this revision's
verifier, with the exact evidence recorded for each, and redraws the
risk-coverage table over several dev reports at once. Answers the run showed
keep their recorded confidence and score. No model calls. Dev only: used to
choose the confidence threshold.

  uv run python scripts/replay_withheld.py --index <full corpus index> \\
    --runs docs/results/dev-3-azure-branch.json:data/eval/full-corpus-dev-3.eval.json,...
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from legal_bot.evaluation.legal_eval_dataset import load_legal_eval_dataset
from legal_bot.evaluation.pipeline_eval import fact_present
from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file
from legal_bot.evaluation.statistics import wilson
from legal_bot.jsonable import dumps
from legal_bot.jsregex import js_number
from legal_bot.rag_service import answer_confidence
from legal_bot.types import RagEvidence
from legal_bot.verification.claim_verifier import DeterministicClaimVerifier


async def replay(values: argparse.Namespace) -> dict[str, Any]:
    git = git_state()
    assert_traceable(values.out, git)
    database = sqlite3.connect(f'file:{Path(values.index).resolve().as_posix()}?mode=ro', uri=True)
    verifier = DeterministicClaimVerifier()
    candidates: list[dict[str, Any]] = []
    answerable = 0
    sources = []
    for pair in values.runs.split(','):
        report_path, dataset_path = pair.split(':', 1)
        sources.append({'report': report_path, 'sha256': sha256_file(report_path), 'dataset': dataset_path})
        report = json.loads(Path(report_path).read_text(encoding='utf-8'))
        cases = {item.id: item for item in load_legal_eval_dataset(dataset_path).cases}
        for item in report['runs'][0]['cases']:
            if item['expectAbstention']:
                continue
            answerable += 1
            if not item['abstained'] and item['errorCode'] is None and item['confidence'] is not None:
                candidates.append(
                    {
                        'id': item['id'],
                        'confidence': item['confidence'],
                        'correct': item['acceptableDocumentCited'] is True and item['factCoverage'] == 1,
                        'replayed': False,
                    }
                )
                continue
            verification = item.get('verification') or {}
            draft = verification.get('draft')
            ids = verification.get('evidenceChunkIds')
            if not draft or not ids:
                continue
            evidence = []
            for chunk_id in ids:
                row = database.execute(
                    'SELECT chunk_id, document_id, title, page_start, page_end, text FROM corpus_chunks '
                    'WHERE chunk_id = ?',
                    (chunk_id,),
                ).fetchone()
                evidence.append(
                    RagEvidence(
                        chunk_id=row[0],
                        document_id=row[1],
                        title=row[2],
                        authority='index',
                        section_identifier=f'Page {row[3]}',
                        section_heading=None,
                        page_start=row[3],
                        page_end=row[4],
                        official_source_url=None,
                        effective_date=None,
                        retrieval_date='replay',
                        sha256='replay',
                        legal_status='unknown',
                        text=row[5],
                        score=1,
                    )
                )
            result = await verifier.verify(draft, evidence)
            withheld = result.claim_count > 0 and (
                result.contradicted_claim_count > 0
                or result.unverified_citation_count > 0
                or result.unverified_quotation_count > 0
                or result.supported_claim_rate < 0.5
            )
            if withheld:
                continue
            test_case = cases[item['id']]
            documents = {entry.document_id for entry in evidence}
            candidates.append(
                {
                    'id': item['id'],
                    'confidence': answer_confidence(draft, result),
                    'correct': any(document in documents for document in test_case.acceptable_documents)
                    and all(fact_present(draft, fact) for fact in test_case.expected_facts),
                    'replayed': True,
                }
            )

    table: list[dict[str, Any]] = []
    for step in range(21):
        threshold = step / 20
        shown = [item for item in candidates if item['confidence'] >= threshold - 1e-9]
        correct = sum(1 for item in shown if item['correct'])
        table.append(
            {
                'threshold': threshold,
                'answered': len(shown),
                'correct': correct,
                'precision': correct / len(shown) if shown else None,
                'coverage': len(shown) / answerable,
                'wilson95': list(wilson(correct, len(shown))),
            }
        )
    target = float(values.target_precision)
    chosen = next((row for row in table if row['answered'] > 0 and (row['precision'] or 0) >= target), None)
    return {
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'indexSha256': sha256_file(values.index),
        'sources': sources,
        'rule': f'lowest threshold with pooled dev precision >= {js_number(target)}',
        'answerable': answerable,
        'verifiedDrafts': len(candidates),
        'replayedDraftsNowPassing': sum(1 for item in candidates if item['replayed']),
        'table': table,
        'chosenThreshold': chosen['threshold'] if chosen else None,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', required=True)
    parser.add_argument('--runs', required=True)
    parser.add_argument('--target-precision', default='0.95')
    parser.add_argument('--out')
    values = parser.parse_args(argv)
    output = asyncio.run(replay(values))
    if values.out:
        Path(values.out).write_text(dumps(output, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(dumps({key: value for key, value in output.items() if key != 'table'}, indent=2))
    for row in output['table']:
        precision = '-' if row['precision'] is None else f'{100 * row["precision"]:.0f}%'
        print(
            f'{row["threshold"]:.2f}  answered {row["answered"]}  correct {row["correct"]}  precision {precision}  '
            f'coverage {100 * row["coverage"]:.0f}%'
        )


if __name__ == '__main__':
    main()
