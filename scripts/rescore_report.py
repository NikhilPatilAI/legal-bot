"""Rescores a saved evaluation report with the current version-family rule,
offline: no system or model is run again. The answers, citations and facts are
the saved ones; only the set of accepted documents is recomputed. Because the
report is read after its results were known, the output is a second look, never
a blind score.

  uv run python scripts/rescore_report.py --report docs/results/heldout-4-final-azure.json \\
    --dataset data/eval/full-corpus-heldout-4.eval.json --index <full corpus index> \\
    --out docs/results/heldout-4-second-look-scorer-fix.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from legal_bot.evaluation.accepted_documents import AcceptedDocuments
from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file
from legal_bot.evaluation.statistics import wilson
from legal_bot.jsonable import dumps


def share(count: int, n: int) -> dict[str, Any]:
    return {'count': count, 'n': n, 'rate': None if n == 0 else count / n, 'wilson95': list(wilson(count, n))}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--index', required=True)
    parser.add_argument('--out')
    values = parser.parse_args(argv)
    git = git_state()
    assert_traceable(values.out, git)

    report = json.loads(Path(values.report).read_text(encoding='utf-8'))
    dataset = json.loads(Path(values.dataset).read_text(encoding='utf-8'))
    by_id = {item['id']: item for item in dataset['cases']}
    accepted = AcceptedDocuments(sqlite3.connect(f'file:{Path(values.index).resolve().as_posix()}?mode=ro', uri=True))

    scored: list[dict[str, Any]] = []
    for item in report['runs'][0]['cases']:
        if item['expectAbstention']:
            continue
        test_case = by_id.get(item['id'])
        if not test_case:
            raise ValueError(f'Case {item["id"]} is not in the dataset')
        locators = (test_case.get('provenance') or {}).get('locators') or []
        if not locators:
            raise ValueError(f'Case {item["id"]} has no sampled-document locator')
        sampled_document = locators[0].split(',')[0]
        widened = set(accepted.accepted(sampled_document, test_case.get('expectedFacts', [])))
        for document_id in test_case.get('acceptableDocuments', []):
            if document_id not in widened:
                raise ValueError(f'{item["id"]}: the new rule drops accepted document {document_id}')
        cites = any(document_id in widened for document_id in item['citedDocuments'])
        answered = not item['abstained'] and item['errorCode'] is None
        low = bool(item.get('lowConfidence'))
        scored.append(
            {
                'id': item['id'],
                'answered': answered,
                'lowConfidence': low,
                'confidence': item['confidence'],
                'strict': answered and item['acceptableDocumentCited'] is True and item['factCoverage'] == 1,
                'rescored': answered and cites and item['factCoverage'] == 1,
                'strictDraft': low
                and item.get('suppressedDraftDocumentCited') is True
                and item.get('suppressedDraftFactCoverage') == 1,
                'rescoredDraft': low and cites and item.get('suppressedDraftFactCoverage') == 1,
            }
        )

    answered_items = [item for item in scored if item['answered']]
    low_items = [item for item in scored if item['lowConfidence']]

    def count(items: Sequence[dict[str, Any]], key: str) -> int:
        return sum(1 for item in items if item[key])

    # Precision if the confidence threshold had been 0: every verified draft shown.
    drafts = [item for item in scored if item['answered'] or item['lowConfidence']]

    def at_zero(key: str) -> int:
        draft_key = 'strictDraft' if key == 'strict' else 'rescoredDraft'
        return sum(1 for item in drafts if (item[key] if item['answered'] else item[draft_key]))

    output = {
        'label': 'second look, scorer fix',
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'method': (
            'Offline rescoring of a saved report. Answers, citations and fact checks are unchanged; accepted '
            'documents are recomputed with legal_bot/retrieval/version_family.py (every version of the sampled '
            'instrument whose text states all the facts). The new rule only adds accepted documents; the script '
            'fails if it would drop one.'
        ),
        'source': {'report': values.report, 'sha256': sha256_file(values.report)},
        'dataset': {'path': values.dataset, 'sha256': sha256_file(values.dataset)},
        'indexSha256': sha256_file(values.index),
        'thresholdUsedInRun': report.get('minimumConfidence'),
        'answerable': len(scored),
        'answered': len(answered_items),
        'precision': {
            'strictBlind': share(count(answered_items, 'strict'), len(answered_items)),
            'secondLookScorerFix': share(count(answered_items, 'rescored'), len(answered_items)),
        },
        'fullyCorrectOverAllAnswerable': {
            'strictBlind': share(count(answered_items, 'strict'), len(scored)),
            'secondLookScorerFix': share(count(answered_items, 'rescored'), len(scored)),
        },
        'sourcesOnlyDraftsFullyCorrect': {
            'strictBlind': share(count(low_items, 'strictDraft'), len(low_items)),
            'secondLookScorerFix': share(count(low_items, 'rescoredDraft'), len(low_items)),
        },
        'replayAtThresholdZero': {
            'strictBlind': share(at_zero('strict'), len(drafts)),
            'secondLookScorerFix': share(at_zero('rescored'), len(drafts)),
        },
        'changedCases': [
            {
                'id': item['id'],
                'shown': item['answered'],
                'confidence': item['confidence'],
                'strict': item['strict'] if item['answered'] else item['strictDraft'],
                'rescored': item['rescored'] if item['answered'] else item['rescoredDraft'],
            }
            for item in scored
            if item['strict'] != item['rescored'] or item['strictDraft'] != item['rescoredDraft']
        ],
    }
    if values.out:
        Path(values.out).write_text(dumps(output, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(dumps({**output, 'changedCases': len(output['changedCases'])}, indent=2))


if __name__ == '__main__':
    main()
