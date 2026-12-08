"""Re-verifies the answers a saved Azure run showed, with this revision's
verifier and with another revision's, against the pages each answer cited. It
measures how often a verifier change would withhold real model answers (false
rejection on real output). No model calls. Dev reports only.

  mkdir -p reports/baseline-src && git archive main legal_bot | tar -x -C reports/baseline-src
  uv run python scripts/reverify_answers.py --report docs/results/dev-3-azure-confidence.json \\
    --index <full corpus index> --baseline reports/baseline-src --baseline-revision $(git rev-parse main)
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from baseline_worker import BaselineProcess

from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file
from legal_bot.jsonable import dumps
from legal_bot.types import RagEvidence

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report', required=True)
    parser.add_argument('--index', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--baseline-revision', required=True)
    parser.add_argument('--out')
    values = parser.parse_args(argv)
    git = git_state()
    assert_traceable(values.out, git)

    database = sqlite3.connect(f'file:{Path(values.index).resolve().as_posix()}?mode=ro', uri=True)
    report = json.loads(Path(values.report).read_text(encoding='utf-8'))
    baseline = BaselineProcess(values.baseline, 'verify')
    current = BaselineProcess(ROOT, 'verify')
    answers = 0
    baseline_withheld = 0
    current_withheld = 0
    newly_withheld: list[dict[str, Any]] = []
    try:
        for item in report['runs'][0]['cases']:
            if item['abstained'] or item['errorCode'] or item['expectAbstention']:
                continue
            # The evidence is rebuilt from the cited documents and pages; the
            # original order and any uncited passages are not recorded, so this
            # is approximate.
            pages = list(dict.fromkeys(int(section.replace('PAGE ', '')) for section in item['retrievedSections']))
            evidence = []
            for document_id in item['citedDocuments']:
                for page in pages:
                    rows = database.execute(
                        'SELECT chunk_id, document_id, title, page_start, page_end, text FROM corpus_chunks '
                        'WHERE document_id = ? AND page_start = ?',
                        (document_id, page),
                    ).fetchall()
                    for chunk_id, row_document, title, page_start, page_end, text in rows:
                        evidence.append(
                            RagEvidence(
                                chunk_id=chunk_id,
                                document_id=row_document,
                                title=title,
                                authority='index',
                                section_identifier=f'Page {page_start}',
                                section_heading=None,
                                page_start=page_start,
                                page_end=page_end,
                                official_source_url=None,
                                effective_date=None,
                                retrieval_date='reverify',
                                sha256='reverify',
                                legal_status='unknown',
                                text=text,
                                score=1,
                            )
                        )
            if not evidence:
                continue
            answers += 1
            request = {'answer': item['answer'], 'evidence': [dataclasses.asdict(entry) for entry in evidence]}
            before = baseline.call(request)
            after = current.call(request)
            baseline_withheld += int(before['withheld'])
            current_withheld += int(after['withheld'])
            if after['withheld'] and not before['withheld']:
                newly_withheld.append(
                    {
                        'id': item['id'],
                        'claims': [
                            {'claim': claim['text'], 'reasons': claim['reasons']}
                            for claim in after['claims']
                            if claim['status'] != 'supported'
                        ],
                    }
                )
    finally:
        baseline.close()
        current.close()

    output = {
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'baselineRevision': values.baseline_revision,
        'source': {'report': values.report, 'sha256': sha256_file(values.report)},
        'indexSha256': sha256_file(values.index),
        'note': (
            'Answers the run showed, re-verified against the pages they cited. Evidence is rebuilt from citations, '
            'so both verifiers see the same approximate evidence; the baseline count includes withholds caused by '
            'that approximation.'
        ),
        'answers': answers,
        'withheldByBaseline': baseline_withheld,
        'withheldByCurrent': current_withheld,
        'newlyWithheld': newly_withheld,
    }
    if values.out:
        Path(values.out).write_text(dumps(output, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(dumps({**output, 'newlyWithheld': [item['id'] for item in newly_withheld]}, indent=2))


if __name__ == '__main__':
    main()
