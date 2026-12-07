"""Risk-coverage analysis for selective answering, from one evaluation report.

  uv run python scripts/risk_coverage.py --report docs/results/dev-3-azure-confidence.json

For each confidence threshold it replays the answers the service gave (or
suppressed as low-confidence) and reports coverage (share of answerable
questions answered) and precision (share of answers that are fully correct: an
accepted document cited and every expected fact present). Run it on a report
made with --min-confidence 0 so every verified answer is available.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def candidates_of(answerable: Sequence[dict[str, Any]]) -> list[tuple[float, bool]]:
    """A candidate answer exists when the verifier passed a draft: either it was
    shown, or it was suppressed only because of low confidence."""
    candidates = []
    for item in answerable:
        if item['confidence'] is None or item['errorCode']:
            continue
        if not item['abstained']:
            candidates.append(
                (item['confidence'], item['acceptableDocumentCited'] is True and item['factCoverage'] == 1)
            )
        elif item.get('lowConfidence'):
            # Suppressed answers carry the sources, so the document test uses them.
            candidates.append(
                (
                    item['confidence'],
                    item.get('suppressedDraftDocumentCited') is True and item.get('suppressedDraftFactCoverage') == 1,
                )
            )
    return candidates


def table(report: dict[str, Any], step: float) -> list[str]:
    lines = []
    for run in report['runs']:
        answerable = [item for item in run['cases'] if not item['expectAbstention']]
        candidates = candidates_of(answerable)
        lines.append(f'\n{run["label"]}: {len(answerable)} answerable, {len(candidates)} verified drafts')
        lines.append('threshold  answered  coverage  correct  precision')
        threshold = 0.0
        while threshold <= 1 + 1e-9:
            shown = [correct for confidence, correct in candidates if confidence >= threshold - 1e-9]
            correct = sum(shown)
            coverage = f'{100 * len(shown) / len(answerable):.0f}%'
            precision = f'{100 * correct / len(shown):.0f}%' if shown else '-'
            lines.append(
                ' '.join(
                    [
                        f'{threshold:.2f}'.rjust(9),
                        str(len(shown)).rjust(9),
                        coverage.rjust(9),
                        str(correct).rjust(8),
                        precision.rjust(10),
                    ]
                )
            )
            threshold += step
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report', required=True)
    parser.add_argument('--step', default='0.05')
    values = parser.parse_args(argv)
    report = json.loads(Path(values.report).read_text(encoding='utf-8'))
    print('\n'.join(table(report, float(values.step))))


if __name__ == '__main__':
    main()
