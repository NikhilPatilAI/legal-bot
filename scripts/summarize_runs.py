"""Prints the comparison table for every run in a saved pipeline report, so the
numbers in the docs can be regenerated from the file:

  uv run python scripts/summarize_runs.py --report docs/results/dev-4-router-comparison.json \\
    [--baseline index-main]

With --baseline, each run is also compared with that run question by question:
questions only one of them got fully correct, and the exact McNemar p-value.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from legal_bot.evaluation.statistics import exact_mcnemar, wilson
from legal_bot.jsregex import js_round

WITHHELD = 'The drafted answer could not be verified'


def fully_correct(item: dict[str, Any]) -> bool:
    return (
        not item['abstained']
        and item['errorCode'] is None
        and item['acceptableDocumentCited'] is True
        and item['factCoverage'] == 1
    )


def percentile(items: Sequence[float], p: float) -> float:
    if not items:
        return 0
    ordered = sorted(items)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def pct(count: int, n: int) -> str:
    return f'{count}/{n} ({js_round(100 * count / n) if n else 0}%)'


def ci(count: int, n: int) -> str:
    return '-'.join(str(js_round(100 * value)) for value in wilson(count, n))


def summarize(report: dict[str, Any], baseline_label: str | None = None) -> list[str]:
    baseline = next((run for run in report['runs'] if run['label'] == baseline_label), None)
    rows = []
    for run in report['runs']:
        answerable = [item for item in run['cases'] if not item['expectAbstention']]
        refusals = [item for item in run['cases'] if item['expectAbstention']]
        answered = [item for item in answerable if not item['abstained'] and item['errorCode'] is None]
        correct = [item for item in answerable if fully_correct(item)]
        withheld = sum(1 for item in answerable if item['abstained'] and item['answer'].startswith(WITHHELD))
        low_confidence = sum(1 for item in answerable if item.get('lowConfidence'))
        errors = sum(1 for item in answerable if item['errorCode'] is not None)
        declined = sum(1 for item in answerable if item['abstained']) - withheld - low_confidence
        paired = ''
        if baseline and baseline is not run:
            before = {item['id']: fully_correct(item) for item in baseline['cases']}
            gained = sum(1 for item in answerable if fully_correct(item) and not before.get(item['id']))
            lost = sum(1 for item in answerable if not fully_correct(item) and before.get(item['id']))
            paired = f' | vs {baseline["label"]}: +{gained} -{lost}, McNemar p={exact_mcnemar(gained, lost):.3f}'
        latencies = [item['latencyMs'] for item in run['cases']]
        cells = [
            run['label'].ljust(16),
            f'fully correct {pct(len(correct), len(answerable))}',
            f'precision {pct(len(correct), len(answered))} CI {ci(len(correct), len(answered))}%',
            f'declined {declined}',
            f'withheld {withheld}',
            f'sources-only {low_confidence}',
            f'errors {errors}',
            f'refusals {pct(sum(1 for item in refusals if item["abstained"]), len(refusals))}',
            f'p50 {js_round(percentile(latencies, 50))} ms',
            f'p95 {js_round(percentile(latencies, 95))} ms',
        ]
        rows.append(' | '.join(cells) + paired)
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report', required=True)
    parser.add_argument('--baseline')
    values = parser.parse_args(argv)
    report = json.loads(Path(values.report).read_text(encoding='utf-8'))
    print('\n'.join(summarize(report, values.baseline)))


if __name__ == '__main__':
    main()
