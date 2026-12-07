"""Compares search latency with another revision's retriever on the same
questions, interleaved (the order alternates), because timings from separate
runs on a laptop are not comparable. Each revision runs in its own worker
process; the time is measured inside the worker around the search call. Also
checks that both return the same chunks with the same scores. No model calls.

  mkdir -p reports/baseline-src && git archive main legal_bot | tar -x -C reports/baseline-src
  uv run python scripts/benchmark_search.py --baseline reports/baseline-src \\
    --baseline-revision $(git rev-parse main) --index data/index/full-corpus-index.sqlite \\
    --dataset data/eval/full-corpus-dev-3.eval.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from baseline_worker import BaselineProcess

from legal_bot.evaluation.legal_eval_dataset import load_legal_eval_dataset
from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file
from legal_bot.jsonable import dumps
from legal_bot.jsregex import js_round

ROOT = Path(__file__).resolve().parents[1]


def percentile(items: Sequence[float], p: float) -> int:
    ordered = sorted(items)
    return js_round(ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)])


def summary(items: Sequence[float]) -> dict[str, int]:
    return {'p50': percentile(items, 50), 'p95': percentile(items, 95), 'max': js_round(max(items))}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--baseline-revision', required=True)
    parser.add_argument('--index', required=True)
    parser.add_argument('--dataset', default='data/eval/full-corpus-dev-3.eval.json')
    parser.add_argument('--rounds', default='3')
    parser.add_argument('--budget', default='6')
    parser.add_argument('--out')
    values = parser.parse_args(argv)
    git = git_state()
    assert_traceable(values.out, git)

    dataset = load_legal_eval_dataset(values.dataset)
    questions = [item for item in dataset.cases if not item.expect_abstention]
    before = BaselineProcess(values.baseline, 'search', values.index)
    after = BaselineProcess(ROOT, 'search', values.index)
    timings: dict[str, list[float]] = {'before': [], 'after': []}
    identical = 0
    try:
        for round_number in range(int(values.rounds)):
            for index, item in enumerate(questions):
                order: list[tuple[BaselineProcess, str]] = [(before, 'before'), (after, 'after')]
                if not (index + round_number) % 2:
                    order.reverse()
                results: dict[str, Any] = {}
                for worker, name in order:
                    reply = worker.call({'question': item.question, 'budget': int(values.budget)})
                    timings[name].append(reply['ms'])
                    results[name] = reply['results']
                if results['before'] == results['after']:
                    identical += 1
    finally:
        before.close()
        after.close()

    report = {
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'baselineRevision': values.baseline_revision,
        'dataset': {'path': values.dataset, 'sha256': sha256_file(values.dataset)},
        'indexSha256': sha256_file(values.index),
        'config': {'rounds': int(values.rounds), 'resultLimit': int(values.budget)},
        'questions': len(questions),
        'searches': len(timings['after']),
        'identicalResultsAndScores': identical,
        'fasterThanBaseline': sum(
            1 for value, other in zip(timings['after'], timings['before'], strict=True) if value < other
        ),
        'latencyMs': {'baseline': summary(timings['before']), 'current': summary(timings['after'])},
    }
    text = dumps(report, indent=2) + '\n'
    if values.out:
        Path(values.out).write_text(text, encoding='utf-8', newline='\n')
    print(text, end='')


if __name__ == '__main__':
    main()
