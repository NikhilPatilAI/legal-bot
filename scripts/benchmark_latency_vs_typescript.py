"""Compares answer latency of the Python code with the TypeScript code it
replaced, on the same questions, index and machine. No model calls: both run
the deterministic extract composer.

Timings from separate runs on a laptop drift, so the two implementations
alternate: each round runs every dataset once per implementation, and the
order flips every round. Each case is timed inside the service by the
evaluation script of its own implementation (one service.query call). The
script also checks that both give the same answer and citations for every case.

The TypeScript code needs a checkout of its last commit and its dependencies:

  git worktree add --detach reports/ts-src d2aaf67^
  (link or install node_modules in reports/ts-src)
  uv run python scripts/benchmark_latency_vs_typescript.py --ts-src reports/ts-src \\
    --index data/index/full-corpus-index.sqlite --index-built-at 2026-09-02T11:52:00.000Z \\
    --dataset data/eval/full-corpus-dev-3.eval.json --dataset data/eval/full-corpus-dev-4.eval.json \\
    --out docs/results/python-vs-typescript-latency.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file  # noqa: E402
from legal_bot.jsonable import dumps  # noqa: E402

IMPLEMENTATIONS = ('typescript', 'python')


def percentile(items: Sequence[float], p: float) -> float:
    ordered = sorted(items)
    return round(ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)], 1)


def summary(items: Sequence[float]) -> dict[str, float | int]:
    return {
        'cases': len(items),
        'p50': percentile(items, 50),
        'p95': percentile(items, 95),
        'max': round(max(items), 1),
        'mean': round(statistics.mean(items), 1),
    }


def run(implementation: str, ts_src: Path, dataset: Path, values: argparse.Namespace, out: Path) -> dict[str, Any]:
    common = [
        '--corpus-mode',
        'index',
        '--index',
        str(Path(values.index).resolve()),
        '--index-built-at',
        values.index_built_at,
        '--dataset',
        str(dataset.resolve()),
        '--split',
        'all',
        '--out',
        str(out.resolve()),
    ]
    if implementation == 'python':
        command = [sys.executable, str(ROOT / 'scripts/evaluate_legal_pipeline.py'), *common]
        cwd = ROOT
    else:
        npx = shutil.which('npx') or 'npx'
        command = [npx, 'tsx', 'scripts/evaluate-legal-pipeline.ts', *common]
        cwd = ts_src
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding='utf-8', check=False)
    if completed.returncode != 0:
        raise RuntimeError(f'{implementation} run on {dataset.name} failed:\n{completed.stderr[-2000:]}')
    data: dict[str, Any] = json.loads(out.read_text(encoding='utf-8'))
    return data


def git_head(path: Path) -> str:
    return subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=path, capture_output=True, text=True, check=True
    ).stdout.strip()


def tool_version(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ts-src', required=True)
    parser.add_argument('--index', required=True)
    parser.add_argument('--index-built-at', required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--runs-dir', default='reports/latency-runs')
    parser.add_argument('--out', required=True)
    values = parser.parse_args()
    git = git_state()
    assert_traceable(values.out, git)
    ts_src = Path(values.ts_src).resolve()
    if not (ts_src / 'src/rag/rag-service.ts').is_file():
        raise SystemExit(f'No TypeScript checkout at {ts_src}')
    runs_dir = Path(values.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    datasets = [Path(path) for path in values.dataset]

    latencies: dict[str, dict[str, list[float]]] = {name: {} for name in IMPLEMENTATIONS}
    answers: dict[str, dict[str, list[tuple[str, list[str], bool]]]] = {name: {} for name in IMPLEMENTATIONS}
    warmups: dict[str, list[float]] = {name: [] for name in IMPLEMENTATIONS}
    order_log = []
    for round_number in range(1, values.rounds + 1):
        order = IMPLEMENTATIONS if round_number % 2 else tuple(reversed(IMPLEMENTATIONS))
        for implementation in order:
            for dataset in datasets:
                out = runs_dir / f'{implementation}-{dataset.stem}-round{round_number}.json'
                data = run(implementation, ts_src, dataset, values, out)
                order_log.append(f'round {round_number}: {implementation} {dataset.name}')
                print(order_log[-1], flush=True)
                warmups[implementation].append(data['indexWarmUpMs'])
                for case in data['runs'][0]['cases']:
                    key = f'{dataset.stem}:{case["id"]}'
                    latencies[implementation].setdefault(key, []).append(case['latencyMs'])
                    answers[implementation].setdefault(key, []).append(
                        (case['answer'], case['citedSections'], case['abstained'])
                    )

    keys = sorted(latencies['python'])
    if keys != sorted(latencies['typescript']):
        raise RuntimeError('The two implementations ran different cases')
    same_output = sum(
        len({json.dumps(item) for item in answers['python'][key] + answers['typescript'][key]}) == 1 for key in keys
    )
    # Per case: median over rounds, then the ratio Python / TypeScript.
    ratios = [
        statistics.median(latencies['python'][key]) / statistics.median(latencies['typescript'][key]) for key in keys
    ]
    per_dataset = {}
    for dataset in datasets:
        prefix = f'{dataset.stem}:'
        per_dataset[dataset.name] = {
            name: summary([value for key in keys if key.startswith(prefix) for value in latencies[name][key]])
            for name in IMPLEMENTATIONS
        }
    record = {
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'evidenceClass': 'local latency comparison, Python vs TypeScript, deterministic extract composer, no model calls',
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'typescriptRevision': git_head(ts_src),
        'config': {
            'rounds': values.rounds,
            'order': 'alternating; round 1 TypeScript first, round 2 Python first, and so on',
            'composer': 'deterministic_extract',
            'verification': 'deterministic',
            'split': 'all',
            'resultLimit': 6,
            'answerTimeoutMs': 60000,
            'timedRegion': 'one service.query call per case, timed inside each implementation',
        },
        'environment': {
            'python': platform.python_version(),
            'node': tool_version(['node', '--version']),
            'platform': platform.platform(),
            'processor': platform.processor(),
            'cpuCount': os.cpu_count(),
        },
        'index': {'path': values.index, 'sha256': sha256_file(values.index), 'builtAt': values.index_built_at},
        'datasets': [{'path': str(path).replace('\\', '/'), 'sha256': sha256_file(path)} for path in datasets],
        'runOrder': order_log,
        'distinctCases': len(keys),
        'casesWithIdenticalAnswerAndCitationsInEveryRun': same_output,
        'latencyMs': {
            name: summary([value for key in keys for value in latencies[name][key]]) for name in IMPLEMENTATIONS
        },
        'latencyMsByDataset': per_dataset,
        'indexWarmUpMs': {name: summary(warmups[name]) for name in IMPLEMENTATIONS},
        'perCaseRatioPythonOverTypescript': {
            'cases': len(ratios),
            'median': round(statistics.median(ratios), 2),
            'p10': percentile(ratios, 10),
            'p90': percentile(ratios, 90),
            'casesWherePythonFaster': sum(ratio < 1 for ratio in ratios),
        },
    }
    out = Path(values.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(record, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: record[k] for k in ('latencyMs', 'perCaseRatioPythonOverTypescript')}))


if __name__ == '__main__':
    main()
