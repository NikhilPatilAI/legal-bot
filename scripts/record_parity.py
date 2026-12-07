"""Records the evidence that the Python code reproduces the outputs of the
first implementation, written in TypeScript.

The golden files hold outputs recorded from the TypeScript code in src/, which
is the same at f3db331 as on main (tests/golden; the full-index ones in
reports/ are local only, as the full index is private). The sample-index
report is reproduced from recorded pdf.js page text, since pypdf extracts some
pages differently. This script runs the golden tests from a committed
tree and writes what was compared, the sha256 of every golden file, dataset
and index, and each test's outcome.

  uv run python scripts/record_parity.py --out docs/results/python-port-parity.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import platform
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file  # noqa: E402
from legal_bot.jsonable import dumps  # noqa: E402

TESTS = [
    'tests/python/test_golden_eval.py',
    'tests/python/test_golden_search.py',
    'tests/python/test_golden_service.py',
    'tests/python/test_golden_retrieval.py',
    'tests/python/test_golden_verifier_text.py',
]
DATASETS = [
    'data/eval/sample-corpus.eval.json',
    'data/eval/companies-act-2013.eval.json',
    'data/eval/full-corpus.eval.json',
    'data/eval/full-corpus-dev-3.eval.json',
    'data/eval/full-corpus-dev-4.eval.json',
    'data/eval/unseen-laws.sections.json',
    'data/eval/claim-verifier-paraphrases.json',
    'data/eval/claim-verifier-paraphrases-unseen.json',
    'data/sections/companies-act-2013.sections.json',
    'data/history/companies-act-2013.history.json',
    'data/sample-pdfs/manifest.json',
]
INDEXES = ['data/index/legal-bot.sqlite', 'data/index/full-corpus-index.sqlite']


def item_count(data: Any) -> int | None:
    """Recorded outputs in a golden file: list entries, or report cases."""
    if isinstance(data, list):
        return len(data)
    if isinstance(data, dict) and 'runs' in data:
        return sum(len(run['cases']) for run in data['runs'])
    if isinstance(data, dict) and 'documents' in data:
        return len(data['documents'])
    return None


def golden_files() -> list[dict[str, Any]]:
    paths = sorted((ROOT / 'tests/golden').glob('*.json.gz')) + sorted((ROOT / 'reports').glob('golden-*.json'))
    found = []
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)
        found.append(
            {
                'path': path.relative_to(ROOT).as_posix(),
                'sha256': sha256_file(path),
                'recordedOutputs': item_count(data),
            }
        )
    return found


def file_hashes(paths: list[str]) -> list[dict[str, Any]]:
    return [
        {'path': path, 'sha256': sha256_file(ROOT / path)}
        if (ROOT / path).exists()
        else {'path': path, 'present': False}
        for path in paths
    ]


def run_tests() -> tuple[int, list[dict[str, Any]]]:
    with tempfile.TemporaryDirectory() as folder:
        junit = Path(folder) / 'junit.xml'
        command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--junitxml={junit}', *TESTS]
        code = subprocess.call(command, cwd=ROOT)
        tree = ElementTree.parse(junit)
    tests = []
    for case in tree.iter('testcase'):
        skipped = case.find('skipped')
        failed = case.find('failure') is not None or case.find('error') is not None
        entry: dict[str, Any] = {
            'test': f'{case.get("classname")}::{case.get("name")}',
            'outcome': 'failed' if failed else 'skipped' if skipped is not None else 'passed',
            'seconds': round(float(case.get('time') or 0), 1),
        }
        if skipped is not None:
            entry['reason'] = skipped.get('message')
        tests.append(entry)
    return code, tests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    values = parser.parse_args(argv)
    git = git_state()
    assert_traceable(values.out, git)
    started = dt.datetime.now(dt.UTC)
    code, tests = run_tests()
    outcomes = [test['outcome'] for test in tests]
    record = {
        'generatedAt': started.isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'evidenceClass': 'Python outputs compared for equality with outputs recorded from the TypeScript '
        'implementation; wall-clock fields (latency, timestamps, revision) are excluded from the comparison',
        'goldenSource': 'recorded from the TypeScript implementation; src/ is identical at f3db331 and on main',
        'python': platform.python_version(),
        'command': ['pytest', *TESTS],
        'pytestExitCode': code,
        'summary': {outcome: outcomes.count(outcome) for outcome in ('passed', 'failed', 'skipped')},
        'goldens': golden_files(),
        'datasets': file_hashes(DATASETS),
        'indexes': file_hashes(INDEXES),
        'tests': tests,
    }
    out = Path(values.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(record, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(record['summary']))
    return 0 if code == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
