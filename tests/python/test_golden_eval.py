"""The Python evaluation script must reproduce the TypeScript reports exactly.

The golden reports were written by scripts/evaluate-legal-pipeline.ts with the
deterministic composer. Only wall-clock fields (latency, timestamps, warm-up
time and the git revision) may differ.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from legal_bot.ingestion.document_extractor import ExtractedDocument
from legal_bot.ingestion.ingest import ingest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import evaluate_legal_pipeline  # noqa: E402

VOLATILE = {'generatedAt', 'codeRevision', 'workingTreeDirty', 'indexWarmUpMs', 'implementation', 'runs'}


def _stable_run(run: dict[str, Any]) -> dict[str, Any]:
    return {
        **run,
        'metrics': {key: value for key, value in run['metrics'].items() if not key.startswith('latency')},
        'cases': [{key: value for key, value in case.items() if key != 'latencyMs'} for case in run['cases']],
    }


def _load_golden(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(gzip.decompress((ROOT / 'tests/golden' / name).read_bytes()))
    return loaded


def _assert_same_report(actual: dict[str, Any], expected: dict[str, Any], volatile: set[str]) -> None:
    assert {key: value for key, value in actual.items() if key not in volatile} == {
        key: value for key, value in expected.items() if key not in volatile
    }
    assert [_stable_run(run) for run in actual['runs']] == [_stable_run(run) for run in expected['runs']]


class RecordedExtractor:
    """Returns the page text pdf.js extracted from the sample PDFs. The
    TypeScript index was built from this text; pypdf splits some pages
    differently, so an index rebuilt from the PDFs is not the same input."""

    def __init__(self) -> None:
        self.documents = _load_golden('sample-pdfjs-extraction.json.gz')['documents']

    def extract(self, document_id: str, source_path: str, source_sha256: str) -> ExtractedDocument:
        document = ExtractedDocument.model_validate(self.documents[source_sha256])
        assert document.document_id == document_id
        return document


def test_sample_index_report_matches_typescript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Python ingest, chunking, FTS5 index, retrieval, verification and scoring
    together reproduce the TypeScript report on the four sample Acts."""
    monkeypatch.chdir(ROOT)
    expected = _load_golden('eval-sample-corpus.json.gz')
    index = tmp_path / 'sample.sqlite'
    built_at = dt.datetime.fromisoformat(expected['corpus']['builtAt'])
    ingest('data/sample-pdfs/manifest.json', index, extractor=RecordedExtractor(), now=lambda: built_at)
    out = tmp_path / 'report.json'
    arguments = ['--corpus-mode', 'index', '--index', str(index), '--dataset', 'data/eval/sample-corpus.eval.json']
    asyncio.run(evaluate_legal_pipeline.main([*arguments, '--split', 'all', '--out', str(out)]))
    actual = json.loads(out.read_text(encoding='utf-8'))
    # The index file itself differs (its path, and SQLite page layout).
    assert actual['corpus']['builtAt'] == expected['corpus']['builtAt']
    _assert_same_report(actual, expected, VOLATILE | {'corpus'})


def test_companies_act_report_matches_typescript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    out = tmp_path / 'report.json'
    asyncio.run(evaluate_legal_pipeline.main(['--split', 'all', '--out', str(out)]))
    actual = json.loads(out.read_text(encoding='utf-8'))
    _assert_same_report(actual, _load_golden('eval-companies-act.json.gz'), VOLATILE)


def test_verifier_benchmark_matches_typescript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import evaluate_claim_verifier

    monkeypatch.chdir(ROOT)
    out = tmp_path / 'verifier.json'
    asyncio.run(evaluate_claim_verifier.main(['--partitions', 'dev,test,unseen', '--out', str(out)]))
    expected = json.loads(gzip.decompress((ROOT / 'tests/golden/verifier-benchmark.json.gz').read_bytes()))
    actual = json.loads(out.read_text(encoding='utf-8'))
    volatile = {'generatedAt', 'codeRevision', 'workingTreeDirty', 'implementation'}
    assert {key: value for key, value in actual.items() if key not in volatile} == {
        key: value for key, value in expected.items() if key not in volatile
    }
