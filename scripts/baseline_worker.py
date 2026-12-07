"""Runs one revision's search or verifier in its own process, for scripts that
compare two revisions on the same inputs (benchmark_search, reverify_answers).

The parent starts one worker per revision with PYTHONPATH set to that
revision's source folder (for example one made with
``git archive <rev> legal_bot | tar -x -C reports/baseline-src``), so each
worker imports its own ``legal_bot``. Requests and replies are JSON lines.
Search timings are measured inside the worker, around the search call only.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WORKER = Path(__file__).resolve()


class BaselineProcess:
    """A worker process importing ``legal_bot`` from ``source`` (a folder that
    contains the ``legal_bot`` package)."""

    def __init__(self, source: str | Path, mode: str, index: str | None = None) -> None:
        environment = {**os.environ, 'PYTHONPATH': str(Path(source).resolve()), 'PYTHONIOENCODING': 'utf-8'}
        arguments = [sys.executable, str(WORKER), mode, *([index] if index else [])]
        self.process = subprocess.Popen(
            arguments, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=environment, text=True, encoding='utf-8'
        )

    def call(self, request: dict[str, Any]) -> Any:
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('The baseline worker stopped')
        return json.loads(line)

    def close(self) -> None:
        if self.process.stdin:
            self.process.stdin.close()
        self.process.wait(timeout=30)


def _serve_search(index: str) -> None:
    from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
    from legal_bot.types import RagQueryInput

    retriever = CorpusIndexRetriever(index, 'benchmark')
    retriever.warm_up()
    for line in sys.stdin:
        request = json.loads(line)
        query = RagQueryInput(question=request['question'], result_limit=request['budget'])
        started = time.perf_counter()
        results = retriever.search(query)
        elapsed = (time.perf_counter() - started) * 1000
        reply = {'ms': elapsed, 'results': [[result.chunk_id, result.score] for result in results]}
        sys.stdout.write(json.dumps(reply, ensure_ascii=False) + '\n')
        sys.stdout.flush()


def _serve_verify() -> None:
    from legal_bot.types import RagEvidence
    from legal_bot.verification.claim_verifier import DeterministicClaimVerifier

    for line in sys.stdin:
        request = json.loads(line)
        evidence = [RagEvidence(**item) for item in request['evidence']]
        report = asyncio.run(DeterministicClaimVerifier().verify(request['answer'], evidence))
        # The service's withhold policy (rag_service.py).
        withheld = report.claim_count > 0 and (
            report.contradicted_claim_count > 0
            or report.unverified_citation_count > 0
            or report.unverified_quotation_count > 0
            or report.supported_claim_rate < 0.5
        )
        claims = [{'text': claim.text, 'status': claim.status, 'reasons': claim.reasons} for claim in report.claims]
        sys.stdout.write(json.dumps({'withheld': withheld, 'claims': claims}, ensure_ascii=False) + '\n')
        sys.stdout.flush()


if __name__ == '__main__':
    if sys.argv[1] == 'search':
        _serve_search(sys.argv[2])
    else:
        _serve_verify()
