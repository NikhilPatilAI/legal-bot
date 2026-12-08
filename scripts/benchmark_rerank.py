"""Retrieval-only comparison of BM25 (the default router and filters) with BM25
followed by a reranker over the top candidates. For each answerable dev
question: is an accepted document at rank 1, and within the top k, and how long
did the search take. Both run in one process, order alternating. The
cross-encoder runs locally (no cost); --scorer embeddings uses Azure (billable,
cached on disk).

  uv run python scripts/benchmark_rerank.py --index <full corpus index> \\
    --datasets data/eval/full-corpus-dev-3.eval.json,data/eval/full-corpus-dev-4.eval.json \\
    --out docs/results/dev-rerank-retrieval.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from legal_bot.evaluation.legal_eval_dataset import load_legal_eval_dataset
from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file
from legal_bot.evaluation.statistics import wilson
from legal_bot.jsonable import dumps
from legal_bot.jsregex import js_round
from legal_bot.rag_service import RagRetriever
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.retrieval.reranking import CrossEncoderScorer, RerankingRetriever, create_azure_embedding_scorer
from legal_bot.types import RagQueryInput


def percentile(items: Sequence[float], p: float) -> int:
    if not items:
        return 0
    ordered = sorted(items)
    return js_round(ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', required=True)
    parser.add_argument('--datasets', required=True)
    parser.add_argument('--index-built-at', default='2026-09-02T11:52:00.000Z')
    parser.add_argument('--top', default='5')
    parser.add_argument('--candidates', default='50')
    # cross-encoder (local MiniLM) or embeddings (Azure, cached on disk).
    parser.add_argument('--scorer', default='cross-encoder', choices=['cross-encoder', 'embeddings'])
    parser.add_argument('--out')
    values = parser.parse_args(argv)
    git = git_state()
    assert_traceable(values.out, git)

    top = int(values.top)
    bm25 = CorpusIndexRetriever(values.index, values.index_built_at)
    bm25.warm_up()
    embeddings = create_azure_embedding_scorer() if values.scorer == 'embeddings' else None
    reranked = RerankingRetriever(
        bm25,
        embeddings or CrossEncoderScorer(),
        candidates=int(values.candidates),
        # Whole pages for embeddings: the model reads up to 8,191 tokens.
        **({'window_characters': 10_000} if embeddings else {}),
    )
    arms: list[tuple[str, RagRetriever]] = [('bm25', bm25), ('bm25+rerank', reranked)]
    model = (
        f'{os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")} (1024 dimensions, cached)'
        if embeddings
        else 'Xenova/ms-marco-MiniLM-L-6-v2 (int8)'
    )
    report: dict[str, Any] = {
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'indexSha256': sha256_file(values.index),
        'config': {'top': top, 'candidates': int(values.candidates), 'model': model},
        'datasets': {},
    }
    for path in values.datasets.split(','):
        questions = [item for item in load_legal_eval_dataset(path).cases if not item.expect_abstention]
        tallies: dict[str, dict[str, Any]] = {name: {'at1': 0, 'atK': 0, 'latency': []} for name, _ in arms}
        for index, item in enumerate(questions):
            order = arms if index % 2 else list(reversed(arms))
            for name, retriever in order:
                started = time.perf_counter()
                evidence = retriever.search(RagQueryInput(question=item.question, result_limit=top))
                tally = tallies[name]
                tally['latency'].append((time.perf_counter() - started) * 1000)
                accepted = set(item.acceptable_documents)
                if evidence and evidence[0].document_id in accepted:
                    tally['at1'] += 1
                if any(entry.document_id in accepted for entry in evidence):
                    tally['atK'] += 1
        report['datasets'][path] = {
            'sha256': sha256_file(path),
            'questions': len(questions),
            'arms': {
                name: {
                    'rightDocumentAt1': {
                        'count': tally['at1'],
                        'wilson95': list(wilson(tally['at1'], len(questions))),
                    },
                    f'rightDocumentAt{top}': {
                        'count': tally['atK'],
                        'wilson95': list(wilson(tally['atK'], len(questions))),
                    },
                    'searchLatencyMs': {
                        'p50': percentile(tally['latency'], 50),
                        'p95': percentile(tally['latency'], 95),
                    },
                }
                for name, tally in tallies.items()
            },
        }
    report['embeddingTokensBilled'] = embeddings.tokens if embeddings else None
    if values.out:
        Path(values.out).write_text(dumps(report, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(dumps(report['datasets'], indent=2))


if __name__ == '__main__':
    main()
