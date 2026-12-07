"""Embeds, with Azure OpenAI, every candidate page the default retriever returns
for the given questions, and the questions themselves, into the on-disk cache
used by the embedding rerank. Billable. Stops before a batch would take the
measured spend over --max-inr, and keeps under the deployment's
tokens-per-minute quota. Records the tokens Azure reported.

  set -a && . ./.env && set +a
  uv run python scripts/warm_embedding_cache.py --index <full corpus index> \\
    --datasets data/eval/full-corpus-dev-3.eval.json,data/eval/full-corpus-dev-4.eval.json \\
    --max-inr 50 --out docs/results/dev-embedding-spend.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path

from legal_bot.evaluation.legal_eval_dataset import load_legal_eval_dataset
from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file
from legal_bot.generation.azure_openai import create_metered_embedder
from legal_bot.jsonable import dumps
from legal_bot.jsregex import js_round, utf16_length
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.retrieval.reranking import EMBEDDING_CACHE, EmbeddingScorer, FileVectorCache, text_key
from legal_bot.types import RagQueryInput


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', required=True)
    parser.add_argument('--datasets', required=True)
    parser.add_argument('--candidates', default='50')
    parser.add_argument('--cache', default=EMBEDDING_CACHE)
    parser.add_argument('--max-inr', default='50')
    # Same list price as scripts/estimate_embedding_cost.py.
    parser.add_argument('--inr-per-1k-tokens', default='0.0133')
    parser.add_argument('--tokens-per-minute', default='30000')
    parser.add_argument('--batch-size', default='8')
    parser.add_argument('--out')
    values = parser.parse_args(argv)
    endpoint = os.environ.get('AZURE_OPENAI_ENDPOINT')
    deployment = os.environ.get('AZURE_OPENAI_EMBEDDING_DEPLOYMENT')
    version = os.environ.get('AZURE_OPENAI_API_VERSION')
    if not endpoint or not deployment or not version:
        raise SystemExit('Set AZURE_OPENAI_ENDPOINT, _EMBEDDING_DEPLOYMENT and _API_VERSION')
    git = git_state()
    assert_traceable(values.out, git)

    retriever = CorpusIndexRetriever(values.index, 'warm-cache')
    texts: list[str] = []
    for path in values.datasets.split(','):
        for item in load_legal_eval_dataset(path).cases:
            texts.append(item.question)
            query = RagQueryInput(question=item.question, result_limit=int(values.candidates))
            texts.extend(entry.text for entry in retriever.search(query))
    unique = list(dict.fromkeys(texts))
    cache = FileVectorCache(values.cache)
    missing = [text for text in unique if cache.get(text_key(text)) is None]
    print(f'{len(unique)} distinct texts, {len(missing)} not yet embedded')

    batch_size = int(values.batch_size)
    scorer = EmbeddingScorer(create_metered_embedder(endpoint, deployment, version), cache, batch_size=batch_size)
    price = float(values.inr_per_1k_tokens)
    max_inr = float(values.max_inr)
    per_minute = float(values.tokens_per_minute) * 0.9

    def spent() -> float:
        return scorer.tokens * price / 1_000

    window: list[tuple[float, int]] = []
    started = time.monotonic()
    stopped_for_budget = False
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        # Characters / 3 over-estimates tokens for this text, so pacing errs safe.
        expected = math.ceil(sum(utf16_length(text) for text in batch) / 3)
        if spent() + expected * price / 1_000 > max_inr:
            stopped_for_budget = True
            break
        while True:
            now = time.monotonic()
            while window and now - window[0][0] > 60:
                window.pop(0)
            used = sum(tokens for _, tokens in window)
            if used + expected <= per_minute or not window:
                break
            time.sleep(60 - (now - window[0][0]) + 0.25)
        before = scorer.tokens
        scorer.embed_missing(batch)
        window.append((time.monotonic(), scorer.tokens - before))
        if (start // batch_size) % 25 == 0:
            print(
                f'{min(start + batch_size, len(missing))}/{len(missing)} texts, {scorer.tokens} tokens, '
                f'INR {spent():.2f}'
            )

    report = {
        'label': 'measured spend (tokens reported by Azure)',
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'indexSha256': sha256_file(values.index),
        'datasets': values.datasets.split(','),
        'deployment': deployment,
        'candidatesPerQuestion': int(values.candidates),
        'distinctTexts': len(unique),
        'embeddedThisRun': len(missing),
        'tokens': scorer.tokens,
        'priceInrPer1kTokens': price,
        'costInr': js_round(spent() * 100) / 100,
        'maxInr': max_inr,
        'stoppedForBudget': stopped_for_budget,
        'minutes': js_round((time.monotonic() - started) / 60 * 10) / 10,
    }
    text = dumps(report, indent=2) + '\n'
    if values.out:
        Path(values.out).write_text(text, encoding='utf-8', newline='\n')
    print(text, end='')


if __name__ == '__main__':
    main()
