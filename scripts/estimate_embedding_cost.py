"""Cost estimate for reranking with Azure OpenAI embeddings: every candidate
chunk the default retriever returns for the dev questions is embedded once
(cached by chunk hash), plus one embedding per question. Nothing is sent to
Azure. Tokens are estimated from characters (no tokenizer for this model is
installed), so the result is a range, not a measurement.

  uv run python scripts/estimate_embedding_cost.py --index <full corpus index> \\
    --datasets data/eval/full-corpus-dev-3.eval.json,data/eval/full-corpus-dev-4.eval.json
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Sequence
from pathlib import Path

from legal_bot.evaluation.legal_eval_dataset import load_legal_eval_dataset
from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file
from legal_bot.jsonable import dumps
from legal_bot.jsregex import js_round, utf16_length
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.types import RagQueryInput


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', required=True)
    parser.add_argument('--datasets', required=True)
    parser.add_argument('--candidates', default='50')
    # Azure retail price API, text-embedding-3-large-regional (the deployment
    # is Standard, i.e. regional), eastus, INR per 1,000 tokens, effective
    # 2025-09-01, read 2026-12-04.
    parser.add_argument('--inr-per-1k-tokens', default='0.0133')
    # Deployment quota: 30 (thousand tokens per minute).
    parser.add_argument('--tokens-per-minute', default='30000')
    parser.add_argument('--out')
    values = parser.parse_args(argv)
    git = git_state()
    assert_traceable(values.out, git)

    retriever = CorpusIndexRetriever(values.index, 'estimate')
    chunks: dict[str, int] = {}
    questions = 0
    question_characters = 0
    per_question_characters = 0
    for path in values.datasets.split(','):
        for item in load_legal_eval_dataset(path).cases:
            questions += 1
            question_characters += utf16_length(item.question)
            for entry in retriever.search(RagQueryInput(question=item.question, result_limit=int(values.candidates))):
                chunks[entry.chunk_id] = utf16_length(entry.text)
                per_question_characters += utf16_length(entry.text)
    characters = sum(chunks.values()) + question_characters
    # English prose averages about 4 characters per token; statute text with
    # numbers, section marks and Hindi fragments tokenizes worse, so 3 is the
    # pessimistic end.
    tokens = {'low': js_round(characters / 4), 'high': js_round(characters / 3)}
    price = float(values.inr_per_1k_tokens)
    per_minute = float(values.tokens_per_minute)

    def inr(count: float) -> float:
        return js_round(count * price / 1_000 * 100) / 100

    uncached = {
        'low': js_round(per_question_characters / questions / 4),
        'high': js_round(per_question_characters / questions / 3),
    }
    report = {
        'label': 'estimate, not a measurement',
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'indexSha256': sha256_file(values.index),
        'datasets': values.datasets.split(','),
        'questions': questions,
        'candidatesPerQuestion': int(values.candidates),
        'uniqueCandidateChunks': len(chunks),
        'characters': characters,
        'estimatedTokens': tokens,
        'priceInrPer1kTokens': price,
        'estimatedCostInr': {'low': inr(tokens['low']), 'high': inr(tokens['high'])},
        'minutesAtQuota': {
            'low': js_round(tokens['low'] / per_minute * 10) / 10,
            'high': js_round(tokens['high'] / per_minute * 10) / 10,
        },
        'servingWithoutCache': {
            'tokensPerQuestion': uncached,
            'inrPerQuestion': {'low': inr(uncached['low']), 'high': inr(uncached['high'])},
            'secondsOfQuotaPerQuestion': {
                'low': js_round(uncached['low'] / per_minute * 60),
                'high': js_round(uncached['high'] / per_minute * 60),
            },
        },
    }
    text = dumps(report, indent=2) + '\n'
    if values.out:
        Path(values.out).write_text(text, encoding='utf-8', newline='\n')
    print(text, end='')


if __name__ == '__main__':
    main()
