"""Adds embeddings for the hybrid retriever to an index built by `legal-bot ingest`.
Incremental: chunks that already have a vector are skipped. Billable.

  AZURE_OPENAI_ENDPOINT=... AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-large \\
  uv run python scripts/build_embeddings.py --index data/index/legal-bot.sqlite

Cost at list price: about USD 0.13 per million tokens for text-embedding-3-large.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import time
from collections.abc import Sequence

import openai

from legal_bot.generation.azure_openai import create_embedder
from legal_bot.jsregex import js_round, js_slice, utf16_length
from legal_bot.retrieval.hybrid_retriever import encode_vector


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', default='data/index/legal-bot.sqlite')
    parser.add_argument('--batch', default='16')
    parser.add_argument('--pause-ms', default='0')
    # Characters of chunk text embedded (the model accepts about 8,000 tokens).
    parser.add_argument('--max-chars', default='6000')
    values = parser.parse_args(argv)
    endpoint = os.environ.get('AZURE_OPENAI_ENDPOINT')
    deployment = os.environ.get('AZURE_OPENAI_EMBEDDING_DEPLOYMENT')
    if not endpoint or not deployment:
        raise SystemExit('Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_EMBEDDING_DEPLOYMENT')
    embed = create_embedder(endpoint, deployment, os.environ.get('AZURE_OPENAI_API_VERSION', '2025-04-01-preview'))

    database = sqlite3.connect(values.index)
    database.execute('CREATE TABLE IF NOT EXISTS chunk_embeddings (chunk_id TEXT PRIMARY KEY, vector BLOB NOT NULL)')
    pending = database.execute(
        'SELECT chunk_id, title, text FROM corpus_chunks '
        'WHERE chunk_id NOT IN (SELECT chunk_id FROM chunk_embeddings) ORDER BY chunk_id'
    ).fetchall()
    batch = int(values.batch)
    max_chars = int(values.max_chars)
    characters = 0
    for start in range(0, len(pending), batch):
        rows = pending[start : start + batch]
        # The title gives each page its instrument context.
        texts = [js_slice(f'{title}\n{text}', max_chars) for _, title, text in rows]
        characters += sum(utf16_length(text) for text in texts)
        # Embedding is idempotent, so a rate-limited batch is retried after a
        # pause (bounded; other errors stop the run).
        attempt = 1
        while True:
            try:
                vectors = embed(texts)
                break
            except openai.RateLimitError:
                if attempt >= 6:
                    raise
                print(f'rate limited; waiting 45 s (attempt {attempt})')
                time.sleep(45)
                attempt += 1
        with database:
            database.executemany(
                'INSERT INTO chunk_embeddings (chunk_id, vector) VALUES (?, ?)',
                [(row[0], encode_vector(vector)) for row, vector in zip(rows, vectors, strict=True)],
            )
        print(f'{min(start + batch, len(pending))}/{len(pending)}')
        if int(values.pause_ms) > 0:
            time.sleep(int(values.pause_ms) / 1000)
    database.execute('PRAGMA journal_mode = DELETE')
    database.close()
    # Roughly 4 characters per token for English legal text.
    tokens = js_round(characters / 4)
    print(
        f'Embedded {len(pending)} chunks, about {tokens} tokens '
        f'(about USD {tokens / 1_000_000 * 0.13:.4f} at list price).'
    )


if __name__ == '__main__':
    main()
