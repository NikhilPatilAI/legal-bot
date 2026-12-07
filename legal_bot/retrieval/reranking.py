"""Optional second stage: BM25 finds candidates, a slower model re-orders them.

The base retriever (with its router, scope checks and version filter) is asked
for more candidates than the answer needs; each candidate is scored against the
question and the best are kept. Pages are long (up to 4,000 characters) and a
cross-encoder reads about 512 tokens, so each page is split into overlapping
windows and scored by its best window.

Two scorers were measured (docs/EVALUATION.md): a local cross-encoder and
embedding similarity. Neither beat BM25 alone, so neither is used by default.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import numpy as np

from legal_bot.generation.azure_openai import MeteredEmbedder, create_metered_embedder
from legal_bot.rag_service import RagRetriever
from legal_bot.retrieval.hybrid_retriever import cosine
from legal_bot.types import RagCorpusStatus, RagEvidence, RagQueryInput


class PassageScorer(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance of each passage to the query; higher is better."""
        ...


class RerankingRetriever:
    def __init__(
        self,
        base: RagRetriever,
        scorer: PassageScorer,
        candidates: int = 50,
        window_characters: int = 1_200,
        window_overlap: int = 200,
    ) -> None:
        self.base = base
        self.scorer = scorer
        self.candidates = candidates
        self.window_characters = window_characters
        self.window_overlap = window_overlap

    def status(self) -> RagCorpusStatus:
        return self.base.status()

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        found = self.base.search(replace(query, result_limit=max(query.result_limit, self.candidates)))
        if not found:
            return []
        windows = [passage_windows(item.text, self.window_characters, self.window_overlap) for item in found]
        scores = self.scorer.score(query.question, [window for group in windows for window in group])
        best = []
        start = 0
        for group in windows:
            best.append(max(scores[start : start + len(group)]))
            start += len(group)
        ranked = sorted(range(len(found)), key=lambda index: (-best[index], index))[: query.result_limit]
        return [replace(found[index], score=best[index]) for index in ranked]


def passage_windows(text: str, size: int, overlap: int) -> list[str]:
    """Overlapping windows that together cover the whole text."""
    if len(text) <= size:
        return [text]
    windows = []
    start = 0
    while True:
        windows.append(text[start : start + size])
        if start + size >= len(text):
            return windows
        start += size - overlap


class FileVectorCache:
    """Vectors keyed by text hash; with a path, kept in a JSON-lines file."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.vectors: dict[str, np.ndarray] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding='utf-8').split('\n'):
                if line:
                    record = json.loads(line)
                    self.vectors[record['key']] = np.frombuffer(base64.b64decode(record['vector']), dtype=np.float32)

    def get(self, key: str) -> np.ndarray | None:
        return self.vectors.get(key)

    def set(self, key: str, vector: np.ndarray) -> None:
        self.vectors[key] = vector
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = base64.b64encode(np.asarray(vector, dtype=np.float32).tobytes()).decode('ascii')
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'key': key, 'vector': encoded}, separators=(',', ':')) + '\n')


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class EmbeddingScorer:
    """Cosine similarity of question and passage embeddings. Each distinct text
    is embedded once and cached by its hash, so a page is never paid for twice;
    the tokens billed are counted, so a run's cost is measured, not estimated."""

    def __init__(self, embed: MeteredEmbedder, cache: FileVectorCache, batch_size: int = 16) -> None:
        self.embed = embed
        self.cache = cache
        self.batch_size = batch_size
        self.tokens = 0

    def embed_missing(self, texts: Sequence[str]) -> None:
        missing = [text for text in dict.fromkeys(texts) if self.cache.get(text_key(text)) is None]
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            result = self.embed(batch)
            self.tokens += result.tokens
            for text, vector in zip(batch, result.vectors, strict=True):
                self.cache.set(text_key(text), vector)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.embed_missing([query, *passages])
        question = self.cache.get(text_key(query))
        assert question is not None
        return [cosine(question, self.cache.get(text_key(text))) for text in passages]  # type: ignore[arg-type]


EMBEDDING_CACHE = 'data/cache/embeddings-text-embedding-3-large-1024.jsonl'


def create_azure_embedding_scorer(cache_path: str = EMBEDDING_CACHE) -> EmbeddingScorer:
    endpoint = os.environ.get('AZURE_OPENAI_ENDPOINT')
    deployment = os.environ.get('AZURE_OPENAI_EMBEDDING_DEPLOYMENT')
    version = os.environ.get('AZURE_OPENAI_API_VERSION')
    if not endpoint or not deployment or not version:
        raise ValueError('Set AZURE_OPENAI_ENDPOINT, _EMBEDDING_DEPLOYMENT and _API_VERSION')
    return EmbeddingScorer(create_metered_embedder(endpoint, deployment, version), FileVectorCache(cache_path))


class CrossEncoderScorer:
    """A local cross-encoder (ms-marco MiniLM-L6, int8 ONNX) run with
    onnxruntime: no service and no network at query time. Model files are read
    from data/models/ (install the optional "rerank" dependencies)."""

    def __init__(
        self, model: str = 'Xenova/ms-marco-MiniLM-L-6-v2', cache_dir: str = 'data/models', batch_size: int = 32
    ) -> None:
        import onnxruntime  # noqa: PLC0415
        from tokenizers import Tokenizer  # noqa: PLC0415

        folder = Path(cache_dir) / model
        self.tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding()
        self.session = onnxruntime.InferenceSession(
            str(folder / 'onnx' / 'model_int8.onnx'), providers=['CPUExecutionProvider']
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.batch_size = batch_size

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            encoded = self.tokenizer.encode_batch([(query, passage) for passage in batch])
            inputs = {
                'input_ids': np.array([item.ids for item in encoded], dtype=np.int64),
                'attention_mask': np.array([item.attention_mask for item in encoded], dtype=np.int64),
                'token_type_ids': np.array([item.type_ids for item in encoded], dtype=np.int64),
            }
            (logits,) = self.session.run(
                None, {name: value for name, value in inputs.items() if name in self.input_names}
            )
            scores.extend(float(value) for value in np.asarray(logits).reshape(-1))
        return scores
