"""Hybrid retrieval: keyword (BM25) and semantic (embedding) search, merged
with Reciprocal Rank Fusion.

BM25 is exact on section numbers and defined terms; embeddings find passages
that answer a paraphrased question with different words. RRF combines the two
rankings without tuning score scales: each result scores sum(1 / (k + rank))
over the lists it appears in.

Embeddings are stored in the index file (table chunk_embeddings, float32),
built by scripts/build_embeddings.py. Search is exact cosine similarity over
the stored vectors of the question's legal area.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from legal_bot.jsregex import js_re
from legal_bot.rag_service import RagRetriever
from legal_bot.retrieval.legal_category import infer_legal_category
from legal_bot.types import RagCorpusStatus, RagEvidence, RagQueryInput

Embedder = Callable[[Sequence[str]], list[np.ndarray]]


class HybridRetriever:
    def __init__(
        self, keyword: RagRetriever, database_path: str | Path, embed: Embedder, k: int = 60, depth: int = 20
    ) -> None:
        self.keyword = keyword
        self.embed = embed
        # RRF constant; 60 is the value from the original RRF paper.
        self.k = k
        # Results taken from each list before fusion.
        self.depth = depth
        self.database = sqlite3.connect(
            f'file:{Path(database_path).resolve().as_posix()}?mode=ro', uri=True, check_same_thread=False
        )
        rows = self.database.execute(
            'SELECT e.chunk_id, c.legal_category, e.vector '
            'FROM chunk_embeddings e JOIN corpus_chunks c ON c.chunk_id = e.chunk_id'
        ).fetchall()
        if not rows:
            raise ValueError('The index has no embeddings; run scripts/build_embeddings.py')
        self.chunk_ids = [row[0] for row in rows]
        self.categories = np.array([row[1] for row in rows])
        self.vectors = np.stack([np.frombuffer(row[2], dtype=np.float32) for row in rows]).astype(np.float64)

    def status(self) -> RagCorpusStatus:
        return self.keyword.status()

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        keyword_results = self.keyword.search(replace(query, result_limit=max(query.result_limit, self.depth)))
        # The keyword retriever applies the out-of-area guard: no evidence means
        # the question is out of scope, and semantic search must not override it.
        if not keyword_results:
            return []
        question = self.embed([query.question])[0]
        category = infer_legal_category(query.question) if query.legal_category == 'all' else query.legal_category
        rows = np.arange(len(self.chunk_ids)) if not category else np.flatnonzero(self.categories == category)
        scores = cosine_many(question, self.vectors[rows])
        order = sorted(range(len(rows)), key=lambda index: -scores[index])[: self.depth]
        semantic = [self.chunk_ids[rows[index]] for index in order]

        fused: dict[str, float] = {}
        for rank, item in enumerate(keyword_results):
            fused[item.chunk_id] = fused.get(item.chunk_id, 0) + 1 / (self.k + rank + 1)
        for rank, chunk_id in enumerate(semantic):
            fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (self.k + rank + 1)
        ranked = sorted(fused.items(), key=lambda item: -item[1])[: query.result_limit]

        by_id = {item.chunk_id: item for item in keyword_results}
        missing = [chunk_id for chunk_id, _ in ranked if chunk_id not in by_id]
        for evidence in self._load_evidence(missing, keyword_results[0].retrieval_date):
            by_id[evidence.chunk_id] = evidence
        return [replace(by_id[chunk_id], score=score) for chunk_id, score in ranked if chunk_id in by_id]

    def _load_evidence(self, chunk_ids: list[str], retrieval_date: str) -> list[RagEvidence]:
        """Chunks found only by semantic search, with page-level citations."""
        if not chunk_ids:
            return []
        rows = self.database.execute(
            'SELECT chunk_id, document_id, title, authority, page_start, page_end, text, effective_date, '
            'final_pdf_url, official_landing_url, source_sha256 '
            'FROM corpus_chunks WHERE chunk_id IN (SELECT value FROM json_each(?))',
            (json.dumps(chunk_ids),),
        ).fetchall()
        evidence = []
        for chunk_id, document_id, title, authority, start, end, text, effective, pdf, landing, sha in rows:
            source = pdf if pdf is not None else landing
            evidence.append(
                RagEvidence(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    title=title,
                    authority=authority,
                    section_identifier=f'Page {start}',
                    section_heading=None,
                    page_start=start,
                    page_end=end,
                    official_source_url=source if source and js_re(r'^https:\/\/', 'iu').search(source) else None,
                    effective_date=effective,
                    retrieval_date=retrieval_date,
                    sha256=sha,
                    legal_status='unknown',
                    text=text,
                    score=0,
                )
            )
        return evidence


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float64)
    right = right.astype(np.float64)
    norms = float(left @ left) * float(right @ right)
    return float(left @ right) / norms**0.5 if norms else 0.0


def cosine_many(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    query = query.astype(np.float64)
    norms = np.sqrt((vectors * vectors).sum(axis=1) * float(query @ query))
    dots = vectors @ query
    result: np.ndarray = np.divide(dots, norms, out=np.zeros_like(dots), where=norms != 0)
    return result


def encode_vector(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()
