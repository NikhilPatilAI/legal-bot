import type { RagCorpusStatus, RagEvidence, RagQueryInput, RagRetriever } from '../rag-service.js';

// Optional second stage: BM25 finds candidates, a slower model re-orders them.
//
// The base retriever (with its router, scope checks and version filter) is
// asked for more candidates than the answer needs; each candidate is scored
// against the question and the best are kept. Pages are long (up to 4,000
// characters) and a cross-encoder reads about 512 tokens, so each page is
// split into overlapping windows and scored by its best window.

export interface PassageScorer {
  /** Relevance of each passage to the query; higher is better. */
  score(query: string, passages: readonly string[], signal?: AbortSignal): Promise<number[]>;
}

export interface RerankOptions {
  /** Candidates taken from the base retriever. */
  candidates?: number;
  windowCharacters?: number;
  windowOverlap?: number;
}

export class RerankingRetriever implements RagRetriever {
  private readonly candidates: number;
  private readonly windowCharacters: number;
  private readonly windowOverlap: number;

  constructor(
    private readonly base: RagRetriever,
    private readonly scorer: PassageScorer,
    options: RerankOptions = {},
  ) {
    this.candidates = options.candidates ?? 50;
    this.windowCharacters = options.windowCharacters ?? 1_200;
    this.windowOverlap = options.windowOverlap ?? 200;
  }

  status(): Promise<RagCorpusStatus> {
    return this.base.status();
  }

  async search(input: RagQueryInput, signal?: AbortSignal): Promise<RagEvidence[]> {
    const found = await this.base.search(
      { ...input, resultLimit: Math.max(input.resultLimit, this.candidates) },
      signal,
    );
    if (found.length === 0) return [];
    const windows = found.map((item) =>
      passageWindows(item.text, this.windowCharacters, this.windowOverlap),
    );
    const scores = await this.scorer.score(input.question, windows.flat(), signal);
    let next = 0;
    const best = windows.map((list) => {
      const own = scores.slice(next, next + list.length);
      next += list.length;
      return Math.max(...own);
    });
    return found
      .map((item, index) => ({ item, index, score: best[index]! }))
      .sort((left, right) => right.score - left.score || left.index - right.index)
      .slice(0, input.resultLimit)
      .map(({ item, score }) => ({ ...item, score }));
  }
}

/** Overlapping windows that together cover the whole text. */
export function passageWindows(text: string, size: number, overlap: number): string[] {
  if (text.length <= size) return [text];
  const windows: string[] = [];
  for (let start = 0; ; start += size - overlap) {
    windows.push(text.slice(start, start + size));
    if (start + size >= text.length) break;
  }
  return windows;
}
