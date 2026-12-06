import { existsSync } from 'node:fs';

import { describe, expect, it, vi } from 'vitest';

import type { RagEvidence, RagQueryInput, RagRetriever } from '../../src/rag/rag-service.js';
import { createCrossEncoderScorer } from '../../src/rag/retrieval/cross-encoder-scorer.js';
import {
  passageWindows,
  RerankingRetriever,
  type PassageScorer,
} from '../../src/rag/retrieval/reranking-retriever.js';

// Synthetic evidence (not law).
const evidence = (id: string, text: string): RagEvidence => ({
  chunkId: id,
  documentId: `doc_${id}`,
  title: 'Fixture',
  authority: 'fixture',
  sectionIdentifier: 'Page 1',
  sectionHeading: null,
  pageStart: 1,
  pageEnd: 1,
  officialSourceUrl: null,
  effectiveDate: null,
  retrievalDate: '2026-12-04T00:00:00.000Z',
  sha256: 'a'.repeat(64),
  legalStatus: 'unknown',
  text,
  score: 1,
});
const input: RagQueryInput = {
  question: 'widget renewal period',
  legalCategory: 'all',
  jurisdiction: 'India',
  resultLimit: 2,
};
const base = (items: RagEvidence[]) => {
  const retriever: RagRetriever = {
    search: vi.fn(async () => items),
    status: async () => ({
      state: 'ready',
      indexSchemaVersion: 'x',
      lastSuccessfulIngestionAt: null,
      categories: [],
      limitations: [],
    }),
  };
  return retriever;
};
// Scores a passage by how often "widget" occurs in it.
const scorer: PassageScorer = {
  score: async (_query, passages) => passages.map((text) => text.split('widget').length - 1),
};

describe('RerankingRetriever', () => {
  it('asks the base retriever for more candidates, then keeps the best few', async () => {
    const inner = base([
      evidence('a', 'nothing relevant'),
      evidence('b', 'widget widget widget'),
      evidence('c', 'widget'),
    ]);
    const results = await new RerankingRetriever(inner, scorer, { candidates: 50 }).search(input);
    expect(vi.mocked(inner.search).mock.calls[0]![0].resultLimit).toBe(50);
    expect(results.map((item) => item.chunkId)).toEqual(['b', 'c']);
  });

  it('keeps BM25 order for ties, so the stage never shuffles equal passages', async () => {
    const inner = base([evidence('a', 'widget'), evidence('b', 'widget'), evidence('c', 'none')]);
    const results = await new RerankingRetriever(inner, scorer).search(input);
    expect(results.map((item) => item.chunkId)).toEqual(['a', 'b']);
  });

  it('scores a long page by its best window, not by its opening only', async () => {
    const long = `${'filler text '.repeat(200)} widget widget`;
    const inner = base([evidence('long', long), evidence('short', 'widget')]);
    const results = await new RerankingRetriever(inner, scorer, { windowCharacters: 600 }).search(
      input,
    );
    expect(results[0]?.chunkId).toBe('long');
  });

  it('returns no evidence without scoring when the base retriever declines', async () => {
    const score = vi.fn(scorer.score);
    expect(await new RerankingRetriever(base([]), { score }).search(input)).toEqual([]);
    expect(score).not.toHaveBeenCalled();
  });
});

describe('passageWindows', () => {
  it('covers the whole text in overlapping windows', () => {
    const text = 'x'.repeat(2_500);
    const windows = passageWindows(text, 1_000, 200);
    expect(windows.length).toBe(3);
    expect(windows.every((window) => window.length <= 1_000)).toBe(true);
    expect(windows.join('').length).toBeGreaterThanOrEqual(text.length);
  });
});

// Needs the model files in data/models/, so it runs locally, not in CI.
describe.skipIf(!existsSync('data/models/Xenova/ms-marco-MiniLM-L-6-v2/onnx/model_int8.onnx'))(
  'createCrossEncoderScorer',
  () => {
    it('scores a passage that answers the question above one that does not', async () => {
      const scorer = await createCrossEncoderScorer();
      const [relevant, irrelevant] = await scorer.score(
        'How many designated partners must a limited liability partnership have?',
        [
          'Every limited liability partnership shall have at least two designated partners who are individuals.',
          'The Registrar shall publish the notice in the Official Gazette within thirty days.',
        ],
      );
      expect(relevant!).toBeGreaterThan(irrelevant!);
    });
  },
);
