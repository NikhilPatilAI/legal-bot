import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it, vi } from 'vitest';

import {
  createEmbeddingScorer,
  FileVectorCache,
  type MeteredEmbedder,
} from '../../src/rag/retrieval/embedding-scorer.js';

// A fake embedder: each text becomes [count of "widget", count of "fee", 1].
const fake = (): MeteredEmbedder =>
  vi.fn(async (texts: string[]) => ({
    vectors: texts.map((text) =>
      Float32Array.from([text.split('widget').length - 1, text.split('fee').length - 1, 1]),
    ),
    tokens: texts.join(' ').split(' ').length,
  }));

describe('createEmbeddingScorer', () => {
  it('ranks passages by cosine similarity to the question', async () => {
    const scorer = createEmbeddingScorer(fake(), new FileVectorCache(null));
    const [widget, fee] = await scorer.score('widget widget', ['widget renewal', 'fee schedule']);
    expect(widget!).toBeGreaterThan(fee!);
  });

  it('embeds each distinct text once, across calls', async () => {
    const embed = fake();
    const scorer = createEmbeddingScorer(embed, new FileVectorCache(null));
    await scorer.score('widget', ['a widget', 'a widget', 'a fee']);
    await scorer.score('widget', ['a widget', 'a fee']);
    const embedded = vi.mocked(embed).mock.calls.flatMap(([texts]) => texts);
    expect(embedded.sort()).toEqual(['a fee', 'a widget', 'widget']);
  });

  it('counts the tokens the service reports', async () => {
    const scorer = createEmbeddingScorer(fake(), new FileVectorCache(null));
    await scorer.score('widget fee', ['one two three']);
    expect(scorer.tokensUsed()).toBe(5);
  });
});

describe('FileVectorCache', () => {
  it('keeps vectors on disk between runs', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'legal-bot-vectors-'));
    const path = join(directory, 'cache.jsonl');
    const first = createEmbeddingScorer(fake(), new FileVectorCache(path));
    const before = await first.score('widget', ['a widget', 'a fee fee']);
    const embed = fake();
    const second = createEmbeddingScorer(embed, new FileVectorCache(path));
    const after = await second.score('widget', ['a widget', 'a fee fee']);
    expect(embed).not.toHaveBeenCalled();
    expect(after).toEqual(before);
    rmSync(directory, { recursive: true, force: true });
  });
});
