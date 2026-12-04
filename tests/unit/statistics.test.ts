import { describe, expect, it } from 'vitest';

import { exactMcNemar, wilson } from '../../src/rag/evaluation/statistics.js';

describe('wilson', () => {
  it('matches the published held-out-4 and unseen-law intervals', () => {
    const [low, high] = wilson(41, 46);
    expect(low).toBeCloseTo(0.7696, 4);
    expect(high).toBeCloseTo(0.9527, 4);
    const [fa, fb] = wilson(6, 706);
    expect(fa).toBeCloseTo(0.0039, 4);
    expect(fb).toBeCloseTo(0.0184, 4);
  });

  it('handles all and none', () => {
    expect(wilson(0, 10)[0]).toBe(0);
    expect(wilson(10, 10)[1]).toBe(1);
    expect(wilson(0, 0)).toEqual([0, 1]);
  });
});

describe('exactMcNemar', () => {
  it('is the two-sided binomial test on the discordant pairs', () => {
    // 2 vs 8 discordant: P(X <= 2 | n = 10, p = 0.5) = 56/1024, doubled.
    expect(exactMcNemar(2, 8)).toBeCloseTo(112 / 1024, 10);
    expect(exactMcNemar(8, 2)).toBeCloseTo(112 / 1024, 10);
  });

  it('is 1 when the systems never disagree or disagree evenly', () => {
    expect(exactMcNemar(0, 0)).toBe(1);
    expect(exactMcNemar(5, 5)).toBe(1);
  });
});
