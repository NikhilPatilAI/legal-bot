import { describe, expect, it } from 'vitest';

import { usedProvisions } from '../../src/rag/evaluation/provision-sampling.js';

// Synthetic sentences (not law).
const used = {
  documentId: 'legal_a',
  page: 7,
  chunkId: 'chunk_a7',
  sentence:
    'Every fixture holder shall send the yearly fixture statement to the registrar within thirty days of the close of the year.',
};
const isUsed = usedProvisions([used]);
const candidate = {
  documentId: 'legal_b',
  page: 1,
  chunkId: 'chunk_b1',
  sentence:
    'A fixture auditor must keep the working papers of each audit for at least seven years after signing.',
};

describe('usedProvisions', () => {
  it('excludes the same page of the same document, even for another sentence', () => {
    expect(isUsed({ ...candidate, documentId: 'legal_a', page: 7 })).toBe(true);
  });

  it('excludes the same sentence in another consolidation of the law', () => {
    expect(isUsed({ ...candidate, sentence: used.sentence })).toBe(true);
  });

  it('excludes a lightly amended copy of a used sentence', () => {
    expect(isUsed({ ...candidate, sentence: used.sentence.replace('thirty', 'sixty') })).toBe(true);
  });

  it('ignores case, punctuation and spacing when comparing sentences', () => {
    expect(
      isUsed({ ...candidate, sentence: `(2) ${used.sentence.toUpperCase().replace(/ /gu, '  ')}` }),
    ).toBe(true);
  });

  it('keeps a different provision, including on another page of a used document', () => {
    expect(isUsed(candidate)).toBe(false);
    expect(isUsed({ ...candidate, documentId: 'legal_a', page: 8 })).toBe(false);
  });

  it('excludes nothing when no earlier sample is given', () => {
    expect(usedProvisions([])(used)).toBe(false);
  });
});
