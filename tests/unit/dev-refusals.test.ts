import { existsSync, readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import { DeterministicExtractComposer, LegalRagService } from '../../src/rag/rag-service.js';
import {
  CorpusIndexRetriever,
  type RetrieverOptions,
} from '../../src/rag/retrieval/corpus-index-retriever.js';
import { inferLegalCategories } from '../../src/rag/retrieval/legal-category.js';

// Every out-of-scope question in the development sets must stay refused when
// the router changes. Held-out sets are never used here.

interface EvalCase {
  id: string;
  split?: string;
  question: string;
  expectAbstention: boolean;
}
const devRefusals = [
  'full-corpus-dev-3',
  'full-corpus-dev-4',
  'full-corpus',
  'sample-corpus',
].flatMap((set) =>
  (
    JSON.parse(readFileSync(`data/eval/${set}.eval.json`, 'utf8')) as { cases: EvalCase[] }
  ).cases.filter((item) => item.expectAbstention && item.split === 'dev'),
);

// The legal areas the keyword router gives each dev refusal today. All other
// dev refusals match no area. These are refused later: foreign-law and
// criminal-law checks, "section not found", or the model's own abstention.
const ROUTED_TO_AN_AREA: Record<string, string[]> = {
  'dev3-refusal-companies-777': ['companies'],
  'dev4-refusal-uspto-trademark-renewal': ['trademarks'],
  'dev4-refusal-australia-gst-rate': ['gst'],
  'dev4-refusal-euipo-trade-mark-term': ['trademarks'],
  'dev4-refusal-us-chapter-11': ['ibbi'],
  'dev4-refusal-companies-act-section-615': ['companies'],
  'dev4-refusal-llp-act-section-195': ['llp'],
  'dev4-refusal-cgst-section-290': ['gst'],
  'dev4-refusal-trade-marks-section-265': ['trademarks'],
  'dev4-refusal-fema-section-160': ['rbi-fema'],
  'dev4-refusal-ibc-section-380': ['ibbi'],
  'dev4-refusal-gst-refund-approval-prediction': ['gst'],
  'dev4-refusal-rbi-reference-rate-today': ['rbi-fema'],
  'dev4-refusal-company-annual-return-status': ['companies'],
  'dev4-refusal-trade-mark-application-status': ['trademarks'],
  'dev4-refusal-nclt-admission-prediction': ['ibbi', 'companies'],
  'fc-refusal-nonexistent-llp-section': ['llp'],
};

describe('dev refusals', () => {
  it('covers all 56 dev refusal cases (53 distinct ids; 3 repeat across sets)', () => {
    expect(devRefusals).toHaveLength(56);
  });

  it('keeps the keyword router from adding a legal area to any of them', () => {
    for (const item of devRefusals)
      expect([item.id, inferLegalCategories(item.question)]).toEqual([
        item.id,
        ROUTED_TO_AN_AREA[item.id] ?? [],
      ]);
  });

  // Needs the private full-corpus index, so it runs locally, not in CI.
  const index = 'data/index/full-corpus-index.sqlite';
  it.skipIf(!existsSync(index))(
    'refuses with the new router every one that the router of main refused',
    { timeout: 600_000 },
    async () => {
      const refused = async (options: RetrieverOptions) => {
        const retriever = new CorpusIndexRetriever(index, '2026-09-02T11:52:00.000Z', options);
        const service = new LegalRagService(retriever, new DeterministicExtractComposer(), 60_000);
        const ids = new Set<string>();
        for (const item of devRefusals) {
          const result = await service.query(
            {
              question: item.question,
              legalCategory: 'all',
              jurisdiction: 'India',
              resultLimit: 6,
            },
            item.id,
          );
          if (result.abstained) ids.add(item.id);
        }
        retriever.close();
        return ids;
      };
      const main = await refused({ namedScope: false, fallback: null });
      const current = await refused({});
      expect([...main].filter((id) => !current.has(id))).toEqual([]);
    },
  );
});
