import { existsSync, readFileSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';

import { SECTIONS_RETRIEVED_AT } from '../src/rag/factory.js';
import {
  DeterministicExtractComposer,
  LegalRagService,
  type RagRetriever,
} from '../src/rag/rag-service.js';
import { CorpusIndexRetriever } from '../src/rag/retrieval/corpus-index-retriever.js';
import { LegalSectionJsonRetriever } from '../src/rag/retrieval/legal-section-json-retriever.js';
import { ProvisionExpansionRetriever } from '../src/rag/retrieval/provision-expansion-retriever.js';
import { ProvisionGraph } from '../src/rag/retrieval/provision-graph.js';
import { HistoricalProvisionStore } from '../src/rag/temporal/historical-provision-store.js';
import { DeterministicClaimVerifier } from '../src/rag/verification/claim-verifier.js';

// Records full answers of the free pipeline (extract composer + claim
// verifier) for every development question, so the Python port can be checked
// end to end. The sections corpus is in the repository, so its answers are
// committed (tests/golden); index answers go to reports/ (not committed).
//
//   pnpm exec tsx scripts/export-golden-service.ts

interface Case {
  question: string;
  legalCategory?: string;
  jurisdiction?: string;
  asOfDate?: string;
}
const casesOf = (file: string) =>
  (JSON.parse(readFileSync(`data/eval/${file}`, 'utf8')) as { cases: Case[] }).cases;

const run = async (retriever: RagRetriever, cases: Case[], history?: HistoricalProvisionStore) => {
  const service = new LegalRagService(
    retriever,
    new DeterministicExtractComposer(),
    600_000,
    new DeterministicClaimVerifier(),
    0.5,
    history,
  );
  const results: unknown[] = [];
  for (const item of cases)
    for (const resultLimit of [6, 10]) {
      const input = {
        question: item.question,
        legalCategory: item.legalCategory ?? 'all',
        jurisdiction: item.jurisdiction ?? 'India',
        resultLimit,
        ...(item.asOfDate ? { asOfDate: item.asOfDate } : {}),
      };
      try {
        results.push({ input, result: await service.query(input, 'golden') });
      } catch (error) {
        results.push({ input, error: (error as { code?: string }).code ?? String(error) });
      }
    }
  return results;
};

const sectionsPath = 'data/sections/companies-act-2013.sections.json';
const sections = new ProvisionExpansionRetriever(
  await LegalSectionJsonRetriever.open(sectionsPath, SECTIONS_RETRIEVED_AT),
  ProvisionGraph.fromFileSync(sectionsPath),
  SECTIONS_RETRIEVED_AT,
);
const history = HistoricalProvisionStore.fromFileSync(
  'data/history/companies-act-2013.history.json',
  { minimumDateEvidence: 'primary_source_verified' },
);
const sectionCases = [
  ...casesOf('companies-act-2013.eval.json'),
  ...casesOf('companies-act-2013.eval.json').map((item) => ({ ...item, asOfDate: '2019-06-01' })),
  ...casesOf('full-corpus-dev-3.eval.json'),
  { question: 'How do I file an opposition, and what are the steps?', legalCategory: 'all' },
  { question: 'Will the NCLT approve my merger?', legalCategory: 'all' },
  { question: 'What does UK law say about directors?', legalCategory: 'all' },
  { question: 'Is murder punishable?', legalCategory: 'all' },
  { question: 'What does section 999 say?', legalCategory: 'all' },
  { question: 'Board rules', legalCategory: 'all', jurisdiction: 'France' },
];
await mkdir('tests/golden', { recursive: true });
await writeFile(
  'tests/golden/service-sections.json.gz',
  gzipSync(`${JSON.stringify(await run(sections, sectionCases, history))}\n`),
);

const indexCases = [
  'sample-corpus.eval.json',
  'full-corpus.eval.json',
  'full-corpus-dev-3.eval.json',
  'full-corpus-dev-4.eval.json',
].flatMap(casesOf);
await mkdir('reports', { recursive: true });
for (const [name, path] of [
  ['sample', 'data/index/legal-bot.sqlite'],
  ['full', 'data/index/full-corpus-index.sqlite'],
] as const) {
  if (!existsSync(path)) continue;
  const results = await run(new CorpusIndexRetriever(path, 'golden'), indexCases);
  await writeFile(`reports/golden-service-${name}.json`, `${JSON.stringify(results)}\n`);
  console.log(`${name}: ${results.length} answers`);
}
