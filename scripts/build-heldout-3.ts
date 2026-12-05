import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { DatabaseSync } from 'node:sqlite';
import { parseArgs } from 'node:util';

import { AcceptedDocuments, normalize } from '../src/rag/evaluation/accepted-documents.js';
import { loadLegalEvalDataset } from '../src/rag/evaluation/legal-eval-dataset.js';

// Builds data/eval/full-corpus-heldout-3.eval.json from the sampled provisions
// and the questions written for them.
//
//   - every expected fact must occur verbatim in the sampled provision's page;
//   - accepted documents are computed mechanically: every version of the same
//     instrument (same version family) whose text contains all the facts.
//     Held-out-3 and held-out-4 were built with the older title-only families;
//     sets built from 2026-12-04 use src/rag/retrieval/version-family.ts.
//
//   pnpm exec tsx scripts/build-heldout-3.ts -- --index <full corpus index>

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: {
    index: { type: 'string' },
    sample: { type: 'string', default: 'data/eval/heldout-3.sample.json' },
    questions: { type: 'string', default: 'data/eval/heldout-3.questions.json' },
    out: { type: 'string', default: 'data/eval/full-corpus-heldout-3.eval.json' },
    prefix: { type: 'string', default: 'ho3' },
    split: { type: 'string', default: 'heldout' },
    title: {
      type: 'string',
      default: 'third held-out set, randomly sampled provisions',
    },
    // Who drafted the questions and when, for the review note.
    drafted: {
      type: 'string',
      default: 'questions written on 2026-09-29 before any run',
    },
  },
});
if (!values.index) throw new Error('--index is required');

interface Sampled {
  area: string;
  documentId: string;
  title: string;
  page: number;
  chunkId: string;
  sentence: string;
}
const { seed, sample } = JSON.parse(await readFile(values.sample, 'utf8')) as {
  seed: string;
  sample: Sampled[];
};
const questions = JSON.parse(await readFile(values.questions, 'utf8')) as {
  answerable: Array<{ index: number; question: string; facts: string[] }>;
  refusals: Array<{ id: string; question: string; basis: string }>;
};

const database = new DatabaseSync(values.index, { readOnly: true });
const chunkText = database.prepare('SELECT text FROM corpus_chunks WHERE chunk_id = ?');
const acceptedDocuments = new AcceptedDocuments(database);
const allDocuments = database
  .prepare('SELECT document_id, title FROM corpus_documents')
  .all() as Array<{ document_id: string; title: string }>;
const titles = new Map(allDocuments.map((row) => [row.document_id, row.title]));

const cases = [];
for (const item of questions.answerable) {
  const sampled = sample[item.index];
  if (!sampled) throw new Error(`No sampled provision #${item.index}`);
  const page = normalize((chunkText.get(sampled.chunkId) as { text: string }).text);
  for (const fact of item.facts)
    if (!page.includes(normalize(fact)))
      throw new Error(`#${item.index}: fact "${fact}" is not in the sampled provision`);
  const accepted = acceptedDocuments.for(sampled.documentId, item.facts);
  cases.push({
    split: values.split as 'dev' | 'test' | 'heldout',
    legalCategory: 'all',
    jurisdiction: 'India',
    expectedSections: [],
    connectedSections: [],
    expectAbstention: false,
    id: `${values.prefix}-${sampled.area}-${item.index}`,
    family: `${values.prefix}-${sampled.area}-${item.index}`,
    type: 'direct_lookup',
    question: item.question,
    expectedFacts: item.facts,
    acceptableDocuments: accepted,
    note: `Sampled provision #${item.index}: ${titles.get(sampled.documentId)}, page ${sampled.page}.`,
    provenance: {
      source: 'full-corpus-index',
      locators: [`${sampled.documentId}, page ${sampled.page}`],
      reviewStatus: 'ai_source_verified',
      reviewMethod:
        'Provision chosen by seeded random sampling; question written for it; facts matched verbatim in the sampled page; accepted documents are every version of the same instrument containing the facts (computed mechanically).',
      ambiguity: null,
    },
  });
}
for (const refusal of questions.refusals)
  cases.push({
    split: values.split as 'dev' | 'test' | 'heldout',
    legalCategory: 'all',
    jurisdiction: 'India',
    expectedSections: [],
    connectedSections: [],
    expectAbstention: true,
    id: `${values.prefix}-refusal-${refusal.id}`,
    family: `${values.prefix}-refusal-${refusal.id}`,
    type: 'insufficient_evidence',
    question: refusal.question,
    expectedFacts: [],
    acceptableDocuments: [],
    note: refusal.basis,
    provenance: {
      source: 'none',
      locators: [],
      reviewStatus: 'ai_source_verified',
      reviewMethod: `Refusal basis: ${refusal.basis}`,
      ambiguity: null,
    },
  });

const dataset = {
  schemaVersion: 'legal-bot-legal-eval-v2',
  act: `Indian regulatory corpus (5,082 official PDFs): ${values.title}`,
  corpus: 'full-corpus-index',
  reviewStatus: 'source_reviewed',
  // Held-out-4's frozen file carries held-out-3's note (seed 20260929) because
  // this text was once hard-coded; its freeze record has the right seed.
  reviewNote: `${values.title}: a seeded random sample of provisions (seed ${seed}, ${values.sample}) across eight legal areas, with fixed exclusion rules (see ${values.questions}); ${values.drafted}. Facts are verbatim in the sampled provision; accepted documents were computed mechanically. Not lawyer-reviewed; facts describe the indexed text, not verified current law.`,
  cases,
};
const text = `${JSON.stringify(dataset, null, 2)}\n`;
await writeFile(values.out, text);
await loadLegalEvalDataset(values.out);
console.log(
  `${cases.length} cases (${questions.answerable.length} answerable, ${questions.refusals.length} refusals). sha256 ${createHash('sha256').update(text).digest('hex')}`,
);
