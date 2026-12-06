import { writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';

import { loadLegalEvalDataset } from '../src/rag/evaluation/legal-eval-dataset.js';
import { assertTraceable, gitState, sha256File } from '../src/rag/evaluation/report-provenance.js';
import { CorpusIndexRetriever } from '../src/rag/retrieval/corpus-index-retriever.js';

// Cost estimate for reranking with Azure OpenAI embeddings: every candidate
// chunk the default retriever returns for the dev questions is embedded once
// (cached by chunk hash), plus one embedding per question. Nothing is sent to
// Azure. Tokens are estimated from characters (no tokenizer for this model is
// installed), so the result is a range, not a measurement.
//
//   pnpm exec tsx scripts/estimate-embedding-cost.ts -- --index <full corpus index> \
//     --datasets data/eval/full-corpus-dev-3.eval.json,data/eval/full-corpus-dev-4.eval.json

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: {
    index: { type: 'string' },
    datasets: { type: 'string' },
    candidates: { type: 'string', default: '50' },
    // Azure retail price API, text-embedding-3-large-regional (the deployment
    // is Standard, i.e. regional), eastus, INR per 1,000 tokens, effective
    // 2025-09-01, read 2026-12-04.
    'inr-per-1k-tokens': { type: 'string', default: '0.0133' },
    // Deployment quota: 30 (thousand tokens per minute).
    'tokens-per-minute': { type: 'string', default: '30000' },
    out: { type: 'string' },
  },
});
if (!values.index || !values.datasets) throw new Error('--index and --datasets are required');
const git = gitState();
assertTraceable(values.out, git);

const retriever = new CorpusIndexRetriever(values.index, 'estimate');
const chunks = new Map<string, number>();
let questions = 0;
let questionCharacters = 0;
let perQuestionCharacters = 0;
for (const path of values.datasets.split(',')) {
  for (const item of (await loadLegalEvalDataset(path)).cases) {
    questions += 1;
    questionCharacters += item.question.length;
    const evidence = await retriever.search({
      question: item.question,
      legalCategory: 'all',
      jurisdiction: 'India',
      resultLimit: Number(values.candidates),
    });
    for (const entry of evidence) {
      chunks.set(entry.chunkId, entry.text.length);
      perQuestionCharacters += entry.text.length;
    }
  }
}
const characters = [...chunks.values()].reduce((sum, value) => sum + value, 0) + questionCharacters;
// English prose averages about 4 characters per token; statute text with
// numbers, section marks and Hindi fragments tokenizes worse, so 3 is the
// pessimistic end.
const tokens = { low: Math.round(characters / 4), high: Math.round(characters / 3) };
const price = Number(values['inr-per-1k-tokens']);
const inr = (count: number) => Math.round(((count * price) / 1_000) * 100) / 100;
const uncachedPerQuestion = {
  low: Math.round(perQuestionCharacters / questions / 4),
  high: Math.round(perQuestionCharacters / questions / 3),
};
const report = {
  label: 'estimate, not a measurement',
  generatedAt: new Date().toISOString(),
  codeRevision: git.revision,
  workingTreeDirty: git.dirty,
  indexSha256: await sha256File(values.index),
  datasets: values.datasets.split(','),
  questions,
  candidatesPerQuestion: Number(values.candidates),
  uniqueCandidateChunks: chunks.size,
  characters,
  estimatedTokens: tokens,
  priceInrPer1kTokens: price,
  estimatedCostInr: { low: inr(tokens.low), high: inr(tokens.high) },
  minutesAtQuota: {
    low: Math.round((tokens.low / Number(values['tokens-per-minute'])) * 10) / 10,
    high: Math.round((tokens.high / Number(values['tokens-per-minute'])) * 10) / 10,
  },
  servingWithoutCache: {
    tokensPerQuestion: uncachedPerQuestion,
    inrPerQuestion: { low: inr(uncachedPerQuestion.low), high: inr(uncachedPerQuestion.high) },
    secondsOfQuotaPerQuestion: {
      low: Math.round((uncachedPerQuestion.low / Number(values['tokens-per-minute'])) * 60),
      high: Math.round((uncachedPerQuestion.high / Number(values['tokens-per-minute'])) * 60),
    },
  },
};
if (values.out) await writeFile(values.out, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));
