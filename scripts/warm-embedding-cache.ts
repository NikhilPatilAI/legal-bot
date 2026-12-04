import { writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';

import { createMeteredAzureEmbedder } from '../src/rag/generation/azure-openai.js';
import { loadLegalEvalDataset } from '../src/rag/evaluation/legal-eval-dataset.js';
import { assertTraceable, gitState, sha256File } from '../src/rag/evaluation/report-provenance.js';
import { CorpusIndexRetriever } from '../src/rag/retrieval/corpus-index-retriever.js';
import {
  createEmbeddingScorer,
  FileVectorCache,
  textKey,
} from '../src/rag/retrieval/embedding-scorer.js';

// Embeds, with Azure OpenAI, every candidate page the default retriever
// returns for the given questions, and the questions themselves, into the
// on-disk cache used by the embedding rerank. Billable. Stops before a batch
// would take the measured spend over --max-inr, and keeps under the
// deployment's tokens-per-minute quota. Records the tokens Azure reported.
//
//   set -a && . ./.env && set +a
//   pnpm exec tsx scripts/warm-embedding-cache.ts -- --index <full corpus index> \
//     --datasets data/eval/full-corpus-dev-3.eval.json,data/eval/full-corpus-dev-4.eval.json \
//     --max-inr 50 --out docs/results/dev-embedding-spend.json

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: {
    index: { type: 'string' },
    datasets: { type: 'string' },
    candidates: { type: 'string', default: '50' },
    cache: { type: 'string', default: 'data/cache/embeddings-text-embedding-3-large-1024.jsonl' },
    'max-inr': { type: 'string', default: '50' },
    // Same list price as scripts/estimate-embedding-cost.ts.
    'inr-per-1k-tokens': { type: 'string', default: '0.0133' },
    'tokens-per-minute': { type: 'string', default: '30000' },
    'batch-size': { type: 'string', default: '8' },
    out: { type: 'string' },
  },
});
if (!values.index || !values.datasets) throw new Error('--index and --datasets are required');
const { AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_EMBEDDING_DEPLOYMENT, AZURE_OPENAI_API_VERSION } =
  process.env;
if (!AZURE_OPENAI_ENDPOINT || !AZURE_OPENAI_EMBEDDING_DEPLOYMENT || !AZURE_OPENAI_API_VERSION)
  throw new Error('Set AZURE_OPENAI_ENDPOINT, _EMBEDDING_DEPLOYMENT and _API_VERSION');
const git = gitState();
assertTraceable(values.out, git);

const retriever = new CorpusIndexRetriever(values.index, 'warm-cache');
const texts: string[] = [];
for (const path of values.datasets.split(','))
  for (const item of (await loadLegalEvalDataset(path)).cases) {
    texts.push(item.question);
    for (const entry of await retriever.search({
      question: item.question,
      legalCategory: 'all',
      jurisdiction: 'India',
      resultLimit: Number(values.candidates),
    }))
      texts.push(entry.text);
  }
const unique = [...new Set(texts)];
const cache = new FileVectorCache(values.cache);
const missing = unique.filter((text) => !cache.get(textKey(text)));
console.log(`${unique.length} distinct texts, ${missing.length} not yet embedded`);

const embed = createMeteredAzureEmbedder({
  openAiEndpoint: AZURE_OPENAI_ENDPOINT,
  embeddingDeployment: AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
  openAiApiVersion: AZURE_OPENAI_API_VERSION,
});
const scorer = createEmbeddingScorer(embed, cache, { batchSize: Number(values['batch-size']) });
const price = Number(values['inr-per-1k-tokens']);
const maxInr = Number(values['max-inr']);
const perMinute = Number(values['tokens-per-minute']) * 0.9;
const spent = () => (scorer.tokensUsed() * price) / 1_000;
const window: Array<{ at: number; tokens: number }> = [];
const started = Date.now();
let stoppedForBudget = false;
const batchSize = Number(values['batch-size']);
for (let start = 0; start < missing.length; start += batchSize) {
  const batch = missing.slice(start, start + batchSize);
  // Characters / 3 over-estimates tokens for this text, so pacing errs safe.
  const expected = Math.ceil(batch.reduce((sum, text) => sum + text.length, 0) / 3);
  if (spent() + (expected * price) / 1_000 > maxInr) {
    stoppedForBudget = true;
    break;
  }
  for (;;) {
    const now = Date.now();
    while (window[0] && now - window[0].at > 60_000) window.shift();
    const used = window.reduce((sum, item) => sum + item.tokens, 0);
    if (used + expected <= perMinute || window.length === 0) break;
    await new Promise((resume) => setTimeout(resume, 60_000 - (now - window[0]!.at) + 250));
  }
  const before = scorer.tokensUsed();
  await scorer.embedMissing(batch);
  window.push({ at: Date.now(), tokens: scorer.tokensUsed() - before });
  if ((start / batchSize) % 25 === 0)
    console.log(
      `${Math.min(start + batchSize, missing.length)}/${missing.length} texts, ${scorer.tokensUsed()} tokens, INR ${spent().toFixed(2)}`,
    );
}

const report = {
  label: 'measured spend (tokens reported by Azure)',
  generatedAt: new Date().toISOString(),
  codeRevision: git.revision,
  workingTreeDirty: git.dirty,
  indexSha256: await sha256File(values.index),
  datasets: values.datasets.split(','),
  deployment: AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
  candidatesPerQuestion: Number(values.candidates),
  distinctTexts: unique.length,
  embeddedThisRun: missing.length,
  tokens: scorer.tokensUsed(),
  priceInrPer1kTokens: price,
  costInr: Math.round(spent() * 100) / 100,
  maxInr,
  stoppedForBudget,
  minutes: Math.round(((Date.now() - started) / 60_000) * 10) / 10,
};
if (values.out) await writeFile(values.out, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));
