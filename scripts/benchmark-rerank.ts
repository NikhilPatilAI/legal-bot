import { writeFile } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';
import { parseArgs } from 'node:util';

import { loadLegalEvalDataset } from '../src/rag/evaluation/legal-eval-dataset.js';
import { assertTraceable, gitState, sha256File } from '../src/rag/evaluation/report-provenance.js';
import { wilson } from '../src/rag/evaluation/statistics.js';
import type { RagRetriever } from '../src/rag/rag-service.js';
import { CorpusIndexRetriever } from '../src/rag/retrieval/corpus-index-retriever.js';
import { createCrossEncoderScorer } from '../src/rag/retrieval/cross-encoder-scorer.js';
import { createAzureEmbeddingScorer } from '../src/rag/retrieval/embedding-scorer.js';
import { RerankingRetriever } from '../src/rag/retrieval/reranking-retriever.js';

// Retrieval-only comparison of BM25 (the default router and filters) with BM25
// followed by the local cross-encoder over the top candidates. For each
// answerable dev question: is an accepted document at rank 1, and within the
// top k, and how long did the search take. Both run in one process, order
// alternating. No model calls, no cost.
//
//   pnpm exec tsx scripts/benchmark-rerank.ts -- --index <full corpus index> \
//     --datasets data/eval/full-corpus-dev-3.eval.json,data/eval/full-corpus-dev-4.eval.json \
//     --out docs/results/dev-rerank-retrieval.json

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: {
    index: { type: 'string' },
    datasets: { type: 'string' },
    'index-built-at': { type: 'string', default: '2026-09-02T11:52:00.000Z' },
    top: { type: 'string', default: '5' },
    candidates: { type: 'string', default: '50' },
    // cross-encoder (local MiniLM) or embeddings (Azure, cached on disk).
    scorer: { type: 'string', default: 'cross-encoder' },
    out: { type: 'string' },
  },
});
if (!values.index || !values.datasets) throw new Error('--index and --datasets are required');
const git = gitState();
assertTraceable(values.out, git);

const top = Number(values.top);
const bm25 = new CorpusIndexRetriever(values.index, values['index-built-at']);
await bm25.warmUp();
const embeddings = values.scorer === 'embeddings' ? await createAzureEmbeddingScorer() : null;
const reranked = new RerankingRetriever(bm25, embeddings ?? (await createCrossEncoderScorer()), {
  candidates: Number(values.candidates),
  // Whole pages for embeddings: the model reads up to 8,191 tokens.
  ...(embeddings ? { windowCharacters: 10_000 } : {}),
});
const arms: Array<[string, RagRetriever]> = [
  ['bm25', bm25],
  ['bm25+rerank', reranked],
];

const report: Record<string, unknown> = {
  generatedAt: new Date().toISOString(),
  codeRevision: git.revision,
  workingTreeDirty: git.dirty,
  indexSha256: await sha256File(values.index),
  config: {
    top,
    candidates: Number(values.candidates),
    model: embeddings
      ? `${process.env.AZURE_OPENAI_EMBEDDING_DEPLOYMENT} (1024 dimensions, cached)`
      : 'Xenova/ms-marco-MiniLM-L-6-v2 (int8)',
  },
  datasets: {},
};
const percentile = (items: number[], p: number) =>
  Math.round(
    [...items].sort((left, right) => left - right)[
      Math.max(0, Math.ceil((p / 100) * items.length) - 1)
    ] ?? 0,
  );
for (const path of values.datasets.split(',')) {
  const dataset = await loadLegalEvalDataset(path);
  const questions = dataset.cases.filter((item) => !item.expectAbstention);
  const tallies = Object.fromEntries(
    arms.map(([name]) => [
      name,
      { at1: 0, atK: 0, latency: [] as number[], perQuestion: [] as boolean[] },
    ]),
  );
  for (const [index, item] of questions.entries()) {
    const order = index % 2 ? arms : [...arms].reverse();
    for (const [name, retriever] of order) {
      const started = performance.now();
      const evidence = await retriever.search({
        question: item.question,
        legalCategory: 'all',
        jurisdiction: 'India',
        resultLimit: top,
      });
      const tally = tallies[name]!;
      tally.latency.push(performance.now() - started);
      const accepted = new Set(item.acceptableDocuments);
      if (evidence[0] && accepted.has(evidence[0].documentId)) tally.at1 += 1;
      const hit = evidence.some((entry) => accepted.has(entry.documentId));
      if (hit) tally.atK += 1;
      tally.perQuestion.push(hit);
    }
  }
  (report.datasets as Record<string, unknown>)[path] = {
    sha256: await sha256File(path),
    questions: questions.length,
    arms: Object.fromEntries(
      Object.entries(tallies).map(([name, tally]) => [
        name,
        {
          rightDocumentAt1: { count: tally.at1, wilson95: wilson(tally.at1, questions.length) },
          [`rightDocumentAt${top}`]: {
            count: tally.atK,
            wilson95: wilson(tally.atK, questions.length),
          },
          searchLatencyMs: {
            p50: percentile(tally.latency, 50),
            p95: percentile(tally.latency, 95),
          },
        },
      ]),
    ),
  };
}
report.embeddingTokensBilled = embeddings?.tokensUsed() ?? null;
if (values.out) await writeFile(values.out, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report.datasets, null, 2));
