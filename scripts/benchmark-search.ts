import { writeFile } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

import { loadLegalEvalDataset } from '../src/rag/evaluation/legal-eval-dataset.js';
import { assertTraceable, gitState, sha256File } from '../src/rag/evaluation/report-provenance.js';
import type { RagRetriever } from '../src/rag/rag-service.js';
import { CorpusIndexRetriever } from '../src/rag/retrieval/corpus-index-retriever.js';

// Compares search latency with another revision's retriever on the same
// questions, interleaved in one process (the order alternates), because timings
// from separate runs on a laptop are not comparable. Also checks that both
// return the same chunks with the same scores. No model calls.
//
//   mkdir -p reports/main-src && git archive main src | tar -x -C reports/main-src
//   pnpm exec tsx scripts/benchmark-search.ts -- --baseline reports/main-src \
//     --baseline-revision $(git rev-parse main) --index data/index/full-corpus-index.sqlite \
//     --dataset data/eval/full-corpus-dev-3.eval.json

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: {
    baseline: { type: 'string' },
    'baseline-revision': { type: 'string' },
    index: { type: 'string' },
    dataset: { type: 'string', default: 'data/eval/full-corpus-dev-3.eval.json' },
    rounds: { type: 'string', default: '3' },
    budget: { type: 'string', default: '6' },
    out: { type: 'string' },
  },
});
if (!values.baseline || !values['baseline-revision'] || !values.index)
  throw new Error('--baseline, --baseline-revision and --index are required');
const git = gitState();
assertTraceable(values.out, git);

type Retriever = RagRetriever & { warmUp(): Promise<number> };
const { CorpusIndexRetriever: Baseline } = (await import(
  pathToFileURL(resolve(values.baseline, 'src/rag/retrieval/corpus-index-retriever.ts')).href
)) as { CorpusIndexRetriever: new (path: string, indexedAt: string) => Retriever };

const dataset = await loadLegalEvalDataset(values.dataset);
const questions = dataset.cases.filter((item) => !item.expectAbstention);
const before: Retriever = new Baseline(values.index, 'benchmark');
const after: Retriever = new CorpusIndexRetriever(values.index, 'benchmark');
await before.warmUp();
await after.warmUp();

const timings = { before: [] as number[], after: [] as number[] };
let identical = 0;
for (let round = 0; round < Number(values.rounds); round += 1)
  for (const [index, item] of questions.entries()) {
    const run = async (retriever: Retriever, into: number[]) => {
      const started = performance.now();
      const results = await retriever.search({
        question: item.question,
        legalCategory: 'all',
        jurisdiction: 'India',
        resultLimit: Number(values.budget),
      });
      into.push(performance.now() - started);
      return JSON.stringify(results.map((result) => [result.chunkId, result.score]));
    };
    const results: string[] = [];
    const order = [
      [before, timings.before],
      [after, timings.after],
    ] as const;
    for (const [retriever, into] of (index + round) % 2 ? order : [...order].reverse())
      results.push(await run(retriever, into));
    if (results[0] === results[1]) identical += 1;
  }

const percentile = (items: readonly number[], p: number) =>
  Math.round(
    [...items].sort((left, right) => left - right)[
      Math.max(0, Math.ceil((p / 100) * items.length) - 1)
    ]!,
  );
const summary = (items: readonly number[]) => ({
  p50: percentile(items, 50),
  p95: percentile(items, 95),
  max: Math.round(Math.max(...items)),
});
const report = {
  generatedAt: new Date().toISOString(),
  codeRevision: git.revision,
  workingTreeDirty: git.dirty,
  baselineRevision: values['baseline-revision'],
  dataset: { path: values.dataset, sha256: await sha256File(values.dataset) },
  indexSha256: await sha256File(values.index),
  config: { rounds: Number(values.rounds), resultLimit: Number(values.budget) },
  questions: questions.length,
  searches: timings.after.length,
  identicalResultsAndScores: identical,
  fasterThanBaseline: timings.after.filter((value, index) => value < timings.before[index]!).length,
  latencyMs: { baseline: summary(timings.before), current: summary(timings.after) },
};
if (values.out) await writeFile(values.out, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));
