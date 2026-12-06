import { readFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';

import type { PipelineCaseResult } from '../src/rag/evaluation/pipeline-eval.js';
import { exactMcNemar, wilson } from '../src/rag/evaluation/statistics.js';

// Prints the comparison table for every run in a saved pipeline report, so the
// numbers in the docs can be regenerated from the file:
//
//   pnpm exec tsx scripts/summarize-runs.ts -- --report docs/results/dev-4-router-comparison.json \
//     [--baseline index-main]
//
// With --baseline, each run is also compared with that run question by
// question: questions only one of them got fully correct, and the exact
// McNemar p-value.

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: { report: { type: 'string' }, baseline: { type: 'string' } },
});
if (!values.report) throw new Error('--report is required');
const report = JSON.parse(await readFile(values.report, 'utf8')) as {
  runs: Array<{ label: string; cases: PipelineCaseResult[] }>;
};

const WITHHELD = 'The drafted answer could not be verified';
const fullyCorrect = (item: PipelineCaseResult) =>
  !item.abstained &&
  item.errorCode === null &&
  item.acceptableDocumentCited === true &&
  item.factCoverage === 1;
const percentile = (items: number[], p: number) =>
  items.length === 0
    ? 0
    : [...items].sort((left, right) => left - right)[
        Math.max(0, Math.ceil((p / 100) * items.length) - 1)
      ]!;
const pct = (count: number, n: number) =>
  `${count}/${n} (${n ? Math.round((100 * count) / n) : 0}%)`;
const ci = (count: number, n: number) =>
  wilson(count, n)
    .map((value) => Math.round(100 * value))
    .join('-');

const baseline = report.runs.find((run) => run.label === values.baseline);
const rows = report.runs.map((run) => {
  const answerable = run.cases.filter((item) => !item.expectAbstention);
  const refusals = run.cases.filter((item) => item.expectAbstention);
  const answered = answerable.filter((item) => !item.abstained && item.errorCode === null);
  const correct = answerable.filter(fullyCorrect);
  const withheld = answerable.filter(
    (item) => item.abstained && item.answer.startsWith(WITHHELD),
  ).length;
  const lowConfidence = answerable.filter((item) => item.lowConfidence).length;
  const errors = answerable.filter((item) => item.errorCode !== null).length;
  const declined = answerable.filter((item) => item.abstained).length - withheld - lowConfidence;
  let paired = '';
  if (baseline && baseline !== run) {
    const before = new Map(baseline.cases.map((item) => [item.id, fullyCorrect(item)]));
    const gained = answerable.filter((item) => fullyCorrect(item) && !before.get(item.id)).length;
    const lost = answerable.filter((item) => !fullyCorrect(item) && before.get(item.id)).length;
    paired = ` | vs ${baseline.label}: +${gained} -${lost}, McNemar p=${exactMcNemar(gained, lost).toFixed(3)}`;
  }
  return (
    [
      run.label.padEnd(16),
      `fully correct ${pct(correct.length, answerable.length)}`,
      `precision ${pct(correct.length, answered.length)} CI ${ci(correct.length, answered.length)}%`,
      `declined ${declined}`,
      `withheld ${withheld}`,
      `sources-only ${lowConfidence}`,
      `errors ${errors}`,
      `refusals ${pct(refusals.filter((item) => item.abstained).length, refusals.length)}`,
      `p50 ${Math.round(
        percentile(
          run.cases.map((item) => item.latencyMs),
          50,
        ),
      )} ms`,
      `p95 ${Math.round(
        percentile(
          run.cases.map((item) => item.latencyMs),
          95,
        ),
      )} ms`,
    ].join(' | ') + paired
  );
});
console.log(rows.join('\n'));
