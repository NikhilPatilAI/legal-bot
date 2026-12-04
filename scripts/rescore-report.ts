import { readFile, writeFile } from 'node:fs/promises';
import { DatabaseSync } from 'node:sqlite';
import { parseArgs } from 'node:util';

import { AcceptedDocuments } from '../src/rag/evaluation/accepted-documents.js';
import type { LegalEvalCase } from '../src/rag/evaluation/legal-eval-dataset.js';
import type { PipelineCaseResult } from '../src/rag/evaluation/pipeline-eval.js';
import { assertTraceable, gitState, sha256File } from '../src/rag/evaluation/report-provenance.js';
import { wilson } from '../src/rag/evaluation/statistics.js';

// Rescores a saved evaluation report with the current version-family rule,
// offline: no system or model is run again. The answers, citations and facts
// are the saved ones; only the set of accepted documents is recomputed. Because
// the report is read after its results were known, the output is a second
// look, never a blind score.
//
//   pnpm exec tsx scripts/rescore-report.ts -- --report docs/results/heldout-4-final-azure.json \
//     --dataset data/eval/full-corpus-heldout-4.eval.json --index <full corpus index> \
//     --out docs/results/heldout-4-second-look-scorer-fix.json

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: {
    report: { type: 'string' },
    dataset: { type: 'string' },
    index: { type: 'string' },
    out: { type: 'string' },
  },
});
if (!values.report || !values.dataset || !values.index)
  throw new Error('--report, --dataset and --index are required');
const git = gitState();
assertTraceable(values.out, git);

const report = JSON.parse(await readFile(values.report, 'utf8')) as {
  minimumConfidence?: number;
  runs: Array<{ label: string; cases: PipelineCaseResult[] }>;
};
const dataset = JSON.parse(await readFile(values.dataset, 'utf8')) as { cases: LegalEvalCase[] };
const byId = new Map(dataset.cases.map((item) => [item.id, item]));
const accepted = new AcceptedDocuments(new DatabaseSync(values.index, { readOnly: true }));

interface Scored {
  id: string;
  answered: boolean;
  lowConfidence: boolean;
  confidence: number | null;
  strict: boolean;
  rescored: boolean;
  strictDraft: boolean;
  rescoredDraft: boolean;
}

const scored: Scored[] = [];
for (const item of report.runs[0]!.cases) {
  if (item.expectAbstention) continue;
  const testCase = byId.get(item.id);
  if (!testCase) throw new Error(`Case ${item.id} is not in the dataset`);
  const locator = testCase.provenance?.locators[0];
  if (!locator) throw new Error(`Case ${item.id} has no sampled-document locator`);
  const sampledDocument = locator.split(',')[0]!;
  const widened = new Set(accepted.for(sampledDocument, testCase.expectedFacts));
  for (const documentId of testCase.acceptableDocuments)
    if (!widened.has(documentId))
      throw new Error(`${item.id}: the new rule drops accepted document ${documentId}`);
  const cites = item.citedDocuments.some((documentId) => widened.has(documentId));
  const answered = !item.abstained && item.errorCode === null;
  scored.push({
    id: item.id,
    answered,
    lowConfidence: item.lowConfidence,
    confidence: item.confidence,
    strict: answered && item.acceptableDocumentCited === true && item.factCoverage === 1,
    rescored: answered && cites && item.factCoverage === 1,
    strictDraft:
      item.lowConfidence &&
      item.suppressedDraftDocumentCited === true &&
      item.suppressedDraftFactCoverage === 1,
    rescoredDraft: item.lowConfidence && cites && item.suppressedDraftFactCoverage === 1,
  });
}

const answered = scored.filter((item) => item.answered);
const lowConfidence = scored.filter((item) => item.lowConfidence);
const share = (count: number, n: number) => ({
  count,
  n,
  rate: n === 0 ? null : count / n,
  wilson95: wilson(count, n),
});
const count = (items: Scored[], key: keyof Scored) => items.filter((item) => item[key]).length;
// Precision if the confidence threshold had been 0: every verified draft shown.
const drafts = scored.filter((item) => item.answered || item.lowConfidence);
const atZero = (key: 'strict' | 'rescored') =>
  drafts.filter((item) =>
    item.answered ? item[key] : item[key === 'strict' ? 'strictDraft' : 'rescoredDraft'],
  ).length;

const output = {
  label: 'second look, scorer fix',
  generatedAt: new Date().toISOString(),
  codeRevision: git.revision,
  workingTreeDirty: git.dirty,
  method:
    'Offline rescoring of a saved report. Answers, citations and fact checks are unchanged; accepted documents are recomputed with src/rag/retrieval/version-family.ts (every version of the sampled instrument whose text states all the facts). The new rule only adds accepted documents; the script fails if it would drop one.',
  source: { report: values.report, sha256: await sha256File(values.report) },
  dataset: { path: values.dataset, sha256: await sha256File(values.dataset) },
  indexSha256: await sha256File(values.index),
  thresholdUsedInRun: report.minimumConfidence ?? null,
  answerable: scored.length,
  answered: answered.length,
  precision: {
    strictBlind: share(count(answered, 'strict'), answered.length),
    secondLookScorerFix: share(count(answered, 'rescored'), answered.length),
  },
  fullyCorrectOverAllAnswerable: {
    strictBlind: share(count(answered, 'strict'), scored.length),
    secondLookScorerFix: share(count(answered, 'rescored'), scored.length),
  },
  sourcesOnlyDraftsFullyCorrect: {
    strictBlind: share(count(lowConfidence, 'strictDraft'), lowConfidence.length),
    secondLookScorerFix: share(count(lowConfidence, 'rescoredDraft'), lowConfidence.length),
  },
  replayAtThresholdZero: {
    strictBlind: share(atZero('strict'), drafts.length),
    secondLookScorerFix: share(atZero('rescored'), drafts.length),
  },
  changedCases: scored
    .filter((item) => item.strict !== item.rescored || item.strictDraft !== item.rescoredDraft)
    .map((item) => ({
      id: item.id,
      shown: item.answered,
      confidence: item.confidence,
      strict: item.answered ? item.strict : item.strictDraft,
      rescored: item.answered ? item.rescored : item.rescoredDraft,
    })),
};
if (values.out) await writeFile(values.out, `${JSON.stringify(output, null, 2)}\n`);
console.log(JSON.stringify({ ...output, changedCases: output.changedCases.length }, null, 2));
