import { readFile, writeFile } from 'node:fs/promises';
import { DatabaseSync } from 'node:sqlite';
import { parseArgs } from 'node:util';

import { loadLegalEvalDataset } from '../src/rag/evaluation/legal-eval-dataset.js';
import { factPresent, type PipelineCaseResult } from '../src/rag/evaluation/pipeline-eval.js';
import { assertTraceable, gitState, sha256File } from '../src/rag/evaluation/report-provenance.js';
import { wilson } from '../src/rag/evaluation/statistics.js';
import { answerConfidence, type RagEvidence } from '../src/rag/rag-service.js';
import { DeterministicClaimVerifier } from '../src/rag/verification/claim-verifier.js';

// Replays the drafts a saved Azure run withheld through this revision's
// verifier, with the exact evidence recorded for each, and redraws the
// risk-coverage table over several dev reports at once. Answers the run
// showed keep their recorded confidence and score. No model calls. Dev only:
// used to choose the confidence threshold.
//
//   pnpm exec tsx scripts/replay-withheld.ts -- --index <full corpus index> \
//     --runs docs/results/dev-3-azure-branch.json:data/eval/full-corpus-dev-3.eval.json,...

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: {
    index: { type: 'string' },
    runs: { type: 'string' },
    'target-precision': { type: 'string', default: '0.95' },
    out: { type: 'string' },
  },
});
if (!values.index || !values.runs) throw new Error('--index and --runs are required');
const git = gitState();
assertTraceable(values.out, git);

const database = new DatabaseSync(values.index, { readOnly: true });
const chunk = database.prepare(
  'SELECT chunk_id, document_id, title, page_start, page_end, text FROM corpus_chunks WHERE chunk_id = ?',
);
const verifier = new DeterministicClaimVerifier();
const candidates: Array<{ id: string; confidence: number; correct: boolean; replayed: boolean }> =
  [];
let answerable = 0;
const sources: Array<{ report: string; sha256: string; dataset: string }> = [];
for (const pair of values.runs.split(',')) {
  const [reportPath, datasetPath] = pair.split(':') as [string, string];
  sources.push({ report: reportPath, sha256: await sha256File(reportPath), dataset: datasetPath });
  const report = JSON.parse(await readFile(reportPath, 'utf8')) as {
    runs: Array<{
      cases: Array<
        PipelineCaseResult & {
          verification: { draft?: string; evidenceChunkIds?: string[] } | null;
        }
      >;
    }>;
  };
  const cases = new Map(
    (await loadLegalEvalDataset(datasetPath)).cases.map((item) => [item.id, item]),
  );
  for (const item of report.runs[0]!.cases) {
    if (item.expectAbstention) continue;
    answerable += 1;
    if (!item.abstained && item.errorCode === null && item.confidence !== null) {
      candidates.push({
        id: item.id,
        confidence: item.confidence,
        correct: item.acceptableDocumentCited === true && item.factCoverage === 1,
        replayed: false,
      });
      continue;
    }
    const draft = item.verification?.draft;
    const ids = item.verification?.evidenceChunkIds;
    if (!draft || !ids) continue;
    const evidence: RagEvidence[] = ids.map((id) => {
      const row = chunk.get(id) as {
        chunk_id: string;
        document_id: string;
        title: string;
        page_start: number;
        page_end: number;
        text: string;
      };
      return {
        chunkId: row.chunk_id,
        documentId: row.document_id,
        title: row.title,
        authority: 'index',
        sectionIdentifier: `Page ${row.page_start}`,
        sectionHeading: null,
        pageStart: row.page_start,
        pageEnd: row.page_end,
        officialSourceUrl: null,
        effectiveDate: null,
        retrievalDate: 'replay',
        sha256: 'replay',
        legalStatus: 'unknown',
        text: row.text,
        score: 1,
      };
    });
    const result = await verifier.verify(draft, evidence);
    const withheld =
      result.claimCount > 0 &&
      (result.contradictedClaimCount > 0 ||
        result.unverifiedCitationCount > 0 ||
        result.unverifiedQuotationCount > 0 ||
        result.supportedClaimRate < 0.5);
    if (withheld) continue;
    const testCase = cases.get(item.id)!;
    const documents = new Set(evidence.map((entry) => entry.documentId));
    candidates.push({
      id: item.id,
      confidence: answerConfidence(draft, result),
      correct:
        testCase.acceptableDocuments.some((id) => documents.has(id)) &&
        testCase.expectedFacts.every((fact) => factPresent(draft, fact)),
      replayed: true,
    });
  }
}

const table = [];
for (let step = 0; step <= 20; step += 1) {
  const threshold = step / 20;
  const shown = candidates.filter((item) => item.confidence >= threshold - 1e-9);
  const correct = shown.filter((item) => item.correct).length;
  table.push({
    threshold,
    answered: shown.length,
    correct,
    precision: shown.length ? correct / shown.length : null,
    coverage: shown.length / answerable,
    wilson95: wilson(correct, shown.length),
  });
}
const target = Number(values['target-precision']);
const chosen = table.find((row) => row.answered > 0 && (row.precision ?? 0) >= target) ?? null;
const output = {
  generatedAt: new Date().toISOString(),
  codeRevision: git.revision,
  workingTreeDirty: git.dirty,
  indexSha256: await sha256File(values.index),
  sources,
  rule: `lowest threshold with pooled dev precision >= ${target}`,
  answerable,
  verifiedDrafts: candidates.length,
  replayedDraftsNowPassing: candidates.filter((item) => item.replayed).length,
  table,
  chosenThreshold: chosen?.threshold ?? null,
};
if (values.out) await writeFile(values.out, `${JSON.stringify(output, null, 2)}\n`);
console.log(JSON.stringify({ ...output, table: undefined }, null, 2));
for (const row of table)
  console.log(
    `${row.threshold.toFixed(2)}  answered ${row.answered}  correct ${row.correct}  precision ${row.precision === null ? '-' : (100 * row.precision).toFixed(0) + '%'}  coverage ${(100 * row.coverage).toFixed(0)}%`,
  );
