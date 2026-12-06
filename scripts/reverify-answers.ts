import { readFile, writeFile } from 'node:fs/promises';
import { DatabaseSync } from 'node:sqlite';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

import { assertTraceable, gitState, sha256File } from '../src/rag/evaluation/report-provenance.js';
import type { RagEvidence } from '../src/rag/rag-service.js';
import {
  DeterministicClaimVerifier,
  type AnswerVerificationReport,
  type AnswerVerifier,
} from '../src/rag/verification/claim-verifier.js';

// Re-verifies the answers a saved Azure run showed, with this revision's
// verifier and with another revision's, against the pages each answer cited.
// It measures how often a verifier change would withhold real model answers
// (false rejection on real output). No model calls. Dev reports only.
//
//   mkdir -p reports/main-src && git archive main src | tar -x -C reports/main-src
//   pnpm exec tsx scripts/reverify-answers.ts -- --report docs/results/dev-3-azure-confidence.json \
//     --index <full corpus index> --baseline reports/main-src --baseline-revision $(git rev-parse main)

const { values } = parseArgs({
  args: process.argv.slice(2).filter((argument) => argument !== '--'),
  options: {
    report: { type: 'string' },
    index: { type: 'string' },
    baseline: { type: 'string' },
    'baseline-revision': { type: 'string' },
    out: { type: 'string' },
  },
});
if (!values.report || !values.index || !values.baseline || !values['baseline-revision'])
  throw new Error('--report, --index, --baseline and --baseline-revision are required');
const git = gitState();
assertTraceable(values.out, git);

const { DeterministicClaimVerifier: BaselineVerifier } = (await import(
  pathToFileURL(resolve(values.baseline, 'src/rag/verification/claim-verifier.ts')).href
)) as { DeterministicClaimVerifier: new () => AnswerVerifier };

const database = new DatabaseSync(values.index, { readOnly: true });
const pageChunks = database.prepare(
  'SELECT chunk_id, document_id, title, page_start, page_end, text FROM corpus_chunks WHERE document_id = ? AND page_start = ?',
);
const report = JSON.parse(await readFile(values.report, 'utf8')) as {
  runs: Array<{
    cases: Array<{
      id: string;
      abstained: boolean;
      errorCode: string | null;
      expectAbstention: boolean;
      answer: string;
      citedDocuments: string[];
      retrievedSections: string[];
    }>;
  }>;
};
// The service's withhold policy (rag-service.ts).
const withheld = (result: AnswerVerificationReport) =>
  result.claimCount > 0 &&
  (result.contradictedClaimCount > 0 ||
    result.unverifiedCitationCount > 0 ||
    result.unverifiedQuotationCount > 0 ||
    result.supportedClaimRate < 0.5);

let answers = 0;
let baselineWithheld = 0;
let currentWithheld = 0;
const newlyWithheld: Array<{ id: string; claims: Array<{ claim: string; reasons: string[] }> }> =
  [];
for (const item of report.runs[0]!.cases) {
  if (item.abstained || item.errorCode || item.expectAbstention) continue;
  // The evidence is rebuilt from the cited documents and pages; the original
  // order and any uncited passages are not recorded, so this is approximate.
  const pages = new Set(
    item.retrievedSections.map((section) => Number(section.replace('PAGE ', ''))),
  );
  const evidence: RagEvidence[] = [];
  for (const documentId of item.citedDocuments)
    for (const page of pages)
      for (const row of pageChunks.all(documentId, page) as Array<{
        chunk_id: string;
        document_id: string;
        title: string;
        page_start: number;
        page_end: number;
        text: string;
      }>)
        evidence.push({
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
          retrievalDate: 'reverify',
          sha256: 'reverify',
          legalStatus: 'unknown',
          text: row.text,
          score: 1,
        });
  if (evidence.length === 0) continue;
  answers += 1;
  const before = withheld(await new BaselineVerifier().verify(item.answer, evidence));
  const current = await new DeterministicClaimVerifier().verify(item.answer, evidence);
  const after = withheld(current);
  baselineWithheld += Number(before);
  currentWithheld += Number(after);
  if (after && !before)
    newlyWithheld.push({
      id: item.id,
      claims: current.claims
        .filter((claim) => claim.status !== 'supported')
        .map((claim) => ({ claim: claim.text, reasons: claim.reasons })),
    });
}
const output = {
  generatedAt: new Date().toISOString(),
  codeRevision: git.revision,
  workingTreeDirty: git.dirty,
  baselineRevision: values['baseline-revision'],
  source: { report: values.report, sha256: await sha256File(values.report) },
  indexSha256: await sha256File(values.index),
  note: 'Answers the run showed, re-verified against the pages they cited. Evidence is rebuilt from citations, so both verifiers see the same approximate evidence; the baseline count includes withholds caused by that approximation.',
  answers,
  withheldByBaseline: baselineWithheld,
  withheldByCurrent: currentWithheld,
  newlyWithheld,
};
if (values.out) await writeFile(values.out, `${JSON.stringify(output, null, 2)}\n`);
console.log(
  JSON.stringify({ ...output, newlyWithheld: newlyWithheld.map((item) => item.id) }, null, 2),
);
