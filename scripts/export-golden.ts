import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { DatabaseSync } from 'node:sqlite';

import { buildFtsQuery } from '../src/rag/retrieval/fts-query.js';
import {
  definedTermAsked,
  documentVersion,
  headingMatch,
  instrumentNames,
  textQuality,
} from '../src/rag/retrieval/corpus-index-retriever.js';
import { inferLegalCategories, inferLegalCategory } from '../src/rag/retrieval/legal-category.js';
import { instrumentFamilies, instrumentFamily } from '../src/rag/retrieval/version-family.js';
import { extractSection } from '../src/rag/rag-service.js';
import { factPresent } from '../src/rag/evaluation/pipeline-eval.js';
import {
  clauses,
  cleanStatuteText,
  contentTokens,
  extractCitedSections,
  extractClaims,
  extractNumbers,
  extractQuotations,
  isNegated,
  modality,
  pageNamesSection,
  substitutesTerm,
  verbatimCopy,
} from '../src/rag/verification/claim-verifier.js';

// Records what the TypeScript implementation returns for a fixed set of inputs,
// so the Python port can be checked against it function by function.
//
//   pnpm exec tsx scripts/export-golden.ts

const out = 'tests/golden';
await mkdir(out, { recursive: true });

// Inputs: every evaluation question and fact, plus statute text from the
// bundled Companies Act sections and the unseen-laws file.
const strings = new Set<string>();
for (const file of readdirSync('data/eval').filter((name) => name.endsWith('.eval.json')))
  for (const item of (
    JSON.parse(readFileSync(`data/eval/${file}`, 'utf8')) as {
      cases: Array<{ question: string; expectedFacts?: string[] }>;
    }
  ).cases) {
    strings.add(item.question);
    for (const fact of item.expectedFacts ?? []) strings.add(fact);
  }
const sections = JSON.parse(
  readFileSync('data/sections/companies-act-2013.sections.json', 'utf8'),
) as { chunks: Array<{ text: string }> };
const statute: string[] = [];
for (const chunk of sections.chunks.slice(0, 400)) statute.push(chunk.text);
const unseen = JSON.parse(readFileSync('data/eval/unseen-laws.sections.json', 'utf8')) as {
  acts: Array<{ sections: Array<{ text: string }> }>;
};
for (const act of unseen.acts)
  for (const section of act.sections.slice(0, 60)) statute.push(section.text);
for (const text of statute)
  for (const sentence of text.split(/(?<=[.;:])\s+/u))
    if (sentence.trim().length > 10) strings.add(sentence.trim());

const attempt = <T>(compute: () => T): T | { error: string } => {
  try {
    return compute();
  } catch (error) {
    return { error: (error as Error).message };
  }
};
const text = [...strings].map((input) => ({
  input,
  contentTokens: contentTokens(input),
  extractNumbers: extractNumbers(input),
  isNegated: isNegated(input),
  modality: modality(input),
  extractCitedSections: extractCitedSections(input),
  extractQuotations: extractQuotations(input),
  clauses: clauses(input),
  cleanStatuteText: cleanStatuteText(input),
  ftsAnd: attempt(() => buildFtsQuery(input, 'AND')),
  ftsOr: attempt(() => buildFtsQuery(input, 'OR')),
  legalCategory: inferLegalCategory(input) ?? null,
  legalCategories: inferLegalCategories(input),
  instrumentNames: instrumentNames(input),
  instrumentNamesParentheses: instrumentNames(input, { parentheses: true }),
  definedTermAsked: definedTermAsked(input),
  extractSection: extractSection(input),
  textQuality: textQuality(input),
  claims: extractClaims(input, 25),
}));
await writeFile(`${out}/text.json`, `${JSON.stringify(text)}\n`);

// Pairs: a claim against a statute passage.
const pairs: Array<Record<string, unknown>> = [];
for (const [index, passage] of statute.slice(0, 300).entries()) {
  const sentences = passage.split(/(?<=[.;:])\s+/u).filter((item) => item.length > 40);
  for (const claim of sentences.slice(0, 2)) {
    const words = new Set(claim.toLowerCase().match(/[a-z]{4,}/gu) ?? []);
    const variants = [
      claim,
      claim.replace(/\bshall\b/u, 'shall not'),
      claim.replace(/\bcompany\b/u, 'firm'),
    ];
    for (const variant of variants)
      pairs.push({
        index,
        claim: variant,
        passage,
        verbatimCopy: verbatimCopy(variant, [passage]),
        substitutesTerm: substitutesTerm(variant, passage),
        pageNamesSection: pageNamesSection(passage, String((index % 200) + 1)),
        headingMatch: headingMatch(passage, words),
      });
  }
}
await writeFile(`${out}/pairs.json`, `${JSON.stringify(pairs)}\n`);

// Fact matching on paraphrases.
const facts: Array<Record<string, unknown>> = [];
for (const file of ['full-corpus-dev-3.eval.json', 'full-corpus-dev-4.eval.json'])
  for (const item of (
    JSON.parse(readFileSync(`data/eval/${file}`, 'utf8')) as {
      cases: Array<{ question: string; expectedFacts?: string[] }>;
    }
  ).cases)
    for (const fact of item.expectedFacts ?? [])
      for (const answer of [item.question, `${item.question} ${fact}`, fact.toUpperCase()])
        facts.push({ answer, fact, present: factPresent(answer, fact) });
await writeFile(`${out}/facts.json`, `${JSON.stringify(facts)}\n`);

// Version families for every document title in an index.
const families = (path: string) => {
  const database = new DatabaseSync(path, { readOnly: true });
  const rows = database
    .prepare(
      'SELECT document_id AS documentId, title, relative_file_path AS path FROM corpus_documents ORDER BY document_id',
    )
    .all() as Array<{ documentId: string; title: string; path: string }>;
  const grouped = instrumentFamilies(rows);
  return rows.map((row) => ({
    ...row,
    documentVersion: documentVersion(row.title, row.path),
    instrumentFamily: instrumentFamily(row.title),
    instrumentFamilies: grouped.get(row.documentId),
  }));
};
await writeFile(
  `${out}/families-sample.json`,
  `${JSON.stringify(families('data/index/legal-bot.sqlite'))}\n`,
);
// The full index is private: its titles stay out of the repository.
if (existsSync('data/index/full-corpus-index.sqlite'))
  await writeFile(
    'reports/golden-families-full.json',
    `${JSON.stringify(families('data/index/full-corpus-index.sqlite'))}\n`,
  );
console.log(`text ${text.length}, pairs ${pairs.length}, facts ${facts.length}`);
