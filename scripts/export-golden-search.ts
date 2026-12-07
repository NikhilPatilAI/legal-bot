import { existsSync, readFileSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';

import { CorpusIndexRetriever } from '../src/rag/retrieval/corpus-index-retriever.js';

// Records the index retriever's results for every development question, so
// the Python port can be checked against it. The indexes are not in the
// repository, so the output goes to reports/ (not committed).
//
//   pnpm exec tsx scripts/export-golden-search.ts

const files = [
  'full-corpus-dev-3.eval.json',
  'full-corpus-dev-4.eval.json',
  'full-corpus.eval.json',
  'sample-corpus.eval.json',
  'companies-act-2013.eval.json',
];
const questions = new Set<string>();
for (const file of files)
  for (const item of (
    JSON.parse(readFileSync(`data/eval/${file}`, 'utf8')) as { cases: Array<{ question: string }> }
  ).cases)
    questions.add(item.question);

const configurations = {
  default: {},
  main: { namedScope: false, fallback: null },
  a: { multiArea: true },
  r1: { versionFamilies: 'instrument' as const },
};

await mkdir('reports', { recursive: true });
for (const [name, path] of [
  ['sample', 'data/index/legal-bot.sqlite'],
  ['full', 'data/index/full-corpus-index.sqlite'],
] as const) {
  if (!existsSync(path)) continue;
  const results: Array<Record<string, unknown>> = [];
  for (const [configuration, options] of Object.entries(configurations)) {
    const retriever = new CorpusIndexRetriever(path, 'golden', options);
    for (const question of questions)
      for (const resultLimit of [6, 12]) {
        const evidence = await retriever.search({
          question,
          legalCategory: 'all',
          jurisdiction: 'India',
          resultLimit,
        });
        results.push({
          configuration,
          question,
          resultLimit,
          evidence: evidence.map((item) => [
            item.chunkId,
            item.sectionIdentifier,
            item.score,
            item.officialSourceUrl ?? null,
          ]),
        });
      }
  }
  await writeFile(`reports/golden-search-${name}.json`, `${JSON.stringify(results)}\n`);
  console.log(`${name}: ${results.length} searches over ${questions.size} questions`);
}
