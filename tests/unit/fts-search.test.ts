import { DatabaseSync } from 'node:sqlite';

import { afterAll, describe, expect, it } from 'vitest';

import { FtsSearch } from '../../src/rag/retrieval/fts-search.js';

// Synthetic corpus (not law). Rowids of the two tables are deliberately out of
// step, as they are in the full index, and many texts repeat so scores tie.
const database = new DatabaseSync(':memory:');
database.exec(`
  CREATE TABLE corpus_chunks (chunk_id TEXT PRIMARY KEY, document_id TEXT, title TEXT, authority TEXT,
    legal_category TEXT, page_start INTEGER, page_end INTEGER, text TEXT, content_kind TEXT,
    effective_date TEXT, final_pdf_url TEXT, official_landing_url TEXT, source_sha256 TEXT);
  CREATE VIRTUAL TABLE corpus_chunks_fts USING fts5(chunk_id UNINDEXED, title, text, authority, legal_category, document_type);
`);
const WORDS = ['notice', 'member', 'penalty', 'return', 'director', 'auditor', 'tax', 'appeal'];
const CATEGORIES = ['gst', 'sebi', 'companies'];
let seed = 12345;
const next = (n: number) => {
  seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
  return (seed >>> 8) % n;
};
const chunks = Array.from({ length: 400 }, (_, index) => {
  const length = [6, 25, 60, 120][next(4)]!;
  const words = Array.from({ length }, () => WORDS[next(WORDS.length)]!);
  return {
    id: `chunk_${index}`,
    document: `doc_${next(12)}`,
    title: `${WORDS[next(WORDS.length)]} rules`,
    category: CATEGORIES[next(CATEGORIES.length)]!,
    kind: next(10) === 0 ? 'metadata_only' : 'page_text',
    // Every fifth text repeats an earlier one exactly, so scores tie.
    text: index % 5 === 4 ? '' : words.join(' '),
  };
});
chunks.forEach((chunk, index) => {
  if (!chunk.text) chunk.text = chunks[Math.max(0, index - 4)]!.text;
});
const insertChunk = database.prepare(
  "INSERT INTO corpus_chunks VALUES (?, ?, ?, 'a', ?, 1, 1, ?, ?, NULL, NULL, NULL, 's')",
);
const insertFts = database.prepare(
  "INSERT INTO corpus_chunks_fts (chunk_id, title, text, authority, legal_category, document_type) VALUES (?, ?, ?, 'a', ?, NULL)",
);
for (const chunk of [...chunks].reverse())
  insertChunk.run(chunk.id, chunk.document, chunk.title, chunk.category, chunk.text, chunk.kind);
for (const chunk of chunks) insertFts.run(chunk.id, chunk.title, chunk.text, chunk.category);

// The query the retriever used before: joins and scores every match.
const reference = (match: string, where: string, value: string, limit: number) =>
  (
    database
      .prepare(
        `SELECT c.chunk_id, bm25(corpus_chunks_fts, 0, 6, 1, 0.5, 0.5, 0.5)
           + CASE WHEN c.content_kind = 'metadata_only' THEN 20 WHEN length(c.text) < 120 THEN 20 WHEN length(c.text) < 300 THEN 8 ELSE 0 END AS score
         FROM corpus_chunks_fts JOIN corpus_chunks c ON c.chunk_id = corpus_chunks_fts.chunk_id
         WHERE corpus_chunks_fts MATCH ? AND ${where}
         ORDER BY score, corpus_chunks_fts.rowid LIMIT ?`,
      )
      .all(match, value, limit) as Array<{ chunk_id: string; score: number }>
  ).map((row) => [row.chunk_id, row.score]);

const QUERIES = [
  '"notice"* OR "member"*',
  '"penalty"* AND "return"*',
  '"director"* OR "auditor"* OR "tax"* OR "appeal"*',
  '"rules"*',
  '"absent"*',
];

afterAll(() => database.close());

describe('FtsSearch', () => {
  // A starting depth of 1 forces every expansion step; the default rarely expands.
  for (const depth of [1, 7, 2_000])
    for (const limit of [1, 5, 36])
      it(`returns exactly the rows and scores of the full join (depth ${depth}, limit ${limit})`, () => {
        const search = new FtsSearch(database, depth);
        for (const match of QUERIES) {
          for (const category of CATEGORIES)
            expect(
              search.general(match, category, limit).map((row) => [row.chunk_id, row.score]),
            ).toEqual(reference(match, 'c.legal_category = ?', category, limit));
          expect(
            search.general(match, null, limit).map((row) => [row.chunk_id, row.score]),
          ).toEqual(reference(match, '? IS NOT NULL', 'any', limit));
        }
      });

  it('searches several legal categories at once', () => {
    const search = new FtsSearch(database, 1);
    for (const match of QUERIES)
      expect(
        search.general(match, ['gst', 'sebi'], 9).map((row) => [row.chunk_id, row.score]),
      ).toEqual(
        reference(
          match,
          'c.legal_category IN (SELECT value FROM json_each(?))',
          JSON.stringify(['gst', 'sebi']),
          9,
        ),
      );
  });

  it('restricts a scoped search to the named documents', () => {
    const search = new FtsSearch(database, 1);
    for (const match of QUERIES)
      for (const documents of [['doc_3'], ['doc_1', 'doc_7'], []])
        expect(search.scoped(match, documents, 9).map((row) => [row.chunk_id, row.score])).toEqual(
          reference(
            match,
            'c.document_id IN (SELECT value FROM json_each(?))',
            JSON.stringify(documents),
            9,
          ),
        );
  });
});
