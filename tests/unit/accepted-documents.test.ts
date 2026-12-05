import { DatabaseSync } from 'node:sqlite';

import { describe, expect, it } from 'vitest';

import { AcceptedDocuments } from '../../src/rag/evaluation/accepted-documents.js';

// Synthetic index (not law): three consolidations of one rule set, a state
// copy of the same text, and an unrelated document.
const database = new DatabaseSync(':memory:');
database.exec(`
  CREATE TABLE corpus_documents (document_id TEXT, title TEXT);
  CREATE TABLE corpus_chunks (chunk_id TEXT, document_id TEXT, text TEXT);
`);
const documents: Array<[string, string, string[]]> = [
  [
    'sampled',
    '15102020_CGST-Rules-2017-Part-A-Rules.pdf',
    ['Tax at eighteen per cent', 'applies to the supply.'],
  ],
  [
    'newer',
    'CGST Rules, 2017 as amended upto 01.01.2022 (Part-A Rules)',
    ['Tax at  EIGHTEEN per cent applies.'],
  ],
  ['older', 'cgst-rules-01july2017.pdf', ['Tax at twelve per cent applies.']],
  [
    'state',
    'Maharashtra Goods and Services Tax Rules, 2017.',
    ['Tax at eighteen per cent applies.'],
  ],
  ['other', 'Fixture circular', ['Tax at eighteen per cent applies.']],
];
for (const [id, title, pages] of documents) {
  database.prepare('INSERT INTO corpus_documents VALUES (?, ?)').run(id, title);
  pages.forEach((text, page) =>
    database.prepare('INSERT INTO corpus_chunks VALUES (?, ?, ?)').run(`${id}-${page}`, id, text),
  );
}
const accepted = new AcceptedDocuments(database);

describe('AcceptedDocuments', () => {
  it('accepts every version of the sampled instrument that states all the facts', () => {
    expect(accepted.for('sampled', ['eighteen per cent'])).toEqual(['newer', 'sampled']);
  });

  it('excludes a version whose text lacks a fact, and copies in other instruments', () => {
    const result = accepted.for('sampled', ['eighteen per cent']);
    expect(result).not.toContain('older');
    expect(result).not.toContain('state');
    expect(result).not.toContain('other');
  });

  it('matches facts across page breaks, case and spacing', () => {
    expect(accepted.for('sampled', ['per cent applies to the supply'])).toEqual(['sampled']);
  });
});
