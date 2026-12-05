import type { DatabaseSync } from 'node:sqlite';

import { instrumentFamilies } from '../retrieval/version-family.js';

// The documents an answer may cite to count as right: every version of the
// sampled instrument whose text states all the expected facts. Computed
// mechanically, so the author never chooses which documents count.

export class AcceptedDocuments {
  private readonly families: ReadonlyMap<string, string>;
  private readonly documentText: ReturnType<DatabaseSync['prepare']>;
  private readonly texts = new Map<string, string>();

  constructor(database: DatabaseSync) {
    this.families = instrumentFamilies(
      database
        .prepare('SELECT document_id AS documentId, title FROM corpus_documents')
        .all() as Array<{
        documentId: string;
        title: string;
      }>,
    );
    this.documentText = database.prepare('SELECT text FROM corpus_chunks WHERE document_id = ?');
  }

  familyOf(documentId: string): string | undefined {
    return this.families.get(documentId);
  }

  /** Sorted ids of the accepted documents. */
  for(sampledDocumentId: string, facts: readonly string[]): string[] {
    const family = this.families.get(sampledDocumentId);
    if (family === undefined) throw new Error(`Unknown document ${sampledDocumentId}`);
    const wanted = facts.map(normalize);
    return [...this.families]
      .filter(([, other]) => other === family)
      .map(([documentId]) => documentId)
      .filter((documentId) => {
        const text = this.text(documentId);
        return wanted.every((fact) => text.includes(fact));
      })
      .sort();
  }

  private text(documentId: string): string {
    let text = this.texts.get(documentId);
    if (text === undefined) {
      text = normalize(
        (this.documentText.all(documentId) as Array<{ text: string }>)
          .map((chunk) => chunk.text)
          .join('\n'),
      );
      this.texts.set(documentId, text);
    }
    return text;
  }
}

// As scripts/build-heldout-3.ts always compared facts with text.
export function normalize(text: string): string {
  return text
    .normalize('NFKC')
    .toLocaleLowerCase('en-US')
    .replace(/[‘’]/gu, "'")
    .replace(/[“”]/gu, '"')
    .replace(/\s+/gu, ' ');
}
