import type { DatabaseSync } from 'node:sqlite';

// BM25 search over the corpus index.
//
// An OR query over a long question matches most of the corpus (a median of
// 84,569 of 92,658 chunks on dev-3). Joining every match to its text just to
// apply the short-chunk penalty took seconds. Instead the matches are ranked
// inside FTS5 first and only the best are joined. The depth grows until no
// unseen row could still enter the results, so the rows, scores and order are
// exactly those of the full join.

export interface IndexRow {
  chunk_id: string;
  document_id: string;
  title: string;
  authority: string;
  page_start: number;
  page_end: number;
  text: string;
  effective_date: string | null;
  final_pdf_url: string | null;
  official_landing_url: string | null;
  source_sha256: string;
  score: number;
}

export const ROW_COLUMNS = `c.chunk_id, c.document_id, c.title, c.authority, c.page_start, c.page_end, c.text,
             c.effective_date, c.final_pdf_url, c.official_landing_url, c.source_sha256`;

// BM25 over title (weight 6) and text (weight 1). Lower is better.
const BM25 = 'bm25(corpus_chunks_fts, 0, 6, 1, 0.5, 0.5, 0.5)';
// Metadata-only and very short chunks are pushed down. The penalty is never
// negative: a row's final score cannot be better than its BM25 score.
const PENALTY =
  "CASE WHEN c.content_kind = 'metadata_only' THEN 20 WHEN length(c.text) < 120 THEN 20 WHEN length(c.text) < 300 THEN 8 ELSE 0 END";

const DEPTH_GROWTH = 4;

interface RankedMatch {
  id: number;
  raw: number;
}

export class FtsSearch {
  private readonly best: ReturnType<DatabaseSync['prepare']>;
  private readonly bestInDocuments: ReturnType<DatabaseSync['prepare']>;
  private readonly lookup: ReturnType<DatabaseSync['prepare']>;
  private documentRows: ReadonlyMap<string, number[]> | null = null;

  constructor(
    private readonly database: DatabaseSync,
    private readonly initialDepth = 2_000,
  ) {
    this.best = database.prepare(`
      SELECT rowid AS id, ${BM25} AS raw FROM corpus_chunks_fts
      WHERE corpus_chunks_fts MATCH ? ORDER BY raw, id LIMIT ?
    `);
    // "+rowid" keeps FTS5 scanning matches instead of probing row by row.
    this.bestInDocuments = database.prepare(`
      SELECT rowid AS id, ${BM25} AS raw FROM corpus_chunks_fts
      WHERE corpus_chunks_fts MATCH ? AND +rowid IN (SELECT value FROM json_each(?))
    `);
    this.lookup = database.prepare(`
      SELECT f.rowid AS id, ${PENALTY} AS score, ${ROW_COLUMNS}
      FROM json_each(?) j
      CROSS JOIN corpus_chunks_fts f ON f.rowid = j.value
      CROSS JOIN corpus_chunks c ON c.chunk_id = f.chunk_id
      WHERE (? IS NULL OR c.legal_category IN (SELECT value FROM json_each(?)))
    `);
  }

  /** Best rows of the whole index, or of the given legal categories. */
  general(match: string, category: string | readonly string[] | null, limit: number): IndexRow[] {
    const categories =
      category === null
        ? null
        : JSON.stringify(typeof category === 'string' ? [category] : category);
    for (let depth = this.initialDepth; ; depth *= DEPTH_GROWTH) {
      const matches = this.best.all(match, depth) as unknown as RankedMatch[];
      const rows = this.rowsOf(matches, categories, limit);
      // Every match was considered, or no unseen row can beat the last result.
      const complete = matches.length < depth;
      if (complete || (rows.length === limit && rows[limit - 1]!.score < matches.at(-1)!.raw))
        return rows;
    }
  }

  /** Best rows of the given documents only. */
  scoped(match: string, documentIds: readonly string[], limit: number): IndexRow[] {
    const documentRows = this.rowsByDocument();
    const ids = documentIds.flatMap((id) => documentRows.get(id) ?? []);
    if (ids.length === 0) return [];
    const matches = this.bestInDocuments.all(
      match,
      JSON.stringify(ids),
    ) as unknown as RankedMatch[];
    return this.rowsOf(matches, null, limit);
  }

  /**
   * FTS row numbers of each document. The FTS table and corpus_chunks may number
   * their rows differently, so the link is made through chunk_id. Built once,
   * on first use or during warm-up: on a cold disk it reads much of the index.
   */
  rowsByDocument(): ReadonlyMap<string, number[]> {
    if (this.documentRows) return this.documentRows;
    const documentRows = new Map<string, number[]>();
    for (const row of this.database
      .prepare(
        'SELECT f.rowid AS id, c.document_id AS document FROM corpus_chunks_fts f JOIN corpus_chunks c ON c.chunk_id = f.chunk_id',
      )
      .all() as Array<{ id: number; document: string }>) {
      const rows = documentRows.get(row.document);
      if (rows) rows.push(row.id);
      else documentRows.set(row.document, [row.id]);
    }
    this.documentRows = documentRows;
    return documentRows;
  }

  private rowsOf(
    matches: readonly RankedMatch[],
    categories: string | null,
    limit: number,
  ): IndexRow[] {
    const raw = new Map(matches.map((item) => [item.id, item.raw]));
    return (
      this.lookup.all(JSON.stringify([...raw.keys()]), categories, categories) as unknown as Array<
        IndexRow & { id: number }
      >
    )
      .map(({ id, ...row }) => ({ id, row: { ...row, score: raw.get(id)! + row.score } }))
      .sort((left, right) => left.row.score - right.row.score || left.id - right.id)
      .slice(0, limit)
      .map((item) => item.row);
  }
}
