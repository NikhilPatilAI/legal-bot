import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';

import { assertTraceable, sha256File } from '../../src/rag/evaluation/report-provenance.js';

const revision = 'a'.repeat(40);

describe('assertTraceable', () => {
  it('accepts a saved result made from a committed, clean tree', () => {
    expect(() =>
      assertTraceable('docs/results/run.json', { revision, dirty: false }),
    ).not.toThrow();
  });

  it('rejects a saved result made from a tree with uncommitted changes', () => {
    expect(() => assertTraceable('docs/results/run.json', { revision, dirty: true })).toThrow(
      /uncommitted changes/u,
    );
  });

  it('rejects a saved result whose git state is unknown', () => {
    expect(() => assertTraceable('docs/results/run.json', { revision: null, dirty: null })).toThrow(
      /git revision/u,
    );
  });

  it('recognises docs/results however the path is written', () => {
    const state = { revision, dirty: true };
    expect(() => assertTraceable('docs\\results\\run.json', state)).toThrow();
    expect(() => assertTraceable(join(process.cwd(), 'docs/results/run.json'), state)).toThrow();
    expect(() => assertTraceable('reports/../docs/results/run.json', state)).toThrow();
  });

  it('leaves scratch reports outside docs/results alone', () => {
    expect(() => assertTraceable('reports/run.json', { revision, dirty: true })).not.toThrow();
    expect(() => assertTraceable(undefined, { revision: null, dirty: null })).not.toThrow();
  });
});

describe('sha256File', () => {
  it('hashes a file larger than one read buffer', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'legal-bot-hash-'));
    const path = join(directory, 'index.bin');
    const bytes = Buffer.alloc(5 * 1024 * 1024, 7);
    writeFileSync(path, bytes);
    expect(await sha256File(path)).toBe(createHash('sha256').update(bytes).digest('hex'));
    rmSync(directory, { recursive: true, force: true });
  });
});
