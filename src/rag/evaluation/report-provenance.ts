import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { relative, resolve } from 'node:path';

// A number in the docs must be traceable to the exact code that produced it.
// Reports saved under docs/results are therefore refused unless every change is
// committed; scratch reports elsewhere are not restricted.

export interface GitState {
  revision: string | null;
  // Uncommitted changes outside docs/results. Saved reports cannot change what
  // a run measures, so writing one must not block the next run.
  dirty: boolean | null;
}

export function gitState(): GitState {
  const git = (...args: string[]) => {
    try {
      return execFileSync('git', args, {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'ignore'],
      }).trim();
    } catch {
      return null;
    }
  };
  const status = git('status', '--porcelain', '--', '.', ':!docs/results');
  return { revision: git('rev-parse', 'HEAD'), dirty: status === null ? null : status.length > 0 };
}

export function assertTraceable(outPath: string | undefined, state: GitState): void {
  if (!outPath) return;
  const slashes = (path: string) => path.replace(/\\/gu, '/');
  const target = slashes(relative(process.cwd(), resolve(slashes(outPath))));
  if (!target.startsWith('docs/results/')) return;
  if (state.revision === null || state.dirty === null)
    throw new Error('A report in docs/results needs a known git revision');
  if (state.dirty)
    throw new Error(
      'A report in docs/results cannot be made with uncommitted changes; commit first or write to reports/',
    );
}

export async function sha256File(path: string): Promise<string> {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path, { highWaterMark: 4 * 1024 * 1024 }))
    hash.update(chunk as Buffer);
  return hash.digest('hex');
}
