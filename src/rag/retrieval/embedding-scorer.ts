import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname } from 'node:path';

import { cosine } from './hybrid-retriever.js';
import type { PassageScorer } from './reranking-retriever.js';

// Rerank scorer that embeds the question and each candidate page and compares
// them by cosine similarity. Each distinct text is embedded once: vectors are
// cached by the sha256 of the text, in memory and optionally on disk, so a
// page is never paid for twice. The embedder reports the tokens it was billed
// for, so a run's cost is measured rather than estimated.

export interface EmbedResult {
  vectors: Float32Array[];
  tokens: number;
}
export type MeteredEmbedder = (texts: string[], signal?: AbortSignal) => Promise<EmbedResult>;

/** Vectors keyed by text hash; with a path, kept in a JSON-lines file. */
export class FileVectorCache {
  private readonly vectors = new Map<string, Float32Array>();

  constructor(private readonly path: string | null) {
    if (path && existsSync(path))
      for (const line of readFileSync(path, 'utf8').split('\n')) {
        if (!line) continue;
        const { key, vector } = JSON.parse(line) as { key: string; vector: string };
        // A small Buffer is a view into a shared pool: copy only its own bytes.
        const bytes = Buffer.from(vector, 'base64');
        this.vectors.set(
          key,
          new Float32Array(
            bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
          ),
        );
      }
  }

  get(key: string): Float32Array | undefined {
    return this.vectors.get(key);
  }

  set(key: string, vector: Float32Array): void {
    this.vectors.set(key, vector);
    if (!this.path) return;
    mkdirSync(dirname(this.path), { recursive: true });
    const bytes = Buffer.from(vector.buffer, vector.byteOffset, vector.byteLength);
    appendFileSync(this.path, `${JSON.stringify({ key, vector: bytes.toString('base64') })}\n`);
  }
}

export function textKey(text: string): string {
  return createHash('sha256').update(text).digest('hex');
}

export function createEmbeddingScorer(
  embed: MeteredEmbedder,
  cache: FileVectorCache,
  options: { batchSize?: number } = {},
): PassageScorer & { tokensUsed(): number; embedMissing(texts: string[]): Promise<void> } {
  const batchSize = options.batchSize ?? 16;
  let tokens = 0;
  const embedMissing = async (texts: string[], signal?: AbortSignal) => {
    const missing = [...new Set(texts)].filter((text) => !cache.get(textKey(text)));
    for (let start = 0; start < missing.length; start += batchSize) {
      const batch = missing.slice(start, start + batchSize);
      const result = await embed(batch, signal);
      tokens += result.tokens;
      batch.forEach((text, index) => cache.set(textKey(text), result.vectors[index]!));
    }
  };
  return {
    tokensUsed: () => tokens,
    embedMissing: (texts) => embedMissing(texts),
    async score(query, passages, signal) {
      await embedMissing([query, ...passages], signal);
      const question = cache.get(textKey(query))!;
      return passages.map((text) => cosine(question, cache.get(textKey(text))!));
    },
  };
}

export const EMBEDDING_CACHE = 'data/cache/embeddings-text-embedding-3-large-1024.jsonl';

/** Embedding scorer over Azure OpenAI with the shared on-disk cache. */
export async function createAzureEmbeddingScorer(
  cachePath = EMBEDDING_CACHE,
): Promise<ReturnType<typeof createEmbeddingScorer>> {
  const { AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_EMBEDDING_DEPLOYMENT, AZURE_OPENAI_API_VERSION } =
    process.env;
  if (!AZURE_OPENAI_ENDPOINT || !AZURE_OPENAI_EMBEDDING_DEPLOYMENT || !AZURE_OPENAI_API_VERSION)
    throw new Error('Set AZURE_OPENAI_ENDPOINT, _EMBEDDING_DEPLOYMENT and _API_VERSION');
  const { createMeteredAzureEmbedder } = await import('../generation/azure-openai.js');
  return createEmbeddingScorer(
    createMeteredAzureEmbedder({
      openAiEndpoint: AZURE_OPENAI_ENDPOINT,
      embeddingDeployment: AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
      openAiApiVersion: AZURE_OPENAI_API_VERSION,
    }),
    new FileVectorCache(cachePath),
  );
}
