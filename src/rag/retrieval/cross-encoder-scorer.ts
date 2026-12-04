import type { PassageScorer } from './reranking-retriever.js';

// A local cross-encoder (ms-marco MiniLM-L6, int8 ONNX) run with
// transformers.js: no service and no network at query time. The library is a
// dev dependency used for the rerank experiment, so it is imported only when
// this scorer is created. Model files are read from data/models/ (fetched once
// with network access allowed; see docs/EVALUATION.md).

export interface CrossEncoderOptions {
  model?: string;
  cacheDir?: string;
  batchSize?: number;
  allowDownload?: boolean;
}

export async function createCrossEncoderScorer(
  options: CrossEncoderOptions = {},
): Promise<PassageScorer> {
  const { AutoModelForSequenceClassification, AutoTokenizer, env } =
    await import('@huggingface/transformers');
  env.cacheDir = options.cacheDir ?? 'data/models';
  env.allowRemoteModels = options.allowDownload ?? false;
  const model = options.model ?? 'Xenova/ms-marco-MiniLM-L-6-v2';
  const tokenizer = await AutoTokenizer.from_pretrained(model);
  const classifier = await AutoModelForSequenceClassification.from_pretrained(model, {
    dtype: 'int8',
  });
  const batchSize = options.batchSize ?? 32;
  return {
    async score(query, passages, signal) {
      const scores: number[] = [];
      for (let start = 0; start < passages.length; start += batchSize) {
        signal?.throwIfAborted();
        const batch = passages.slice(start, start + batchSize);
        const inputs = tokenizer(
          batch.map(() => query),
          { text_pair: [...batch], padding: true, truncation: true },
        );
        const { logits } = (await classifier(inputs)) as { logits: { data: Float32Array } };
        scores.push(...Array.from(logits.data));
      }
      return scores;
    },
  };
}
