// Keeps evaluation sets disjoint. A provision counts as already used when an
// earlier sample took the same page, or a sentence that is the same or nearly
// the same. The second rule matters because the corpus holds several
// consolidations of one law: the same rule appears in many documents.

export interface SampledProvision {
  documentId: string;
  page: number;
  chunkId: string;
  sentence: string;
}

// Share of words two sentences have in common (Jaccard). A copy with one or two
// amended words stays above it; different provisions of one Act do not.
const SAME_PROVISION = 0.8;

export function usedProvisions(
  used: readonly SampledProvision[],
): (candidate: SampledProvision) => boolean {
  const pages = new Set(used.map((item) => `${item.documentId}|${item.page}`));
  const sentences = used.map((item) => words(item.sentence));
  return (candidate) => {
    if (pages.has(`${candidate.documentId}|${candidate.page}`)) return true;
    const tokens = words(candidate.sentence);
    return sentences.some((other) => jaccard(tokens, other) >= SAME_PROVISION);
  };
}

function words(sentence: string): Set<string> {
  return new Set(
    sentence
      .normalize('NFKC')
      .toLocaleLowerCase('en-US')
      .match(/[a-z0-9]{2,}/gu),
  );
}

function jaccard(left: ReadonlySet<string>, right: ReadonlySet<string>): number {
  if (left.size === 0 || right.size === 0) return 0;
  let shared = 0;
  for (const word of left) if (right.has(word)) shared += 1;
  return shared / (left.size + right.size - shared);
}
