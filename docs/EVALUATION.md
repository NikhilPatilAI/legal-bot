# Evaluation

The goal is to measure the whole answer pipeline honestly, not a demo. Every number below comes from a file in [`docs/results/`](results). From December 2026 every saved result is refused unless the code is committed, and records the git revision, the dataset sha256 and the index sha256.

## Implementation: TypeScript results, Python code

The results on this page were measured with the first implementation, written in TypeScript, at the revisions each result file records. The code is now Python. The TypeScript code is in the git history; `src/` is the same at commit `f3db331` as on `main`.

**Parity.** The Python code is tested for equal output against outputs recorded from the TypeScript code; wall-clock fields (latency, timestamps) are excluded. The record is [`python-port-parity.json`](results/python-port-parity.json): 30 of 30 golden tests pass, run from commit `4b7fdea`. They cover 1,720 searches (215 questions × 4 router configurations × 2 result limits) and 400 full answers on the sample index, the same on the private full index, 222 answers in Companies Act sections mode, the claim verifier benchmark, both no-model evaluation reports (64 and 25 cases), version families for all 5,082 full-index documents, and 5,780 recorded outputs of the text functions (tokens, numbers, negation, modality, routing).

**PDF extraction is the one known difference.** pdf.js was replaced by pypdf. Plain pypdf output joined raised footnote markers to the next word ("date1", "2[section", "]119in"): 140 such tokens on the 353 sample pages, against 5 in the pdf.js text. With that output, the sample evaluation (4 bundled Acts, 14 answerable questions + 11 refusals) cited the right document for 13 of 14 questions instead of 14 of 14 and withheld one answer (none with pdf.js text), because the verifier read "119in" as a number missing from the source; refusals stayed 11 of 11 ([`sample-index-pdfjs-text-python.json`](results/sample-index-pdfjs-text-python.json), [`sample-index-pypdf-text-python.json`](results/sample-index-pypdf-text-python.json)). The extractor now adds a space where the baseline shifts inside a line, and changes nothing else. On the 353 sample pages that leaves 5 glued tokens, raises the median word-sequence similarity to the pdf.js page text from 0.9970 to 1.0000, and moves no page further from pdf.js (146 closer, 207 unchanged; [`pdf-text-baseline-spacing.json`](results/pdf-text-baseline-spacing.json)). The failing case pointed to the cause; the spacing rule was set once and checked against the pdf.js page text, not tuned on the evaluation. On an index rebuilt with it, the sample evaluation's accuracy metrics equal the pdf.js run: right document 14 of 14, 0 answers withheld, refusals 11 of 11, fact coverage 0.5. 5 of 25 cases still differ from the pdf.js run, 4 only in answer wording and 1 in its sixth cited page ([`sample-index-pypdf-spaced-text-python.json`](results/sample-index-pypdf-spaced-text-python.json)). The parity test for the sample index still rebuilds it from recorded pdf.js page text. The private full-corpus index behind every full-corpus result was built from pdf.js text; an index rebuilt with pypdf would have to be measured again.

**Latency: the Python code was slower; after a fix it is close.** Both implementations ran the dev-3 and dev-4 questions on the same full-corpus index and laptop, with the deterministic extract composer (no model calls), in 3 rounds whose order alternated. That is 151 questions, each timed 3 times per implementation around one service call. Python took p50 668 ms, p95 1,600 ms and max 2,573 ms; TypeScript took p50 402 ms, p95 1,234 ms and max 5,093 ms (453 timings each). Per question, the median over rounds was 1.62 times slower in Python (10th–90th percentile 1.30–2.80), and Python was faster on 0 of 151 questions. Answers and citations were identical in every run for all 151 ([`python-vs-typescript-latency.json`](results/python-vs-typescript-latency.json)). Profiling (a diagnosis, not a recorded measurement) showed both versions running the same search statements with similar SQLite time, so the gap was Python code: the verifier re-extracted numbers from every evidence passage for every claim with Python's regex engine, and text-quality checks collected single-character matches one by one. Number extraction is now cached by text and whole matches are collected with findall; neither changes any output. Measured again the same way, the per-question median ratio is 1.04 (10th–90th percentile 0.80–1.60), Python is faster on 66 of 151 questions, and answers and citations are still identical for all 151 ([`python-vs-typescript-latency-after-caching.json`](results/python-vs-typescript-latency-after-caching.json)). The laptop was busier during that run (TypeScript p50 941 ms against 402 ms in the first), so only the side-by-side ratios compare across the two runs, not the absolute times. The Azure answer latencies below (held-out-4, held-out-5) and the search speed figures come from the TypeScript code; they were not measured again, because that would reuse frozen test sets and paid model calls.

## Protocol

**End-to-end.** Each case runs through the real `LegalRagService.query`: scope checks, retrieval, composition, verification and abstention. The composer never sees the expected facts.

**Random sampling, not hand-picking.** Sets are built from a **seeded random sample of provisions** in the 5,082-PDF corpus (`scripts/sample_provisions.py`). Sentences are excluded only by fixed rules written before the questions:

| Rule | Excluded when the sampled sentence …                                                                   |
| ---- | ------------------------------------------------------------------------------------------------------ |
| E1   | is an amendment instruction (substituted, inserted, omitted, rescinded) or an amendment's commencement |
| E2   | is cut by footnote text or garbled                                                                     |
| E3   | cannot stand alone as a question (table or form fragment, "abovementioned")                            |
| E4   | duplicates a provision already selected                                                                |

Each expected fact must occur **verbatim** in the sampled page (`scripts/build_heldout_set.py` fails otherwise). Accepted documents are computed mechanically: every version of the same instrument whose text contains all the facts (`legal_bot/evaluation/accepted_documents.py`). The samples reproduce byte for byte from their seeds.

**Sets.**

| Set            | Seed     | Answerable + refusals | Use                                  |
| -------------- | -------- | --------------------- | ------------------------------------ |
| dev-3          | 7        | 31 + 10               | tuning                               |
| dev-4          | 20261204 | 70 + 40               | tuning (router, reranker, threshold) |
| held-out-3     | 20260929 | 89 + 15               | seen (September)                     |
| held-out-4     | 20260930 | 94 + 15               | seen (September)                     |
| **held-out-5** | 20261201 | **98 + 15**           | **frozen test, run once per system** |

**Who wrote the questions.** dev-4 and held-out-5 were drafted by an AI subagent that saw only the sampled sentences, the drafting rules and dev-3's style, never the code or any results. The author reviewed held-out-5 and approved it unchanged. The dataset files of dev-3, held-out-3 and held-out-4 mark every case `ai_source_verified`; an earlier version of this page said the author wrote them. The verifier's paraphrase items were drafted by an AI assistant (their files say so). Nothing is lawyer-reviewed: facts describe the indexed text, not verified current law.

**Look labels.** A result is _blind_ only on the first run of a frozen set. Any later run or rescoring is a _second look_.

**Scoring.** _Right document:_ an accepted document is cited. _Facts:_ the expected fact appears verbatim, or at least 80% of its content words match with every number exact. _Fully correct:_ both. _Withheld:_ the verifier blocked the draft. _Refusal correct:_ an out-of-scope question was declined. _Precision_ = fully correct ÷ answers shown; _coverage_ = answers shown ÷ answerable questions.

## 1. Held-out-5: main against this branch (headline)

Frozen on 2026-12-05 before any run ([`heldout-5-freeze.json`](results/heldout-5-freeze.json), dataset sha256 `e4e17e06…`, pushed before the runs). The sample was drawn on 2026-12-04 and set aside unread before dev-4 was drawn ([`heldout-5-reservation.json`](results/heldout-5-reservation.json)). The two systems and their settings were committed before running ([`heldout-5-run-plan.json`](results/heldout-5-run-plan.json)). Each ran once, with Azure OpenAI `gpt-5-6-luna`, 6 passages and a 60 s deadline.

| Held-out-5, 98 answerable + 15 refusals | main `a9eed3a`, threshold 0.70           | this branch, threshold 0  |
| --------------------------------------- | ---------------------------------------- | ------------------------- |
| **Fully correct over all 98**           | 40 (41%, CI 32–51%)                      | **57 (58%, CI 48–67%)**   |
| Precision when answering                | 40 of 47 (85%, CI 72–93%)                | 57 of 65 (88%, CI 78–94%) |
| Coverage                                | 47 of 98 (48%)                           | 65 of 98 (66%)            |
| Declined                                | 22 (18 by the router)                    | 9 (6 by the router)       |
| Withheld by the verifier                | 19                                       | 24                        |
| Sources only (low confidence)           | 10, of which 9 list an accepted document | 0 (selection off)         |
| Out-of-scope refusals                   | 15 of 15                                 | 15 of 15                  |
| Latency, all 113 cases: p50 / p95 / max | 3.8 s / 11.4 s / 31.5 s                  | 2.7 s / 4.5 s / 5.7 s     |
| Model cost                              | ₹7.65                                    | ₹3.29 (see note)          |

Files: [`heldout-5-main-azure.json`](results/heldout-5-main-azure.json), [`heldout-5-branch-azure.json`](results/heldout-5-branch-azure.json). CI = 95% Wilson interval.

**Paired, same 98 questions.** The branch is fully correct on 21 questions main misses and misses 4 that main gets (exact McNemar p = 0.001). Answers shown and wrong: 8 for the branch, 7 for main.

**Reading it.**

- The gain is coverage, not precision: precision intervals overlap (72–93% vs 78–94%).
- The branch withholds more (24 vs 19): the stricter verifier also blocks some correct answers.
- Its cost is not comparable: it ran right after main, and most of its input tokens were served from the prompt cache main's run had filled.
- Neither system's precision rises with the threshold on this set (main: 84% at 0, 85% at 0.70, 85% at 0.85; branch: 88% at 0, 88% at 0.70). See section 5.

## 2. Claim verifier

`uv run python scripts/evaluate_claim_verifier.py --partitions dev,test,unseen`. Real statute sentences are perturbed into false claims. Verbatim sentences, correctly cited sentences and AI-drafted paraphrases are the true claims. **Unseen laws** (LLP Act, Trade Marks Act, FEMA, CGST Act) were never used for tuning; their items are frozen by hash before each round.

Original kinds: negation flipped, a number changed, "shall" → "may", a wrong or invented section, "without exception" against a proviso. **Swap kinds (added 2026-12-04):** one legal term swapped for its counterpart while negation, numbers, modality and citations stay intact: entity (private company → public company), actor (Board of Directors → auditor), condition (before → after), scope (listed → unlisted). A swap is used only if the new term is absent from the source passage.

| Unseen laws (blind)                  | Before the swap rule       | After (one run)                    |
| ------------------------------------ | -------------------------- | ---------------------------------- |
| Swapped claims accepted              | 115 of 121 (95%)           | **10 of 121 (8.3%, CI 4.6–14.5%)** |
| … entity / actor / condition / scope | 19/19, 48/49, 22/24, 26/29 | 1/19, 6/49, 0/24, 3/29             |
| Original falsified claims accepted   | 6 of 706 (0.8%)            | 4 of 706 (0.6%, CI 0.2–1.4%)       |
| True claims rejected                 | 6 of 362 (1.7%)            | 7 of 362 (1.9%, CI 0.9–3.9%)       |
| AI-drafted paraphrases accepted      | 21 of 24                   | 20 of 24                           |

Files: [`claim-verifier-swaps-baseline.json`](results/claim-verifier-swaps-baseline.json), [`claim-verifier-swaps-after.json`](results/claim-verifier-swaps-after.json); freezes [`verifier-unseen-freeze.json`](results/verifier-unseen-freeze.json) and [`verifier-unseen-freeze-2.json`](results/verifier-unseen-freeze-2.json).

Companies Act test partition (tuning data): swapped claims accepted 298 → 6 of 304; true claims rejected 2 → 4 of 488.

**The swap rule (`verbatim_substitution`).** A claim that copies the matched source span (at least 80% of its words, aligned on 5-letter stems) but replaces a short run of meaningful words with words not taken from the span is not supported. Pronoun referents, prepositions, restated obligations, spelling variants and reordering are allowed. It first marked such claims _contradicted_; on the Azure dev runs that alone withheld 11 of 101 real answers, mostly faithful ones ("SEBI" for "the Board", "12% per annum" for "twelve per cent"). It now marks them _unsupported_, which lowers confidence and withholds only when fewer than half the claims are supported. The benchmark numbers are the same either way: an item counts as accepted only if every claim is supported (checked on the Companies Act partitions).

**Limits.** It only catches near-copies: a swapped term inside a loose paraphrase is not caught. It rejects true synonyms ("give" for "furnish", "pass" for "elapse"). Item counts per kind are small (19 to 49), so intervals are wide.

Earlier rounds, still valid for the original kinds: on the Companies Act, false acceptance 4.9% → 0.6% (50 → 6 of 1,022) and false rejection 0.8% → 0.4% (4 → 2 of 488) ([`claim-verifier-benchmark.json`](results/claim-verifier-benchmark.json)).

## 3. Phase 1: search, router, scorer (dev only)

**Search speed.** An OR query over a long question matched most of the corpus (median 84,569 of 92,658 chunks), and the old query joined every match to its text. Matches are now ranked inside FTS5 and only the best are joined; the depth grows until no unseen row could enter the results. On dev-3 (31 questions × 3 rounds, interleaved in one process) both versions returned the same chunks and scores in 93 of 93 searches; p50 2,764 → 631 ms, p95 10,518 → 1,258 ms, max 29,787 → 1,638 ms ([`dev-3-search-latency.json`](results/dev-3-search-latency.json)).

**Deadline.** SQLite is synchronous, so the deadline timer could not fire during a search. A September dev-3 refusal took 330,553 ms under a 60,000 ms deadline and was reported as a normal answer ([`dev-3-azure-confidence.json`](results/dev-3-azure-confidence.json)). The service now checks the clock after search and after verification: an overrun is a timeout, and no model call starts after it. One statement can still run past the deadline.

**Router.** Every older dev set had 0 router declines, so a new dev set, dev-4, was built. Configurations compared on dev-4 with the free extract composer ([`dev-4-router-comparison.json`](results/dev-4-router-comparison.json)):

| dev-4, 70 answerable + 40 refusals                            | Fully correct | Refusals |
| ------------------------------------------------------------- | ------------- | -------- |
| main's keyword router                                         | 35            | 33       |
| A0: a named instrument in the index passes the guard          | 37            | 33       |
| A0 + A: all matching areas, not just the first                | 37            | 33       |
| **A0 + B: whole-index fallback when BM25's best score ≤ -40** | **38**        | 33       |
| A0 + newest-version filter on the new families                | 38 (+4, −1)   | 33       |

A0 + B was chosen (fully correct, then refusals). Router A added nothing. The newest-version change lost 3 and gained 1 on dev-3, so it was rejected. Two narrow scope checks were then added: foreign registries (USPTO, EUIPO, Companies House, HMRC, ACRA, ASIC) and questions about a particular case's outcome, a filing's status or today's figures. Final dev check ([`dev-4-phase1-final.json`](results/dev-4-phase1-final.json)): dev-4 35 → 38 of 70 (+3, −0; exact McNemar p = 0.25), refusals 39 of 40 for both; dev-3 16 of 31 for both, refusals 10 of 10.

Negative results kept: reading instrument names with parentheses for ranking (not just scope) changed 5 dev-3 answers and lost 2 (16 → 14 of 31). Router B's threshold rests on 3 dev examples. A learned router (C) was not built.

**Scorer: version families.** The accepted-documents rule split one instrument into many families (the CGST Rules had 8: date prefixes, "Part A", "as amended" in file names). `legal_bot/retrieval/version_family.py` groups them and keeps forms (Part B), state GST Rules and same-name Acts of other years apart. Over all 5,082 documents it merges 11 families and splits none. Held-out-5 and dev-4 were built with it.

## 4. Phase 2: rerankers (dev only, negative)

BM25 returns 50 candidates; a reranker keeps the top 5. Measured on dev-3 + dev-4 (101 answerable questions), interleaved with plain BM25:

|                                  | BM25   | + MiniLM cross-encoder (local) | + Azure embeddings (cached)    |
| -------------------------------- | ------ | ------------------------------ | ------------------------------ |
| Right document at rank 1         | **69** | 60                             | 59                             |
| Right document in top 5          | **91** | 83                             | 86                             |
| Fully correct (extract composer) | 57     | 57 (+15, −15)                  | 61 (+20, −16; p = 0.62)        |
| Search p50, dev-4                | 2.3 s* | 21.4 s                         | 0.4 s with every vector cached |

\* Measured in the same run as the cross-encoder, which competes for CPU; the embeddings run measured BM25 at 0.4 s.

Files: [`dev-rerank-retrieval.json`](results/dev-rerank-retrieval.json), [`dev-embedding-rerank-retrieval.json`](results/dev-embedding-rerank-retrieval.json), [`dev-3-rerank-pipeline.json`](results/dev-3-rerank-pipeline.json), [`dev-4-rerank-pipeline.json`](results/dev-4-rerank-pipeline.json), [`dev-3-embedding-rerank-pipeline.json`](results/dev-3-embedding-rerank-pipeline.json), [`dev-4-embedding-rerank-pipeline.json`](results/dev-4-embedding-rerank-pipeline.json).

Embedding every dev candidate cost ₹30.88 (2,321,680 tokens; Azure Monitor), including duplicate work by a first run that kept running after it was stopped ([`dev-embedding-spend-total.json`](results/dev-embedding-spend-total.json)). Serving without a cache would need about 20,000–26,000 tokens, ₹0.26–0.35 and 40–53 seconds of quota per question ([`dev-embedding-cost-estimate.json`](results/dev-embedding-cost-estimate.json), an estimate). BM25 stays the default; both rerankers remain behind a flag. This replaces the earlier 14-question comparison on the 4-Act sample corpus (BM25 14/14, hybrid 13/14 right document).

## 5. Selective answering

Each verified answer gets a confidence score: `supported-claim share × mean evidence-match score of the supported claims`, halved when the answer hedges. Below a threshold the service returns the sources instead.

- **September.** On dev-3 (23 verified answers) the rule "lowest threshold with at least 95% dev precision" gave 0.70 (15 of 15). On held-out-4, precision rose from 83% at 0 to 89% at 0.70 (52/63 → 41/46), at 49% coverage. The intervals overlap; the threshold gave up 11 correct answers to remove 6 wrong ones.
- **December.** On dev-3 + dev-4 pooled (101 answerable, 67 verified drafts; withheld drafts replayed offline), precision was about 88% at every useful threshold: 59/67 at 0, 37/42 at 0.70, 23/25 at 0.85 ([`dev-threshold-choice.json`](results/dev-threshold-choice.json)). The same rule gave 1.00 (3 of 101 answered). The author chose 0 before running held-out-5.
- **Held-out-5** agreed: precision did not rise with the threshold for either system (section 1).

The score is not discriminating enough at these sample sizes. Turning it off raised coverage without lowering measured precision.

## 6. Held-out-4 (September; seen)

Frozen 2026-09-30, run once with main's system ([`heldout-4-final-azure.json`](results/heldout-4-final-azure.json), ₹7.57).

| Held-out-4, 94 answerable + 15 refusals  | Result                                                                                        |
| ---------------------------------------- | --------------------------------------------------------------------------------------------- |
| Precision when answering (strict, blind) | **89%**: 41 of 46, CI 77–95%, **at 49% coverage**                                             |
| Fully correct over all 94                | 41 (44%)                                                                                      |
| Not answered                             | 17 sources only, 10 withheld, 21 declined (14 by the router, 7 by the model's own abstention) |
| Out-of-scope refusals                    | 15 of 15                                                                                      |
| Same run at threshold 0 (replayed)       | 52 of 63 (83%)                                                                                |
| Latency, all 109 cases                   | p50 4.3 s, p95 7.2 s, max 34.4 s (a refusal that only searched)                               |

**Second look, scorer fix** (offline, same saved answers; [`heldout-4-second-look-scorer-fix.json`](results/heldout-4-second-look-scorer-fix.json)): with the version-family fix, 3 of the 5 wrong answers cite another consolidation of the same law, giving 44 of 46 (96%, CI 85–99%) and 44 of 94 overall. This is a second look, never the headline.

**Timeouts.** Held-out-4 had 0 timeouts with the 60 s deadline; held-out-3 had 13 of 89 with the old 30 s deadline. These are different question sets, so this is not a before/after measurement on the same questions. Some of the slow cases were search, not the model (section 3).

The frozen held-out-4 file's review note says "seed 20260929"; its freeze record has the right seed, 20260930. The text was hard-coded in the builder and is now generated.

## 7. Held-out-3 and earlier (September; seen)

| Set                        | System              | Right document | Fully correct                        | Refusals |
| -------------------------- | ------------------- | -------------- | ------------------------------------ | -------- |
| Held-out-3, blind baseline | BM25, no model      | 61%            | 36/89                                | 15/15    |
| Held-out-3, final          | BM25, no model      | 69%            | 41/89                                | 15/15    |
| Held-out-3, final, blind   | BM25 + Azure OpenAI | 45%            | 38/89 (precision 38/44, 13 timeouts) | 15/15    |

Files: [`heldout-3-baseline-bm25-extract.json`](results/heldout-3-baseline-bm25-extract.json), [`heldout-3-final-bm25-extract.json`](results/heldout-3-final-bm25-extract.json), [`heldout-3-final-azure.json`](results/heldout-3-final-azure.json). Hand-written sets from before random sampling (Companies Act sections, full-corpus sets 1 and 2, the 4-Act sample corpus) are in the same folder; connected-provision recall on the Companies Act went 0 → 1.0 with graph expansion ([`companies-act-sections.json`](results/companies-act-sections.json)).

## Spend

December 2026: ₹30.88 for embeddings (Phase 2), ₹9.68 for the dev Azure runs, ₹10.94 for the two held-out-5 runs; about ₹51.50 in all. Model cost per question at list price is in each report's `modelUsage`.

## Known issues in the record

- Saved results before December 2026 were made from working trees with uncommitted changes, and each freeze was committed together with its result, so git alone cannot prove a September freeze preceded its run. From December, freezes were pushed before running.
- The index build time passed as `--index-built-at 2026-09-02T11:52:00.000Z` appears to be Indian time labelled as UTC. It is kept for comparability.
- Out-of-scope refusals are no longer all declined before any search: questions naming a non-existent section, and with router B questions with no legal area, run one search.

## Reproduce

```bash
uv sync && uv run legal-bot ingest
uv run python scripts/evaluate_claim_verifier.py --partitions dev,test,unseen
uv run python scripts/evaluate_legal_pipeline.py --split all
uv run python scripts/evaluate_legal_pipeline.py --corpus-mode index --dataset data/eval/sample-corpus.eval.json --split all
uv run python scripts/summarize_runs.py --report docs/results/heldout-5-branch-azure.json
uv run python scripts/record_parity.py --out docs/results/python-port-parity.json
```

The full-corpus runs need the private 5,082-PDF index (`--index <path> --index-built-at <iso>`); Azure runs add `--composer azure` with `AZURE_OPENAI_*` set. Each result file records its exact settings. A fresh `legal-bot ingest` builds the sample index with pypdf, so the sample evaluation gives the fixed pypdf numbers above ([`sample-index-pypdf-spaced-text-python.json`](results/sample-index-pypdf-spaced-text-python.json)), not the pdf.js ones.
