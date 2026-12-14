# Decisions

One short record per key decision. Each gives the context, the options, the decision and what it costs. Numbers come from [`docs/results/`](results); the method is in [EVALUATION.md](EVALUATION.md).

## 1. BM25 first; embeddings and rerankers measured, not adopted

**Context.** Legal questions turn on exact tokens: section numbers, defined terms, periods. The corpus is 5,082 official PDFs (92,658 chunks).

**Options.** BM25 (SQLite FTS5) alone; BM25 plus embedding search merged with Reciprocal Rank Fusion; BM25 followed by a reranker over its top 50 candidates, either a local cross-encoder (MiniLM-L6) or Azure `text-embedding-3-large`.

**Decision.** BM25 alone. On dev-3 and dev-4 together (101 questions), rerankers put the right document first less often than BM25: 69 of 101 for BM25, 60 for the cross-encoder, 59 for embeddings. Fully correct answers did not change significantly (57 vs 57 and 57 vs 61 of 101). The cross-encoder made search about 10 times slower (dev-4 p50 2.3 s vs 21.4 s). Embeddings without a cache would cost about ₹0.26–0.35 and 40–53 seconds of quota per question at the current deployment.

**Consequences.** Paraphrased questions with no shared words remain a weak spot. Both rerankers stay behind a flag. I would revisit with a reranker trained on legal text, or if questions stop naming the instrument.

## 2. Deterministic claim verifier, not an LLM judge

**Context.** A legal answer that sounds right but changes "shall" to "may", a number, a section or a party must not reach the user.

**Options.** An LLM judge; an NLI model; a deterministic lexical verifier with targeted checks.

**Decision.** Deterministic verifier: it is free, takes milliseconds, gives the same result every time, and each rule has a test. It is measured with a perturbation benchmark on laws it was never tuned on (0.6% of falsified claims accepted after the swap rule, 4 of 706 original kinds; 10 of 121 swapped-term claims).

**Consequences.** It cannot judge meaning. It catches a swapped term only when the answer copies the source almost word for word, and it rejects true synonyms ("give" for "furnish"). On the held-out-5 run it withheld 24 of 98 answers, some of them correct.

## 3. Selective answering by confidence: kept as an option, off on held-out-5

**Context.** Each verified answer gets a confidence score. Below a threshold the user gets the official sources instead of the answer.

**Options.** A threshold chosen on dev (0.70 in September, from 23 dev answers); no threshold.

**Decision.** On 101 pooled dev answers precision was about 88% at every useful threshold, so a threshold only cost coverage. The pre-registered rule (lowest threshold with at least 95% dev precision) gave 1.00, which answers 3 of 101. I chose 0 before running held-out-5. Held-out-5 agreed: main's precision was about 85% at every threshold from 0 to 0.85.

**Consequences.** More answers are shown (65 of 98 vs 47 of 98 for main), with the same precision. The September result (precision 83% → 89% at 0.70) did not replicate on larger samples.

## 4. Frozen test sets, drafted blind, run once

**Context.** The author builds the system and writes the questions, so test results can leak into design.

**Options.** Hand-picked questions; one random set reused for tuning; seeded random samples with a frozen, hashed test set run once.

**Decision.** Seeded random samples of provisions. Tuning uses dev sets only. A test sample is drawn and set aside unread before the dev set is drawn. Its questions are drafted by a subagent that never sees the code or results, reviewed by the author, then frozen by hash and pushed before any run. Every saved result must come from committed code and records the revision, dataset hash and index hash.

**Consequences.** Smaller samples (98 answerable questions on held-out-5) and wider intervals. Facts are verbatim in the source but not lawyer-reviewed.

## 5. Router: keywords plus named instruments plus a gated fallback

**Context.** The legal-area router declined questions it had no keyword for, even when the question named an instrument in the index. Every older dev set had 0 router declines, so none could choose a router.

**Options.** Keyword list only (A, all matching areas instead of the first); A0, a named instrument in the index passes the guard; B, with no area, search the whole index if BM25's best score is strong enough (≤ -40); C, a learned TF-IDF classifier.

**Decision.** A0 + B, chosen on dev-4 (fully correct 35 → 38 of 70; refusals unchanged). A added nothing. C was not built: after A0, dev-4 had only 3 router declines left. Two narrow checks decline foreign registries (USPTO, EUIPO) and questions about a particular case's outcome or today's figures.

**Consequences.** B rests on three dev examples, and BM25 scores grow with question length, so a long out-of-scope question can pass it. Out-of-scope questions with no area now cost one search.

## 6. Search: SQLite FTS5 in-process, ranked before the join

**Context.** A long OR query matched most of the corpus, and the old query joined every match to its text. Search took seconds and blocked the deadline timer.

**Options.** A search server or vector database; SQLite with a better query.

**Decision.** Keep SQLite (one file, no service). Rank inside FTS5 first and join only the best, deepening until the result is exact. The service checks the clock after each blocking step.

**Consequences.** Same results, p50 2.8 s → 0.6 s on dev-3 (TypeScript). In the Python version search runs in a worker thread, so the deadline fires while SQLite is busy; the abandoned statement still uses CPU until it ends, and its request keeps one of the 4 answer slots until then.

## 7. Python, after a first version in TypeScript

**Context.** The first version was one TypeScript codebase (Node.js, Fastify, pdf.js), and every published result was measured with it. Python is the usual language for retrieval and ML work, and the libraries this project uses or tried (numpy, onnxruntime, pypdf, the Azure SDKs) are first-class there.

**Options.** Keep TypeScript; rewrite in Python and measure everything again; rewrite in Python and prove equal output against the measured code.

**Decision.** Rewrite in Python and prove equal output. Before the TypeScript was removed, its outputs on the free benchmarks (search, answers, the verifier benchmark, evaluation reports) were recorded, and the Python code is tested against them ([`python-port-parity.json`](results/python-port-parity.json)). The rules were written as JavaScript regular expressions, whose meaning differs from Python's in small ways (`\b`, `\s`, `$`), so they run through a translation layer (`jsregex.py`) instead of being rewritten by hand. Measuring again would have cost model spend and reused frozen held-out sets, which the protocol forbids.

**Consequences.** Where parity holds, the published numbers describe the Python code. PDF extraction is the exception: pypdf splits some pages differently. Plain pypdf output lowered the sample index's right-document rate from 14 of 14 to 13 of 14; after a fix that separates raised footnote markers from the next word, it is 14 of 14 again ([EVALUATION.md](EVALUATION.md)). The Python code was slower: without model calls, on 151 dev questions, 1.62 times as long per question. Caching the verifier's number extraction brought that to 1.04 ([EVALUATION.md](EVALUATION.md)). The translation layer keeps JavaScript semantics, which a Python reader may not expect.
