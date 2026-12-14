# Architecture

Legal Bot has two halves: an **offline ingestion pipeline** that turns PDFs into a search index, and an **online answer pipeline** behind an HTTP API. Everything runs in one Python process; the only external service is optional (Azure OpenAI for written answers).

## 1. Ingestion (`legal-bot ingest`, `legal_bot/ingestion/`)

| Step         | Module                     | What it does                                                                                                                                            | Why                                                                                  |
| ------------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Manifest     | `manifest.py`              | Validates `manifest.json` (pydantic): title, authority, legal area, dates, official URLs.                                                                    | Provenance is required: a document without a recorded source is never indexed.       |
| Source check | `manifest.py`              | The source must be HTTPS on an allow-list of official hosts (indiacode.gov.in, cbic-gst.gov.in, ipindia.gov.in …), unless `--allow-unofficial`.         | Keeps unofficial copies out by default.                                              |
| Identity     | `ingest.py`                | SHA-256 of the PDF bytes; the document id is `legal_` + first 24 hex characters.                                                                        | Content-addressed: re-running skips known files, and ids are stable across machines. |
| Extraction   | `pdf_extractor.py`         | pypdf text extraction per page, with a space added where the baseline shifts inside a line (footnote markers), and size, page and text limits. The published results used pdf.js ([EVALUATION.md](EVALUATION.md)).                  | Local and deterministic; no cloud OCR. Pages without text are marked `ocr_required`. |
| Chunking     | `page_chunker.py`          | Page-aware chunks (up to 4,000 characters, 300 overlap, split at paragraph or sentence boundaries). Each chunk keeps page number, source hash and URLs. | Citations can point to an exact page of an exact file.                               |
| Index        | `ingest.py`                | SQLite tables for documents and chunks, plus an FTS5 virtual table (BM25). One transaction per document.                                                | No search server to run; one file to ship; a crash never leaves half a document.     |

The Companies Act, 2013 is also bundled as a **section-level corpus** (`data/sections/`), parsed into sections, sub-sections and cross-references by `legal_section_chunker.py`.

## 2. Answering (`POST /v1/ask`, `legal_bot/rag_service.py`)

```
question
  → scope checks          foreign law or registries, criminal violence, a case's outcome or
                          today's figures → decline; unsupported area → decline (see router)
  → retrieve              up to 5 evidence passages
  → (sections mode)       add connected provisions: definitions and cross-referenced sections
  → (as-of date)          swap in the historical text in force on that date, or decline
  → compose               extract composer (no model) or Azure OpenAI
  → verify                claim verifier; withhold if any claim is contradicted
  → select                confidence below threshold: return sources instead of the answer
  → answer + citations + warnings
```

### Retrieval (`legal_bot/retrieval/corpus_index_retriever.py`)

1. **Router** (`legal_category.py`, `corpus_index_retriever.py`). A keyword list maps the question to a legal area (GST, trade marks, LLP, SEBI, insolvency, FEMA, income tax, companies, case law). If no keyword matches, the question still passes when it names an instrument the index holds as its own document ("Companies (Share Capital and Debentures) Rules, 2014"), and the area comes from that document. Failing both, the whole index is searched, and the question passes only if BM25's best score is at most -40 (router B); otherwise the service declines. Chosen on dev-4 ([DECISIONS.md](DECISIONS.md) record 5).
2. **Text-quality filter:** skips pages that are mostly Devanagari (for English questions), legacy-font garble ("Hkkx …"), or near-empty.
3. **Definition lookup:** "what does _X_ mean" questions first fetch pages that print `"X" means`.
4. **Named-instrument routing:** if the question names an Act, Rules or Regulations that exists in the index as its own document, that document fills up to half the evidence budget.
5. **BM25 search** (`fts_query.py` builds a safe, quoted FTS5 query; `fts_search.py` runs it), filtered by legal area. Matches are ranked inside FTS5 and only the best are joined to their text; the depth grows until no unseen row could enter the results, so the result is exact. Search runs in a worker thread, so the answer deadline can fire while SQLite is busy; the abandoned search finishes in the background and keeps its request's slot (at most 4 answers at once) until it ends. The service also checks the clock after search and verification, so an overrun is a timeout.
6. **Version families:** titles such as "CGST Act, 2017 as amended up to 01.01.2022" are parsed into a family and a date; only the newest version of each instrument is kept.
7. **Heading ranking:** pages whose section headings share words with the question ("7. Designated partners.—") come first; table-of-contents pages come last.

**Optional second stages, off by default.** `hybrid_retriever.py` merges BM25 with embedding nearest neighbours (Reciprocal Rank Fusion). `reranking.py` takes BM25's top 50 and re-orders them with a local cross-encoder (MiniLM-L6 ONNX, run with onnxruntime; install with `uv sync --extra rerank`) or Azure embeddings cached on disk. On dev-3 + dev-4 neither beat BM25 (EVALUATION.md section 4).

**Version families** (`version_family.py`) decide which documents are versions of one instrument, for scoring. Retrieval's newest-version filter keeps the older title rule: the new families lost answers there on dev-3.

`legal_section_json_retriever.py` does section-aware scoring for the Companies Act corpus, and `provision_expansion_retriever.py` adds definitions (section 2) and cross-referenced sections within the same evidence budget.

### Composition

- `DeterministicExtractComposer` (in `rag_service.py`): picks the evidence sentences that best match the question (IDF-weighted). Free and deterministic; used for tests, CI and the no-model benchmarks.
- `AzureOpenAiComposer` (`generation/azure_openai.py`): sends the question and the evidence as an untrusted JSON packet with a system prompt that forbids outside facts, requires exact quotations, and defines an abstain marker. Entra ID authentication, a timeout equal to the answer deadline (60 s by default), no automatic retries, token usage recorded.

### Verification (`legal_bot/verification/claim_verifier.py`)

The answer is split into claims (sentences and list items, with the lead-in of each list). Each claim is matched to the best-supporting span of the cited evidence, then checked for:

| Check             | Example it catches                                                                                                                                               |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Citation binding  | "Under section 999 …" when section 999 was never retrieved; "Under section 5, <text of section 4>" when another retrieved section states the claim word for word |
| Quotations        | quoted words that do not appear verbatim in the evidence                                                                                                         |
| Numbers and dates | "within 60 days" when the source says thirty; "1st April" and "1 April" compare equal                                                                            |
| Polarity          | "shall not" vs "shall", compared clause by clause; numeric caps ("no person shall … more than twenty") equal "up to 20"                                          |
| Modality          | "may" vs "shall"                                                                                                                                                 |
| Verbatim edits    | a sentence copied word for word except for its negation or modal words ("shall have effect" for "shall not have effect")                                         |
| Denied exceptions | "without exception" when the source has a proviso                                                                                                                |
| Swapped terms     | a near-copy of the source with one legal term replaced ("private company" for "public company", "auditor" for "Board of Directors"): marked unsupported          |

Policy (`rag_service.py`): any contradicted claim, fabricated citation or fabricated quotation, or fewer than half the claims supported, and the answer is **withheld**. A warning is added when the cited text has provisos the answer does not mention.

Selective answering (`answer_confidence` in `rag_service.py`): a verified answer scores `supported-claim share × mean match score of supported claims`, halved if it hedges ("the evidence does not state ..."). Below `CONFIDENCE_THRESHOLD` the response keeps the citations but replaces the answer with a sources-only message. The default is 0 (off): on dev-3 + dev-4 and on held-out-5, precision did not rise with the threshold. Every response carries `confidence`.

### Point-in-time answers (`legal_bot/temporal/historical_provision_store.py`)

`data/history/companies-act-2013.history.json` records dated versions of provisions (for example section 135(5), before and after the 2021 amendment), each with the source that proves its commencement date. For an `asOfDate`, the store returns the version in force (half-open intervals), or declines when the date is before commencement, in the future, or not covered. `HISTORY_MIN_DATE_EVIDENCE` controls whether secondary-corroborated dates may be used.

## 3. HTTP layer (`legal_bot/app.py`, `legal_bot/server.py`, `legal_bot/config.py`)

- FastAPI with pydantic validation of the request body; served by uvicorn.
- `Accept: application/x-ndjson` streams progress events ("retrieving sources", "drafting answer"), then the result.
- API keys (bearer, SHA-256 digests compared with `hmac.compare_digest`), rate limits, security headers with a CSP, CORS allow-list, request ids, problem+json errors.
- Logs never contain questions, answers or headers.
- `server.py` validates configuration, builds the pipeline, and closes gracefully on SIGTERM.

## 4. Evaluation (`legal_bot/evaluation/`, `scripts/`)

- `pipeline_eval.py` runs each case through the real `LegalRagService.query` (scope checks, retrieval, composition, verification) and scores it: cited documents, expected facts (verbatim or near-verbatim with exact numbers), abstention, withheld answers, latency, model tokens and cost.
- `legal_eval_dataset.py` enforces the dataset schema: frozen dev/test/held-out splits by topic family (no leakage), and provenance on every case.
- `scripts/evaluate_claim_verifier.py` perturbs real statute sentences (negation, numbers, modality, wrong section, fabricated section, denied exception) and measures false acceptance and false rejection with Wilson confidence intervals.

## Design decisions

| Decision                  | Alternative         | Why                                                                                                                                                                                   |
| ------------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SQLite FTS5 (BM25)        | Vector database     | Legal questions are keyword-heavy (section numbers, defined terms); BM25 is exact, explainable and free to run. Rerankers and hybrid search were measured on dev and did not beat it. |
| Deterministic verifier    | LLM-as-judge        | Reproducible, free, fast (milliseconds) and testable; measured with a perturbation benchmark.                                                                                         |
| Withhold on contradiction | Show with a warning | In legal information, a confident wrong answer is worse than no answer.                                                                                                               |
| Page-level citations      | Chunk ids           | Users can open the official PDF at the cited page.                                                                                                                                    |
| Content-addressed ids     | Sequential ids      | Re-ingestion is idempotent and evaluation sets stay valid across machines.                                                                                                            |

## Regular expressions: `jsregex.py`

The verifier, router and chunkers were written and measured as JavaScript regular expressions. Python's syntax is close but not equal: in JavaScript `\b`, `\w` and `\d` are ASCII-only, `\s` includes Unicode spaces, `$` matches only at the very end, and `.` excludes four line terminators. `js_re` translates each pattern so it matches the same strings, using the `regex` module. This is why the Python code gives the same results as the measured TypeScript code (see [DECISIONS.md](DECISIONS.md), record 7).
