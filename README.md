# Legal Bot

**Retrieval-augmented question answering over Indian statutes. Every answer is built only from official legal texts, cites the exact document and page, and is checked claim by claim before it is shown. If the check fails, the answer is withheld instead of guessed.**

![CI](https://github.com/NikhilPatilAI/legal-bot/actions/workflows/ci.yml/badge.svg)
Python 3.13 · FastAPI · SQLite FTS5 (BM25) · pypdf · Azure OpenAI · Docker · pytest · uv

---

## Why this project

General chatbots answer legal questions fluently, but they invent section numbers, change "shall" to "may", and quote law that was amended years ago. Legal Bot is built around the opposite rule: **no evidence, no answer**.

- **Grounded:** retrieval over a corpus of official PDFs (India Code, CBIC, IP India, MCA, SEBI, IBBI, RBI …). The model only sees retrieved passages.
- **Cited:** every answer lists its sources with title, page and the official URL.
- **Verified:** a deterministic claim verifier splits the drafted answer into claims and checks each one against the cited text: numbers, negation, "shall/may", section citations, quotations and swapped legal terms. Contradicted answers are withheld.
- **Honest about scope:** foreign law, other fields of law and non-existent sections are declined. Most are declined before any model call; questions with no legal area run one search first.
- **Measured:** seeded random samples frozen by hash before they are run, questions drafted by a subagent that never saw the code, a blind verifier benchmark on laws it was never tuned on, and recorded model cost.

## What it looks like

```text
$ uv run legal-bot ask "How many designated partners must a limited liability partnership have?"

## Summary
- Designated partners.— (1) Every limited liability partnership shall have at least two
  designated partners who are individuals and at least one of them shall be a resident in India:
- Provided that in case of a limited liability partnership in which all the partners are
  bodies corporate ... [trimmed]

  [1] The Limited Liability Partnership Act, 2008, Page 25  https://indiacode.gov.in/...
  [2] The Limited Liability Partnership Act, 2008, Page 7   https://indiacode.gov.in/...
  ...
  note: Answer verification (deterministic, lexical screen, not legal review):
        3 of 3 statements were matched to retrieved sources.
```

Output of the free extract composer (no language model), which quotes the retrieved text; with `COMPOSER=azure_openai` the same evidence is written up as a short answer and verified the same way.

```text
$ uv run legal-bot ask "How do I get a passport?"
[declined] The available official evidence is insufficient to answer this question.
```

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion [legal-bot ingest]
    M[manifest.json<br/>official URLs] --> H[SHA-256<br/>content-addressed id]
    P[PDFs] --> H --> X[pypdf text<br/>extraction] --> C[page chunks] --> I[(SQLite FTS5<br/>BM25 index)]
  end
  subgraph Answering [POST /v1/ask]
    Q[question] --> S{scope guard<br/>legal area?}
    S -- no --> D[decline]
    S -- yes --> R[retrieve<br/>BM25 + instrument routing<br/>+ heading ranking + newest version]
    I --> R
    R --> E[connected provisions<br/>definitions, cross-references<br/>(Companies Act sections)]
    E --> G[compose<br/>extract or Azure OpenAI]
    G --> V{claim verifier<br/>numbers · polarity · modality<br/>citations · quotations}
    V -- contradicted --> W[withhold]
    V -- supported --> K{confidence<br/>≥ threshold?}
    K -- no --> O[sources only]
    K -- yes --> A[answer + citations + checks]
  end
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

Every number comes from a file in [`docs/results/`](docs/results); the method and the full tables are in [docs/EVALUATION.md](docs/EVALUATION.md). Test sets are **seeded random samples** of provisions from the 5,082-PDF corpus, frozen before they are run. Expected facts are verbatim in the source; they are not lawyer-reviewed.

These results were measured with the first implementation, written in TypeScript. The code is now Python, tested for equal output against outputs recorded from the TypeScript code (30 of 30 golden tests pass, covering 1,720 searches and 400 full answers on each index; [`python-port-parity.json`](docs/results/python-port-parity.json)). Two things changed. Python was slower: on 151 dev questions without model calls, timed side by side with TypeScript, 1.62 times as long per question and slower on all 151 ([`python-vs-typescript-latency.json`](docs/results/python-vs-typescript-latency.json)). After caching the verifier's number extraction, the ratio is 1.04 and Python is faster on 66 of 151, with identical answers ([`python-vs-typescript-latency-after-caching.json`](docs/results/python-vs-typescript-latency-after-caching.json)). The answer latencies in the table were measured with TypeScript and Azure and were not re-run. PDF text now comes from pypdf instead of pdf.js. Plain pypdf output lowered the bundled sample index from 14 to 13 of 14 right documents; after a fix that separates footnote markers from the next word, the sample evaluation's accuracy metrics equal the pdf.js ones again (right document 14 of 14, 0 answers withheld, refusals 11 of 11). Details: [docs/EVALUATION.md](docs/EVALUATION.md#implementation-typescript-results-python-code).

**Held-out-5** (98 answerable questions + 15 out-of-scope, frozen 2026-12-05, each system run once, Azure OpenAI):

|                                         | main (September system)                   | this version                              |
| --------------------------------------- | ----------------------------------------- | ----------------------------------------- |
| **Fully correct over all 98 questions** | 40 (41%)                                  | **57 (58%)**                              |
| Precision when it answers               | 85% (40 of 47, CI 72–93%) at 48% coverage | 88% (57 of 65, CI 78–94%) at 66% coverage |
| Out-of-scope questions declined         | 15 of 15                                  | 15 of 15                                  |
| Latency p50 / p95                       | 3.8 s / 11.4 s                            | 2.7 s / 4.5 s                             |

On the same questions this version is fully correct on 21 that main misses and misses 4 that main gets (exact McNemar p = 0.001). The gain is coverage; precision intervals overlap. It withholds more answers (24 vs 19), some of them correct.

| What else was measured                                                       | Result                                                                                                                               |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Claim verifier on laws it was never tuned on (blind, frozen)                 | falsified claims accepted: 4 of 706 (original kinds), 10 of 121 with one legal term swapped (was 115); true claims rejected 7 of 362 |
| Router, chosen on a new dev set (dev-4, 70 questions)                        | fully correct 35 → 38; named instruments and a gated whole-index fallback; refusals unchanged                                        |
| Rerankers (local cross-encoder, Azure embeddings) over BM25's top 50, on dev | not adopted: right document first 69 → 60 and 69 → 59 of 101; cross-encoder about 10× slower                                         |
| Search speed (dev-3, same results in 93 of 93 searches)                      | p50 2.8 s → 0.6 s, p95 10.5 s → 1.3 s                                                                                                |
| Confidence threshold                                                         | did not raise precision on 101 dev answers or on held-out-5, so it is off by default                                                 |
| Previous blind set, held-out-4 (September)                                   | 89% precision (41 of 46) at 49% coverage; 41 of 94 overall. 44 of 46 on a second look with the scorer fix                            |

Limitations are part of the result. Samples are small, so intervals are wide. The verifier is lexical: it catches a swapped term only in near-copies of the source, and it rejects some true synonyms. Router B rests on three dev examples. Questions were drafted by an AI subagent and reviewed by the author, not by a lawyer. A third of in-scope questions still get no answer (9 of 98 declined, 24 withheld), and those replies carry no sources.

## Quick start

Requirements: Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run legal-bot ingest   # builds data/index/legal-bot.sqlite from the 4 bundled official Acts
uv run legal-bot serve    # http://127.0.0.1:3000
```

Ask from the command line:

```bash
uv run legal-bot ask "What is the maximum rate of central tax under the CGST Act?"
uv run legal-bot ask "What does section 188 cover?" --retriever sections
uv run legal-bot ask "Under Section 135, what must the Board do if the company fails to spend its CSR amount?" \
  --retriever sections --as-of 2021-06-01
```

Or with Docker:

```bash
docker compose up --build   # http://localhost:3000
```

### Use your own PDFs

Put PDFs in a folder with a `manifest.json` listing each file's title, legal area and official source URL, then:

```bash
uv run legal-bot ingest --manifest path/to/manifest.json --index data/index/legal-bot.sqlite
```

The project was developed against a private corpus of 5,082 official PDFs; see [docs/DATA.md](docs/DATA.md).

### Written answers with Azure OpenAI

```bash
az login
COMPOSER=azure_openai AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/ \
AZURE_OPENAI_GENERATION_DEPLOYMENT=<deployment> uv run legal-bot serve
```

Authentication uses Microsoft Entra ID (`DefaultAzureCredential`); no API key is stored.

## API

| Method | Path         | Purpose                                                                                                                                                          |
| ------ | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/health`    | Liveness                                                                                                                                                         |
| `GET`  | `/ready`     | Readiness (corpus loaded)                                                                                                                                        |
| `GET`  | `/v1/status` | Corpus coverage and limitations                                                                                                                                  |
| `POST` | `/v1/ask`    | `{ "question": "...", "asOfDate?": "YYYY-MM-DD", "legalCategory?": "gst" }` → answer, citations, checks. Send `Accept: application/x-ndjson` to stream progress. |
| `GET`  | `/`          | Web UI                                                                                                                                                           |

```bash
curl -s localhost:3000/v1/ask -H 'content-type: application/json' \
  -d '{"question":"For how long is a trade mark registration valid?"}'
```

Errors are RFC 9457 problem documents (`application/problem+json`) with a request id.

## Production readiness

- **Configuration** validated at start-up with pydantic; the process refuses to start when misconfigured (for example production without API keys).
- **Security:** bearer API keys compared in constant time on their SHA-256 digests; per-route rate limits; security headers with a strict content security policy; CORS allow-list; 16 KB body limit, received within 10 s; the UI renders answers with `textContent` only.
- **Privacy:** request logs contain method, status and request id, never questions, answers or headers.
- **Reliability:** answer deadline with cancellation when the client disconnects; `/health` and `/ready` probes; graceful shutdown on SIGTERM; model calls are not retried blindly.
- **Supply chain:** pinned dependencies and a `uv.lock` lockfile; non-root, read-only container with a health check.
- **CI:** ruff (lint and format), mypy (strict), pytest (280 tests in 14 files; 7 need local-only files (the private index, recorded full-index outputs or model files) and skip in CI), index build from real PDFs, both free evaluations, and a Docker smoke test that asks a real question.

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Project structure

```text
legal_bot/
  server.py, app.py, config.py, cli.py  HTTP API, configuration, the legal-bot command
  rag_service.py                        the answer pipeline (scope → retrieve → compose → verify)
  retrieval/                            index retriever, Companies Act section retriever, provision graph
  verification/claim_verifier.py        claim-level answer verification
  temporal/                             point-in-time answers from amendment history
  generation/azure_openai.py            Azure OpenAI composer and Azure AI Search retriever
  ingestion/                            manifest, PDF extraction, chunking, index writer
  evaluation/                           evaluation harness and dataset schema
  jsregex.py                            JavaScript-compatible regular expressions (see DECISIONS.md, record 7)
scripts/      evaluation, benchmarks and dataset builders
tests/python/ unit tests and golden parity tests
web/          browser UI (no build step)
data/         sample PDFs, Companies Act sections, amendment history, evaluation sets
docs/         architecture, decisions, evaluation, data, deployment, results
```

## Disclaimer

Legal Bot provides legal information, not legal advice. Indexed texts carry `legalStatus: unknown`: they are official publications but are not verified as the current consolidated law.

## License

Code: [MIT](LICENSE). Bundled statutes are official Government of India publications; see [docs/DATA.md](docs/DATA.md).
