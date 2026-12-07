# Revision ids

On 2026-12-07 the commit messages on `main` were cleaned and the commits got new ids. The code and files are byte-for-byte the same (identical tree). Result files written before that date record the old id in `codeRevision`; this table maps each old id to the commit now on `main`.

| Old id    | New id    | Commit                                                                                  |
| --------- | --------- | --------------------------------------------------------------------------------------- |
| `7b2f606` | `4e403d8` | feat(eval): refuse untraceable reports in docs/results                                  |
| `3ed7991` | `3914905` | perf(search): rank inside FTS5 before joining, and enforce the deadline                 |
| `889c058` | `1d18ba4` | test(eval): record dev-3 search latency, old vs new, interleaved                        |
| `f40383a` | `e5f5faf` | feat(eval): let the sampler exclude provisions used by earlier sets                     |
| `7205cf5` | `41ded54` | chore(eval): reserve the held-out-5 sample before drawing dev-4                         |
| `a8e734f` | `4ee14c1` | chore(eval): draw the dev-4 sample (seed 20261204)                                      |
| `7fc5f6d` | `d96a0c6` | feat(router): pass the area guard when the question names an indexed instrument         |
| `632b2c1` | `3682671` | fix(scorer): group every consolidation of one instrument in one family                  |
| `14770e9` | `0eba2df` | test(eval): rescore held-out-4 offline with the scorer fix (second look)                |
| `cff90aa` | `1724425` | style(results): format the held-out-4 second-look file                                  |
| `35adf6a` | `2875566` | feat(search): optional instrument families for the newest-version filter                |
| `f6d7108` | `960ab8c` | feat(eval): add dev-4, a development set drafted blind to the system                    |
| `9197452` | `4d93124` | feat(router): add router A (all matching areas) and B (gated fallback)                  |
| `48b93bd` | `7050a49` | test(router): keep every dev refusal refused                                            |
| `90e320c` | `f1d7cdb` | test(router): compare router configurations on dev-3                                    |
| `5dc1608` | `f8605a1` | test(router): compare router configurations on dev-4                                    |
| `3d43536` | `ace623e` | feat(router): make A0 + B the default; decline foreign offices and case outcomes        |
| `c702e3e` | `7957295` | test(router): confirm the Phase 1 system on dev-3 and dev-4                             |
| `45e5bd0` | `5f35c7e` | build: add transformers.js as a dev dependency for the rerank experiment                |
| `14655cd` | `c318e55` | feat(search): optional cross-encoder rerank stage behind a flag                         |
| `7e07521` | `354a686` | test(search): measure local cross-encoder rerank on dev-3 and dev-4 (negative)          |
| `a871457` | `cd9b380` | feat(eval): estimate the cost of reranking with Azure embeddings                        |
| `cc415b4` | `551ea67` | docs(results): cost estimate for the Azure embedding rerank on dev                      |
| `a98336d` | `5926f49` | feat(search): Azure embedding rerank option with a disk cache and spend cap             |
| `0dc682b` | `3e7acf6` | test(search): measure Azure embedding rerank on dev-3 and dev-4 (negative)              |
| `faa7405` | `78a05c0` | test(verifier): add entity, actor, condition and scope swap kinds; freeze unseen items  |
| `acb1671` | `fd598ce` | test(verifier): baseline on the swap kinds (one run, before any change)                 |
| `2d0b7ce` | `2360ca2` | feat(verifier): contradict copies with a swapped legal term                             |
| `6884da2` | `b34e3d2` | test(verifier): measure the substitution rule once on the frozen unseen items           |
| `2c66789` | `aa9693f` | test(eval): freeze held-out-5 before any run                                            |
| `449649b` | `09b7caa` | test(eval): Azure dev-3 and dev-4 runs of the branch, threshold off                     |
| `eb3b1fc` | `5355a17` | fix(verifier): a swapped term makes a claim unsupported, not contradicted               |
| `258e98b` | `6fd0f29` | test(eval): dev risk-coverage for the branch, drafts replayed (eb3b1fc)                 |
| `15c0904` | `37a27ed` | docs(results): record the held-out-5 run plan before running                            |
| `1d72de9` | `d970b5f` | test(eval): held-out-5, one blind run each of main and the branch                       |
| `2d68fc9` | `d504cb3` | docs: rewrite results around held-out-5; add DECISIONS.md; move the interview guide out |
| `6c5e6d6` | `92483e5` | Merge pull request #1 from NikhilPatilAI/improve/interview-ready                        |
