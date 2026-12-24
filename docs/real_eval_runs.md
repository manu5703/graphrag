# Real-corpus eval: all runs compared

- Corpus: 14 ClinicalTrials.gov protocol PDFs (`CORPUS=real`), 40 questions in `eval/real_questions.jsonl`
- LLM: `us.amazon.nova-2-lite-v1:0` at temperature 0; embeddings Titan V2; local BGE reranker; Neo4j graph
- Every run below is **re-scored with the current scorer and questions** (commit fff1705), so the runs are comparable. The numbers first reported for each run, under the scoring of the time, are in the last table.
- Smoke runs on a few questions (5 to 20 answers) are left out of the tables and counted only in the cost.

## The runs

| Run | Started | Code | What changed before this run | Nova cost |
| --- | --- | --- | --- | --- |
| 1 | 15:08 | `59b9c82` | First real run: 40 questions, trial-aware scoring. | $0.321 |
| 2 | 16:44 | `0a1c9bb` | Graph asks "which trial?" only when the trials' top sections differ; an answer that cites nothing is "not found"; real answer prompt: a value never given is "not found". | $0.336 |
| 3 | 17:03 | `ca65c02` | Graph history questions: changed lines between versions of a section are attached to the newer version. | $0.342 |
| 4 | 18:47 | `a63c894` | Every mode: the answer's requirement word follows the cited sentence ("must" -> "should be discontinued"). | $0.342 |

Scoring and question fixes between runs (no new answers, the same runs re-scored):

- `0437e46` (after run 1): hyphenated units ("2-mg"); gold sections widened to every section of the same version that states the facts (scoped, version, history); r14 and r17 no longer require unasked facts.
- `ca65c02` (with run 3): "one-sided" = "1-sided"; history questions may cite any section of the old version they ask about; r23 no longer requires "30".
- `fff1705` (after run 4): r37 (adolescent dose) also accepts "adults only, at least 18 years".

## Correct answers per mode

| Mode | Run 1 | Run 2 | Run 3 | Run 4 |
| --- | --- | --- | --- | --- |
| vector | 29/40 | 30/40 | 30/40 | 30/40 |
| filtered | 35/40 | 35/40 | 35/40 | 35/40 |
| filtered_full | 38/40 | 38/40 | 38/40 | 38/40 |
| graph | 35/40 | 39/40 | 39/40 | 40/40 |

## Graph mode, every metric

| Metric | Run 1 | Run 2 | Run 3 | Run 4 |
| --- | --- | --- | --- | --- |
| Correct | 35/40 | 39/40 | 39/40 | 40/40 |
| Recall@5 | 0.943 | 1.0 | 1.0 | 1.0 |
| Scope ok | 32/32 | 33/33 | 32/32 | 33/33 |
| Version ok | 34/35 | 35/36 | 35/35 | 36/36 |
| Forbidden cited | 1/40 | 0/40 | 0/40 | 0/40 |
| Clarification | 38/40 | 40/40 | 40/40 | 40/40 |
| Asked when needed | 8/8 | 8/8 | 8/8 | 8/8 |
| Asked when not needed | 2/32 | 0/32 | 0/32 | 0/32 |
| Citations support | 31/33 | 33/35 | 33/35 | 33/35 |
| Cite precision | 0.987 | 0.994 | 0.98 | 0.98 |
| Requirement word | 0/1 | 0/1 | 0/1 | 1/1 |
| Refusal | 3/5 | 5/5 | 5/5 | 5/5 |
| False refusal | 0/35 | 0/35 | 0/35 | 0/35 |
| Latency p50 / p95 (s) | 4.4 / 10.6 | 4.3 / 8.6 | 4.3 / 7.8 | 4.3 / 8.5 |
| Nova calls per answer | 3.52 | 3.85 | 3.88 | 3.88 |
| $ per answer | 0.0042 | 0.0045 | 0.0046 | 0.0047 |

## Latest run, all modes

| Mode | Correct | Recall@5 | Recall (context) | Scope ok | Version ok | Forbidden cited | Clarification | Asked: needed / not | Citations support | Cite precision | Requirement word | Refusal | False refusal | p50 / p95 s | Calls | $ / answer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vector | 30/40 | 0.94 | 0.94 (5) | 25/27 | 16/30 | 16/40 | 32/40 | 0/8 / 0/32 | 18/30 | 0.87 | 1/1 | 5/5 | 5/35 | 1.0 / 1.3 | 1.0 | 0.0013 |
| filtered | 35/40 | 1.00 | 1.00 (5) | 29/32 | 35/35 | 3/40 | 32/40 | 0/8 / 0/32 | 29/35 | 0.94 | 1/1 | 5/5 | 0/35 | 1.6 / 1.8 | 1.0 | 0.0013 |
| filtered_full | 38/40 | 1.00 | 1.00 (5) | 32/32 | 35/35 | 0/40 | 32/40 | 0/8 / 0/32 | 31/35 | 1.00 | 1/1 | 5/5 | 0/35 | 1.6 / 2.0 | 1.0 | 0.0013 |
| graph | 40/40 | 1.00 | 1.00 (6.2) | 33/33 | 36/36 | 0/40 | 40/40 | 8/8 / 0/32 | 33/35 | 0.98 | 1/1 | 5/5 | 0/35 | 4.3 / 8.5 | 3.9 | 0.0047 |

## Graph mode by category

| Category | n | Run 1 | Run 2 | Run 3 | Run 4 |
| --- | --- | --- | --- | --- | --- |
| scoped | 11 | 11 | 11 | 11 | 11 |
| shared | 2 | 0 | 2 | 2 | 2 |
| version | 6 | 6 | 6 | 6 | 6 |
| history | 5 | 4 | 4 | 5 | 5 |
| graph | 3 | 3 | 3 | 3 | 3 |
| clarify | 8 | 8 | 8 | 7 | 8 |
| unanswerable | 5 | 3 | 5 | 5 | 5 |

## Graph mode, question by question

Only questions that were wrong in at least one run; ✓ correct, ✗ wrong.

| Question | Category | Run 1 | Run 2 | Run 3 | Run 4 | What happened |
| --- | --- | --- | --- | --- | --- | --- |
| r12 | shared | ✗ | ✓ | ✓ | ✓ | Asked "which trial?" although both trials agree; fixed by the trial check (run 2). |
| r13 | shared | ✗ | ✓ | ✓ | ✓ | Same as r12. |
| r20 | history | ✗ | ✗ | ✓ | ✓ | Read both versions of 5.1 but said nothing changed (">10%" -> "≥10%"); fixed by the change notes (run 3). |
| r34 | clarify | ✓ | ✓ | ✗ | ✓ | Run 3 dropped "400 mg" with the same evidence: answer wording. |
| r39 | unanswerable | ✗ | ✓ | ✓ | ✓ | Explained the missing value instead of "not found"; fixed in run 2. |
| r40 | unanswerable | ✗ | ✓ | ✓ | ✓ | Same as r39 (no citations: now "not found"). |

The other 34 questions were correct in all four runs.

## Run-to-run variance

Questions whose result changed between consecutive runs although retrieval returned exactly the same chunks. Where no code change explains it, the difference is Nova's wording: temperature 0 is not fully deterministic, so a single run is good to about ±1 question per mode.

| Mode | Variance flips | Flips explained by a code change |
| --- | --- | --- |
| vector | 5 | 0 |
| filtered | 0 | 0 |
| filtered_full | 0 | 0 |
| graph | 2 | 3 |

- Run 1 -> Run 2, vector r26: ✗ -> ✓ (variance)
- Run 1 -> Run 2, graph r39: ✗ -> ✓ (code change: not-found prompt rule)
- Run 1 -> Run 2, graph r40: ✗ -> ✓ (code change: not-found prompt rule)
- Run 2 -> Run 3, vector r15: ✗ -> ✓ (variance)
- Run 2 -> Run 3, vector r26: ✓ -> ✗ (variance)
- Run 2 -> Run 3, graph r20: ✗ -> ✓ (code change: version change notes)
- Run 2 -> Run 3, graph r34: ✓ -> ✗ (variance)
- Run 3 -> Run 4, vector r15: ✓ -> ✗ (variance)
- Run 3 -> Run 4, vector r26: ✗ -> ✓ (variance)
- Run 3 -> Run 4, graph r34: ✗ -> ✓ (variance)

## As first reported

Correct answers under the scoring at the time of each run (before later scoring fixes):

| Mode | Run 1 | Run 2 | Run 3 | Run 4 |
| --- | --- | --- | --- | --- |
| vector | 27/40 | 29/40 | 30/40 | 30/40 |
| filtered | 32/40 | 33/40 | 35/40 | 35/40 |
| filtered_full | 36/40 | 36/40 | 38/40 | 38/40 |
| graph | 29/40 | 36/40 | 39/40 | 39/40 |

## Cost

- Four full runs: $1.342
- All real eval runs including smoke runs: $1.521 (Nova only; embeddings are cached)

## Where things stand

- Graph mode: 40/40 in the latest run, from 35/40 in run 1 (both under the current scoring). It is the only mode that asks the clarifying questions (8/8) and never asks needlessly.
- filtered_full, given the right scope up front, reaches 38/40: graph mode now matches or beats it while working the scope out itself.
- Vector search cites retired protocol versions on 16/40 questions; the status filter removes nearly all of that.
- Graph mode costs about 3.5 times as much per answer as the other modes (under half a cent) and is about 3 times slower.
- Variance: vector r15 and r26 and graph r34 change result from run to run with the same evidence.
- Remaining graph flags: r29 and r34 cite sections outside the gold list on correct answers.
