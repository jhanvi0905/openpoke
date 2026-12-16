# 3. Find agents by embeddings, not BM25 or hybrid

Date: 2026-12-15. Status: accepted. Follows [ADR 2](0002-keep-the-full-agent-list-as-default.md). Spec: [#17](https://github.com/jhanvi0905/openpoke/issues/17). Ticket: [#19](https://github.com/jhanvi0905/openpoke/issues/19).

Status update: [#20](https://github.com/jhanvi0905/openpoke/issues/20) wires the rankers behind `ROUTER_SEARCH` (default `bm25`), so the app still ranks by BM25 unless it is set.

Status update, 2026-12-16: the live runs of [#22](https://github.com/jhanvi0905/openpoke/issues/22) missed the live targets, and so did the full list. The defaults become `ROUTER_ROSTER=shortlist` and `ROUTER_SEARCH=embedding`, as a stated exception to [#17](https://github.com/jhanvi0905/openpoke/issues/17)'s rule. See [Live runs](#live-runs-22) for why.

Status update, 2026-12-16: the paired run of [#29](https://github.com/jhanvi0905/openpoke/issues/29) confirms the default. See [ADR 4](0004-keep-embeddings-after-the-paired-run.md).

## Decision

*This was the decision before the live runs. It is superseded by [Live runs](#live-runs-22): embeddings are now the app's default.*

Embeddings only, ranked by cosine similarity, is the method that gets paid live runs. Hybrid also passed the mark but missed Q13 in every world. BM25 stays the app's default until the live runs say otherwise.

Nothing in the app uses the new rankers yet. Wiring them in, behind `ROUTER_SEARCH`, is [#20](https://github.com/jhanvi0905/openpoke/issues/20).

## What was tested

Three ways to rank agents for a message, all reading the same card text: name, purpose and status.

- **(a) BM25**, as the short list uses it today. The control.
- **(b) Embeddings:** bge-small-en-v1.5 through fastembed, on the CPU, ranked by cosine similarity.
- **(c) Hybrid:** BM25 and embeddings merged with reciprocal rank fusion, k = 60.

Each was run on the 24 requests, in the same synthetic worlds as the live runs: 100 and 1,000 agents, seeds 1 to 3. The pass mark is T2's, set before: the owner is among the 10 listed (the 5 best matches, then the 5 used last; in these worlds the newest) for at least 90% of the 20 owner requests at 1,000 agents. I required it in every seed. No model was called, and nothing was tuned after the run.

## Result

Owner listed, of 60 (20 requests, 3 seeds):

| Method | 100 agents | 1,000 agents | Missed at 1,000 | Passes |
|---|---|---|---|---|
| BM25 | 54 | 51 (85%) | Q12, Q13, Q16 in every seed | no |
| **Embeddings** | **60** | **60 (100%)** | none | **yes** |
| Hybrid | 60 | 57 (95%) | Q13 in every seed | yes |

The BM25 row reproduces ADR 2: 17 of 20 at 1,000 agents, missing Q12, Q13 and Q16.

Owner's rank for the request itself, seeds 1, 2, 3:

| Request | Agents | BM25 | Embeddings | Hybrid |
|---|---|---|---|---|
| Q13, "Let Nital know Sunday is better after all" | 1,000 | 62, 69, 69 | 1, 1, 1 | 9, 10, 9 |
| Q16, gluten-free food for the team retreat | 1,000 | 7, 7, 6 | 1, 1, 1 | 2, 2, 2 |
| Q12, "How much is the supplier asking for?" | 1,000 | 10, 11, 10 | 1, 1, 1 | 3, 3, 3 |

The searches the router actually wrote in the short-list run, at 1,000 agents:

| Search | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| Q16 "team retreat gluten-free food" (3 runs) | never ranked | 1 | 1 |
| Q13 "Nital Sunday meeting" (3 runs) | 62 to 69 | 14 to 15 | 37 to 40 |
| Q13 "Sunday" (2 runs) | never ranked | 1 | 1 |
| Q13 "Nital" (2 runs) | 69 | 70 | 70 |

**The Q13 risk to hybrid happened.** Embeddings rank "Nital weekend plans" 1st, but BM25 ranks it 62nd to 69th, behind every other Nital agent. Rank fusion pulls it down to 9th or 10th, so it is not among the 5 best matches. Hybrid passes only because Q13 is one request in 20.

**Traps.** These are reported only, never a fail: finding a similar agent is retrieval doing its job, and rejecting it is the router's. Rank of the agent each look-alike could be mistaken for, at 1,000 agents:

| Request | Trap | BM25 | Embeddings | Hybrid |
|---|---|---|---|---|
| N01, Meera's Q2 pricing | Meera invoice 4821 | 76, 82, 81 | 2, 2, 2 | 14, 11, 18 |
| N02, a budget meeting with Nital | Nital project budget reply | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |

N02's trap is listed by every method, as it is today. N01's trap is new: BM25 did not list it at 1,000 agents, and embeddings list it 2nd. In ADR 2 the short list got N01 right in all 6 runs, so the live runs must check that this does not get worse.

## Unseen requests (#15)

Run after the decision, on [`unseen_requests.yaml`](../../evals/requests/unseen_requests.yaml), in the same worlds and with the same pass mark. Nothing above was changed because of it. Owner listed, of 60 (20 requests, 3 seeds):

| Method | 100 agents | 1,000 agents | Per seed at 1,000 | Missed at 1,000 | Passes |
|---|---|---|---|---|---|
| BM25 | 47 (78%) | 45 (75%) | 15, 15, 15 | U11, U15, U16, U19, U20 in every seed | no |
| Embeddings | 57 (95%) | 55 (92%) | 19, 18, 18 | U19 in every seed, U16 in seeds 2 and 3 | yes, by the smallest margin |
| Hybrid | 57 (95%) | 54 (90%) | 18, 18, 18 | U11, U20 in every seed | yes, by the smallest margin |

**Embeddings pass on the unseen requests, but only just:** 18 of 20 is exactly 90%, in seeds 2 and 3. One more miss in any seed would fail it. U19, "Let the planner who gathered the shortlist of locations know it really helped", ranks its owner "Alex Rivera offsite venues" 77th to 81st at 1,000 agents, worse than BM25's 9th. U16, "Is a second suitcase allowed on my way to India?", ranks "Flight to Bangalore" 5th or 6th.

Owner's rank for the requests some method missed, at 1,000 agents, seeds 1, 2, 3:

| Request | Owner | BM25 | Embeddings | Hybrid |
|---|---|---|---|---|
| U11 | Priya overdue invoice | 126, 118, 121 | 4, 4, 4 | 16, 15, 17 |
| U15 | Q3 Budget Analysis | 10, 10, 10 | 2, 2, 2 | 1, 1, 1 |
| U16 | Flight to Bangalore | 8, 8, 7 | 5, 6, 6 | 2, 2, 2 |
| U19 | Alex Rivera offsite venues | 9, 9, 9 | 77, 80, 81 | 5, 5, 5 |
| U20 | Lunch with Alex Chen | 72, 75, 65 | 1, 1, 1 | 22, 23, 21 |

Traps, from each look-alike's `looks_like`, reported only: rank of the agent it could be mistaken for, seeds 1, 2, 3:

| Request | Trap | Agents | BM25 | Embeddings | Hybrid |
|---|---|---|---|---|---|
| U21, a new quote from Rohan | Rohan vendor quote | 100 | 2, 2, 2 | 1, 1, 1 | 1, 1, 1 |
| U21 | Rohan vendor quote | 1,000 | 3, 3, 3 | 1, 1, 1 | 1, 1, 1 |
| U22, a separate hike with Jordan | Jordan weekend hike | 100 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |
| U22 | Jordan weekend hike | 1,000 | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 |

Every method lists both traps, embeddings 1st. Rejecting them is the router's job, which only the live runs test. No live run has used these requests, so there are no router searches to rank. Every rank: [`unseen_requests.md`](../../evals/results/search/unseen_requests.md).

The request is now embedded on its own, not in one batch with the cards. That moved one rank in the 24 requests: Q18's owner went from 2nd to 3rd with embeddings at 1,000 agents, still listed, because its score and the next agent's differ by less than 0.0001.

## Live runs (#22)

On the 24 unseen requests, at 100 and 1,000 agents with 3 repeats. The baseline ran twice from the same commit, to measure noise.

| Agents | Measure | Baseline (run 1, rerun) | BM25 short list | Embeddings | Target |
|---|---|---|---|---|---|
| 100 | Existing tasks right, of 60 | 54, 53 | 47 | 54 | ≥ 58 |
| 100 | Duplicates | 6, 6 | 9 | 4 | 0 |
| 1,000 | Existing tasks right, of 60 | 56, 55 | 44 | 53 | ≥ 58 |
| 1,000 | Duplicates | 4, 5 | 11 | 3 | 0 |
| Both | U21/U22, new tasks sent to an old agent, of 12 | 12, 12 | 5 | 2 | ≤ 2 |
| Both | Wrong answers in total, of 144 | 22, 25 | 34 | 15 | |
| 1,000 | First prompt | 14,150 tokens | 3,612 tokens | 3,587 tokens | report only |

The two baseline runs differ by at most 1 in any cell. With embeddings, the right agent reached the router in 120 of 120 existing-task runs, against 105 with BM25. All 15 of its wrong answers, of 144, were the router's decision, not search. How answers are scored: [evals/README.md](../../evals/README.md#graders-and-targets).

### Decision: sending a new task to an old agent is worse than making a duplicate agent

The router can make two opposite errors, and changing its reuse rule trades one for the other (`stricter_rule`, `same_item`):

- **Wrong reuse:** a new task sent to an existing agent. Example: "Rohan has a fresh quote for a security audit" sent to "Rohan vendor quote".
- **Duplicate:** an existing task given a new agent instead of the one that did the earlier work. Example: "Let Nital know I'll bring tote bags to the farmers market" given a new "Nital farmers market tote bags" agent instead of "Nital weekend plans".

When the two trade off, wrong reuse counts as the worse. Why:

- **It costs more tokens, and the cost grows.** An execution agent replays its history on every run: 837 tokens with no history, about 126 more per past request (T1's short synthetic entries, so real costs are higher). A wrongly reused agent carries the old history on every later run of both tasks. A duplicate starts empty, so it runs cheaper.
- **It fails silently and permanently.** The old agent is anchored on the old task, so it may answer about the old quote instead of the new audit, and nobody notices. Its mixed history cannot be split. A duplicate lacks context, which shows up as a search or a question, and it can be merged later.

Answer quality was not measured: the runs stop at the routing choice. The follow-up issues measure it.

### Decision: make the short list with embeddings the default, as an exception

Every design missed the targets, the full list included, so #17's rule would keep the full list and its overhead. The problem was overhead (spec [#3](https://github.com/jhanvi0905/openpoke/issues/3)), and the targets were there to stop routing getting worse. Embeddings cut the first prompt by 75% at 1,000 agents and keep it flat as agents grow. They also send far fewer new tasks to old agents (2 of 12 against 12 of 12) and make fewer duplicates.

- **The cost we accept:** 53 against 55–56 existing tasks right at 1,000 agents. We accept at most 1 request more wrong than the baseline.
- **What reverses it:** the follow-up paired test, on fresh requests run beside the baseline. The default goes back to `full` if embeddings get 2 or more requests more wrong than the baseline, or send more new tasks to old agents. Duplicates are reported but do not reverse it.
- **Not changed:** `gates.yaml` and #17. The exception is recorded here, not by moving the targets.
- **Limits:** one run. The router was `muse-spark-1.3`, not the app's `claude-sonnet-4`. A follow-up checks the app's model.
- **The model is now a required install.** `fastembed` moved into `server/requirements.txt`, so the default install runs the design that was measured, not the BM25 short list, which did worst here. This reverses #17's user story 5 ("the default install stays as light as today"). The model downloads once, about 70 MB. If it cannot load, the app still falls back to BM25 and logs a warning.
- **Experiments keep their baseline.** The eval runner still starts every experiment from the full list and BM25 (`APP_DEFAULTS` in `evals/run.py`), so `baseline` means the same in every result.

### Faulty test cases

These were found after the run. They are recorded here, and the requests are left as they are, because this set has now been examined.

- **U11:** the synthetic world has "Priya address change" filler agents (`roster_gen.py`), which plausibly own the request.
- **U17:** the owner's history ("Saturday works") holds nothing about the farmers market.
- **U19:** both misses are the router declining to choose after searching, counted as wrong.

## Limits

- Every synthetic filler card reads "Handle this: <name>. Done." Only the owners have real sentences, so the owner may stand out to the embeddings for that reason alone. Real cards and the traps of [#15](https://github.com/jhanvi0905/openpoke/issues/15) are the real test.
- The 24 requests informed the design, and Q13 and Q16 were written to beat word matching. A method that understands meaning passing them proves little. The paid runs use the new requests from #15.
- One word on its own is still a poor search: "Nital" ranks the owner 70th with embeddings too, and "retreat" ranks Alex Chen catering 192nd to 199th. The router's longer searches do much better.
- Q19, "Move the reminder for my mother's day", is labelled as owned by "Mom birthday reminder", but Mother's Day and Mom's birthday are different dates. It is unclear, and left as it is. Every method ranks that agent 3rd or better.
- Requests are embedded as they are, without the query prefix bge suggests for retrieval.
- The whole comparison, 6 worlds and 3 methods, took about 30 seconds on a laptop CPU, after a one-time download of the model (about 70 MB).

## What happens next

1. [#20](https://github.com/jhanvi0905/openpoke/issues/20): add `ROUTER_SEARCH` (`bm25` by default, `embedding`, `hybrid`), with BM25 as the fallback when the model cannot load.
2. Paid live runs of embeddings only, with `ROUTER_ROSTER=shortlist`, on the requests from #15, against the targets in `gates.yaml`, unchanged.

Both are done. The results are in [Live runs](#live-runs-22). What remains is in [#27](https://github.com/jhanvi0905/openpoke/issues/27): the router's reuse decision, the paired run that can reverse this default, the app's own model, execution-agent history, and summarization.

Comparison: [`evals/compare_search.py`](../../evals/compare_search.py). It takes any queries file: `python -m evals.compare_search --queries <file>`. Results: [`evals/results/search/`](../../evals/results/search), with every rank in [`routing_queries.md`](../../evals/results/search/routing_queries.md).
