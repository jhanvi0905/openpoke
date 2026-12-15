# 3. Find agents by embeddings, not BM25 or hybrid

Date: 2026-12-15. Status: accepted. Follows [ADR 2](0002-keep-the-full-agent-list-as-default.md). Spec: [#17](https://github.com/jhanvi0905/openpoke/issues/17). Ticket: [#19](https://github.com/jhanvi0905/openpoke/issues/19).

## Decision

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

Comparison: [`evals/compare_search.py`](../../evals/compare_search.py). It takes any queries file: `python -m evals.compare_search --queries <file>`. Results: [`evals/results/search/`](../../evals/results/search), with every rank in [`routing_queries.md`](../../evals/results/search/routing_queries.md).
