# 2. Keep the full agent list as the default

Date: 2026-12-15. Status: superseded by [ADR 3](0003-find-agents-by-embeddings.md#live-runs-22), which makes the short list, ranked by embeddings, the default. Follows [ADR 1](0001-do-not-replace-agent-list-with-search.md). Spec: [#6](https://github.com/jhanvi0905/openpoke/issues/6).

## Decision

`ROUTER_ROSTER` stays `full`. The BM25 short list is built and can be switched on with `ROUTER_ROSTER=shortlist`, but it missed its live targets. The "same item" reuse rule also missed and is not used.

One agent per name, however it is spelled, applies in both modes.

## What was tested

- **Same-item rule:** the full list of names, with only the reuse line replaced. Reuse an agent for the same email thread, booking, reminder or search. Sharing a person or a topic word is not enough.
- **Short list:** the 5 best BM25 matches for the message and the 5 newest agents, each with its purpose and latest status, plus a search tool over all agents. It uses today's reuse line, because the same-item rule failed first. When agents are hidden, a line after the list says how many, and tells the router to search before creating an agent.

Each was run once: 24 queries, 2 sizes, 3 repeats. The targets were set beforehand, and nothing was tuned afterwards.

## Result

| Design | Agents | Existing tasks right (target 58 of 60) | Duplicates (target 0) | N01/N02 wrong (target 2 of 12 in total) |
|---|---|---|---|---|
| Baseline | 100 | 59 | 0 | 2 of 6 |
| Baseline | 1,000 | 60 | 0 | 5 of 6 |
| #5: rule only | 100 | 51 | 9 | 0 of 6 |
| #5: rule only | 1,000 | 51 | 9 | 0 of 6 |
| #5: search, 5 recent agents | 100 | 41 | 19 | 0 of 6 |
| #5: search, 5 recent agents | 1,000 | 33 | 27 | 0 of 6 |
| Same-item rule, full list | 100 | 56 | 4 | 0 of 6 |
| Same-item rule, full list | 1,000 | 57 | 2 | 1 of 6 |
| **Short list, today's rule** | 100 | **57** | **3** | **3 of 6** |
| **Short list, today's rule** | 1,000 | **54** | **6** | **3 of 6** |

The short list missed every target. Four queries cause all 15 wrong answers:

| Query | Wrong | What happened |
|---|---|---|
| Q16, gluten-free food for the team retreat | 6 of 6 | "Alex Chen catering" was not listed. The router searched 1 to 3 times and BM25 never found it: its text says "offsite" and "vegetarian". |
| Q13, "Let Nital know Sunday is better after all" | 2 of 6, at 1,000 agents | "Nital weekend plans" was not listed, and 3 searches did not find it. |
| Q19, move Mom's birthday reminder | 1 of 6, at 1,000 agents | The right agent was listed and found by search. The router made a new one anyway. |
| N02, a budget review meeting with Nital | 6 of 6 | The router reused "Nital project budget reply". |

In 8 of the 9 duplicates, neither the list nor the search contained the right agent. In the other one the router saw it and made a new agent anyway. In #5 the router caused most of them: 41 of 46.

**What it did well**

- The first prompt stays the same size: a median of 3,608 tokens at 1,000 agents, against 14,148 for the baseline. At 100 agents it is 3,605 against 4,242.
- N01 was right in all 6 runs, against 4 of 6 in the baseline.
- Two held-out requests, H01 and H02, were right in all 12 runs. Their expected answers were committed before the run.

## Checks that still fail

- **T1, 4 tests, in both modes:** an agent's own history. Out of scope here.
- **T2, 5 tests with `full`:** the list is long, which is what the short list fixes.
- **T2, 2 tests with `shortlist`:** at 1,000 agents the right agent is listed for 17 of 20 queries (85%), and the pass mark is 90%. It misses Q12, Q13 and Q16. This was expected before building.

## Limits

- The test is small, uses one model, and starts a new conversation for every request.
- The 24 queries informed the design. H01 and H02 did not, but both are new tasks for a known person, so they say nothing about finding an existing agent. They were not run on the baseline.
- The short list allowed 8 model calls per request, as the app does, and the baseline allowed 3. The short list used 2.5 on average at 1,000 agents, against 1.9.
- "Newest" means created last. An old agent used a minute ago is not listed unless it matches the message.
- Every synthetic agent has the status "Done.", so the test says little about showing status.

## What to try next

Not tested. Use new queries, because these 24 have now been used for several designs.

1. Find agents by meaning as well as by words. Better search could address 8 of the 9 duplicates here, against 5 of 46 in #5.
2. Combine the short list with a stricter reuse rule. This run does not show what that would do.
3. List the agents used last, rather than those created last.

Experiments: [`same_item`](../../evals/experiments/same_item.py) and [`short_list`](../../evals/experiments/short_list.py), whose results include the two held-out requests. Results and instructions: [evals](../../evals/README.md).
