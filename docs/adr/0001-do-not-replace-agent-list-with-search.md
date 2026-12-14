# 1. Do not replace the agent list with BM25 search, as tested

Date: 2026-12-15. Status: design rejected after an experiment. No production code changed.

Update, 2026-12-15: the first and third ideas under "What to try next" were tested later. See [ADR 2](0002-keep-the-full-agent-list-as-default.md).

## Problem

The router sees the name of every agent and picks one for each request. Two things go wrong:

- **Wrong reuse.** It gives a new task to an agent that worked for the same person on something else. In the baseline this happened in 7 of 12 runs of the two queries that test it (N01 and N02).
- **Cost.** The list grows with every agent.

Reuse itself works well today. With 100 and 1,000 agents, the router picked the right existing agent in 59 and 60 of 60 runs.

## Options tested

| Option | What the router sees | Reuse rule |
|---|---|---|
| Baseline | All agent names | Prefer an existing agent |
| Rule only | All agent names | Reuse only for the same item **and** the same job on it |
| BM25 search | 5 most recent agents, plus a BM25 search tool over all agents | Same as rule only |

**How the search works.** The router writes a keyword query. BM25 ranks every agent by its name, purpose and status, and returns the top 5. No embeddings were used.

"Rule only" separates the effect of the new rule from the effect of hiding the list.

## Target, set before the test

- At least 58 of 60 existing tasks go to the right agent, at each size.
- No duplicates. A duplicate is a new agent made when the right one already exists.
- N01 and N02 wrong in at most 2 of 12 runs.

## Result

| Option | Agents | Existing tasks right | Duplicates | N01/N02 wrong | Median input tokens per request |
|---|---|---|---|---|---|
| Baseline | 100 | 59 of 60 | 0 | 2 of 6 | not recorded |
| Baseline | 1,000 | 60 of 60 | 0 | 5 of 6 | not recorded |
| Rule only | 100 | 51 of 60 | 9 | 0 of 6 | 8,576 |
| Rule only | 1,000 | 51 of 60 | 9 | 0 of 6 | 28,390 |
| BM25 search | 100 | 41 of 60 | 19 | 0 of 6 | 10,679 |
| BM25 search | 1,000 | 33 of 60 | 27 | 0 of 6 | 10,639 |

BM25 search fixed wrong reuse and kept cost flat, but it missed the first two targets. Its 46 duplicates had three causes:

- **22:** search returned the right agent, and the router made a new one anyway.
- **19:** the router never searched.
- **5:** search did not return the right agent.

## Decision

Do not ship BM25 search or the stricter rule as tested. Each replaces an occasional wrong reuse with frequent duplicates, and a duplicate starts without the earlier agent's history.

BM25 is not the main problem: it returned the right agent in 91 of the 96 existing-task runs that searched. Better search, such as embeddings, could address only 5 of the 46 duplicates.

## What to try next

Not tested yet:

1. Drop "the same job" from the rule. A follow-up often asks for a different job on the same item, such as moving a meal that is already booked.
2. Require a search before the router can create an agent.
3. Test the new rule on the full list first, then add search, so each effect can be seen.

## Limits

- The test is small: 20 existing-task queries and 4 new-task queries, 3 repeats at each size, one model.
- Every request starts a new conversation. Follow-ups within a conversation are not covered.
- Every synthetic agent has the status "Done.", so the test says little about showing status.
- Four answers counted as right differ from the agent's name only in capital letters. Today's app would treat those as new agents.
- The experiment allowed 8 model calls per request and the baseline allowed 3, because a search needs its own turn.

Experiments: [`stricter_rule`](../../evals/experiments/stricter_rule.py) is "Rule only" here, and [`bm25_search`](../../evals/experiments/bm25_search.py) is "BM25 search". Results and instructions: [evals](../../evals/README.md).
