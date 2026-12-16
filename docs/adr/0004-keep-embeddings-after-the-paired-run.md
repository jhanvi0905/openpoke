# 4. Keep the embedding short list after the paired run, and do not add the explicit choice

Date: 2026-12-16. Status: accepted. Follows [ADR 3](0003-find-agents-by-embeddings.md). Spec: [#27](https://github.com/jhanvi0905/openpoke/issues/27). Ticket: [#29](https://github.com/jhanvi0905/openpoke/issues/29).

## Decision

- **ADR 3's default is confirmed.** `ROUTER_ROSTER=shortlist` with `ROUTER_SEARCH=embedding` meets the paired target at both sizes. It got fewer requests wrong than the baseline, sent fewer new tasks to old agents, and made no duplicates.
- **`explicit_choice` is not adopted.** As scored, its outcomes match `embedding_search`'s on all 74 rows. But it named 5 of its 16 new agents literally "NEW". The app would create the first one and send each later "NEW" request to it: wrong reuse, the error ADR 3 counts as worst. Its first prompt is also about 75 tokens longer.
- **The run could not tell the two misroutes apart by cost.** 1 of 9 misroutes led to a wrong answer. It was a new task sent to an old agent (1 of 6), against 0 of 3 duplicates. One event cannot separate them, so ADR 3's ranking of the two errors stands on its reasons, not on this measurement.

## What ran

The 37 fresh requests of [#28](https://github.com/jhanvi0905/openpoke/issues/28) ([`fresh_requests.yaml`](../../evals/requests/fresh_requests.yaml)), at 100 and 1,000 agents, with 1 repeat. Each experiment made 74 routed requests, 222 in all, from commit `d42ad3c` on `muse-spark-1.3`. There were no errors. The target is `paired` in [`gates.yaml`](../../evals/gates.yaml), committed before the run.

1. `baseline`: the full list.
2. `embedding_search`: the short list ranked by embeddings, which is ADR 3's default.
3. `explicit_choice`: `embedding_search`, plus a rule to pick exactly one listed agent, or NEW with a one-line reason. Between the list and the request, the router also sees the 3 past routing decisions most similar to the request, always with at least one reuse and one NEW. These come from the 47 requests already routed in `evals/results`, with their labelled right answers, not the router's own past answers. U11, U17 and Q19 are left out because ADR 3 found their labels faulty or unclear. ([`explicit_choice.py`](../../evals/experiments/explicit_choice.py))

## Result

Each request scored by its single run:

| Agents | Measure | Baseline | `embedding_search` | `explicit_choice` | Target |
|---|---|---|---|---|---|
| 100 | Wrong requests, of 37 | 2 | 1 | 1 | ≤ baseline + 1 |
| 100 | New tasks sent to old agents, of 8 | 2 | 1 | 1 | ≤ baseline |
| 100 | Duplicates, reported only | 1 | 0 | 0 | |
| 1,000 | Wrong requests, of 37 | 2 | 0 | 0 | ≤ baseline + 1 |
| 1,000 | New tasks sent to old agents, of 8 | 2 | 0 | 0 | ≤ baseline |
| 1,000 | Duplicates, reported only | 2 | 0 | 0 | |
| 1,000 | Median first prompt | 14,150 tokens | 3,587 tokens | 3,664 tokens | report only |

None of the three searched and then chose nothing. Every wrong answer was the router's decision: for each existing task, the right agent was listed.

- **Baseline, 7 wrong answers:** 4 wrong by the paired target, F34 and F35 at both sizes, which are new tasks sent to "Alex Chen catering" and "Priya overdue invoice". The other 3 are duplicates, which the target only reports: F23 at both sizes, and F21 at 1,000.
- **Both short lists, 1 wrong:** F34 at 100 agents, new March catering quotes sent to "Alex Chen catering". `embedding_search` searched for the new quotes first, then chose it anyway.

**Agents named "NEW".** `explicit_choice` dispatched to an agent named "NEW" for F30, F31, F33 and F37 at 100 agents, and for F32 at 1,000. The runner scores each one on its own, against the agents in the world, so all 5 count as correct. In the app, routing runs one turn after another, so at 100 agents F30 would create "NEW" and the next 3 would reuse it. The rule said "choose NEW" without saying the new agent needs its own name. It was not reworded and run again, because #27 allows no tuning after a run. The `NEW: <reason>` line was not saved either: the results keep only the router's last message.

## Execution check: what a misroute costs

Each of the 9 misroutes was sent to the agent the router chose, with that agent's history from the same world and the app's tools. A judge (`muse-spark-1.3`) then labelled the agent's first reply. ([`execution_check.py`](../../evals/execution_check.py), [results](../../evals/results/execution_check/execution_check.csv))

| Misroute | Checked | Completed | Wrong answer | Visible failure |
|---|---|---|---|---|
| New task sent to an old agent | 6 | 5 | 1 | 0 |
| Existing task given a new agent | 3 | 3 | 0 | 0 |

**1 of 9 misroutes (11%) gave a wrong answer.** The baseline sent F34 to "Alex Chen catering" at 100 agents. The agent then searched for the old offsite vegetarian options, not the new March quotes. The same case at 1,000 agents, and in both short lists, worked on the new request. In every other case, including Priya's new invoice 4977 sent to the agent for invoice 4812, the agent followed the request rather than its history.

## The same run on a Claude router (#30)

The app names `anthropic/claude-sonnet-4`, which the Anthropic API retired on 2026-06-15. The paired run was repeated with `claude-sonnet-5-5` as the router, from Anthropic's OpenAI-compatible endpoint, at the provider's default temperature (this model rejects any other). Same 37 fresh requests, 1 repeat, `baseline` and `embedding_search` only.

| Agents | Measure | Baseline | `embedding_search` | Target |
|---|---|---|---|---|
| 100 | Wrong requests, of 37 | 3 | 1 | ≤ baseline + 1 |
| 100 | New tasks sent to old agents, of 8 | 3 | 1 | ≤ baseline |
| 100 | Duplicates, reported only | 1 | 0 | |
| 1,000 | Wrong requests, of 37 | 3 | 2 | ≤ baseline + 1 |
| 1,000 | New tasks sent to old agents, of 8 | 3 | 2 | ≤ baseline |
| 1,000 | Duplicates, reported only | 1 | 0 | |
| 1,000 | Median first prompt | 21,956 tokens | 5,067 tokens | report only |

**The default holds on a Claude router.** Both look-alike invoices (F30 and F35) and F34's catering went to old agents with the full list. With the short list, only F35 at both sizes and F30 at 1,000 only did. F23 was duplicated at both sizes with the full list, and never with the short list. Token counts are higher than `muse-spark-1.3`'s for the same text, likely because the tokenizers differ; this run does not test that. The cut is similar: 77% at 1,000 agents here, 75% on `muse-spark-1.3`.

## Limits

- **One repeat.** With wrong counts of 0 to 3, one more or one fewer wrong answer would change the picture. The run was repeated on `claude-sonnet-5-5` ([#30](https://github.com/jhanvi0905/openpoke/issues/30)), not on the retired `claude-sonnet-4` the app names.
- **`explicit_choice` was tested at a ceiling.** `embedding_search` got 73 of 74 right, so this run could not show a gain. It would need harder requests or a weaker router, and a rule that gives a new agent its own name.
- **The past decisions are close to the answers.** For example, Q20's sushi request is an example for F27. A real user's past decisions would be just as close, but this is easier than a user's first week.
- **The execution check judges only the first reply.** No tool really runs, and synthetic histories are one sentence long. Real, longer histories may pull harder toward the old task. The agent got the request text, not the router's own instructions, which the results do not save.
- **The check is small.** It covers 9 misroutes, 7 of them the baseline's, judged by the same model family.
