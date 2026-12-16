# Routing experiments

These test which agent the router picks for a request (the live routing test, T5). One runner tests every idea, so only the idea differs between two results. People, tasks and agents are synthetic.

| What | Where |
|---|---|
| How to run, practise, or repeat one errored request | `python -m evals.run --help` |
| Results against the targets, every wrong answer with its cause and trace, no API key needed | `python -m evals.report` |
| The same, for another results folder | `python -m evals.report evals/results/claude-sonnet-5-5` |
| Run on another router model and provider (defaults: `muse-spark-1.3`, meta.ai, temperature 0) | `EVAL_MODEL=claude-sonnet-5-5 EVAL_BASE_URL=https://api.anthropic.com/v1 EVAL_TEMPERATURE=default python -m evals.run ...`; write results to their own folder with `--out` |
| Check saved results against committed code, no API key needed | `python -m evals.check_provenance` |
| What each run sent the router | [manifests/](manifests) |
| Compare search methods offline, no API key needed | `python -m evals.compare_search --help` |
| Targets, agent sizes and repeats | [gates.yaml](gates.yaml) |
| The requests: the 24 every design used, 2 held out from spec #6, and 24 unseen ones for the next experiment (`--queries`) | [routing_queries.yaml](routing_queries.yaml), [held_out_queries.yaml](held_out_queries.yaml), [unseen_requests.yaml](unseen_requests.yaml) |
| 37 fresh requests for the paired run, checked first (`--check`) | [fresh_requests.yaml](fresh_requests.yaml), `python -m evals.compare_search --queries evals/fresh_requests.yaml --check` |
| What each experiment changes | [experiments/](experiments) |
| Every answer the router gave | [results/](results), one file per experiment |
| What was decided, and why | [docs/adr/](../docs/adr) |

## Add an experiment

1. Add `experiments/<name>.py` with only what differs from the app. [experiments/\_\_init\_\_.py](experiments/__init__.py) lists the five things it can change, and what to do if an idea needs another.
2. Run it with `--practice`. This is free.
3. Commit it. A paid run refuses to start while any file is changed or untracked (except its own results file and the manifests of earlier runs), so each row's commit holds all the code that ran. Then run it with `--max-requests`. This makes paid model calls.
4. Add a row to the ledger below, with the run's `run_id`, `config_version` and decision record.

## The experiments

Every experiment asks one question: **does the router send a request to the right agent, the existing one that did the earlier work, or a new one for a new task?** Each one changes one thing and is run on the same requests, worlds and model. N01 and N02 are new tasks that look like old ones, so they should get a new agent.

| Experiment | What it is | Result |
|---|---|---|
| `baseline` | Today's app, unchanged. The router sees every agent's name and is told to reuse an existing agent where it can. | Right agent 59/60 and 60/60, but N01/N02 went to old agents 7 of 12 times, and the prompt is about 14k tokens at 1,000 agents. |
| `bm25_search` | Replace the full list with search. The router sees only the 5 newest agents and must call a keyword (BM25) search tool for older ones, with a strict rule: reuse only for the same item and the same job. | 46 duplicate agents, mostly because the router didn't search or ignored what it found. |
| `stricter_rule` | Keep the full list and change only the reuse rule to the strict one above, to separate the rule's effect from the search's. | N01/N02 fixed (0 of 12), but 18 duplicates: too strict. |
| `same_item` | Full list with a looser rule: reuse an agent when the request is about the same item (same email thread, booking, reminder or search), even if the job differs. | N01/N02 1 of 12, but still 6 duplicates (5 of them Q20, the sushi request). Today's rule was kept. |
| `short_list` | At most 10 agents: the 5 best keyword matches for the request and the 5 recent ones, each with its purpose and latest status, plus a search tool for the rest; today's rule. | Prompt 14k → 3.6k tokens, but 9 duplicates, 8 of them because the keyword match never surfaced the right agent. |
| `short_list` held out | Not a separate experiment: the same `short_list` code run on 2 requests (H01, H02) kept out of all design work, to check the design was not tuned to the 24. Same results file. | Both right, 12/12. Both are new tasks, so they don't test finding an existing agent. |
| `embedding_search` | Same as `short_list`, but the 5 matches are found by meaning (embeddings) instead of shared words, aimed at the 8 misses ("team retreat" vs "offsite catering"). | Offline: the right agent is listed for 100% of the original requests and 92% of the unseen ones. Live, on the unseen requests: missed the targets, as the full list did, but sent 2 of 12 new tasks to old agents (full list: 12 of 12) with a quarter of the prompt. Made the default as an exception, because sending a new task to an old agent is worse than making a duplicate agent (ADR 0003). |
| `explicit_choice` | `embedding_search`, plus a rule to pick one listed agent or NEW with a one-line reason, and the 3 most similar past routing decisions as examples. | On the fresh requests, scored the same as `embedding_search`, 1 wrong of 74, but it named 5 new agents "NEW", which the app would reuse. Not adopted (ADR 0004). |
| search comparison | Not a routing run. `compare_search.py` checks keyword, meaning and hybrid search with no model calls: only whether the right agent would be listed. | How `embedding_search` was chosen (ADR 0003). |

When `bm25_search` and `short_list` ran, "recent" meant the 5 agents created last. Since #21 it means the 5 used last. In the synthetic worlds these are the same agents.

Old Langfuse tags name the experiments differently: `arm:ask-v1` is `bm25_search`, `arm:rule-only-v1` is `stricter_rule`, `arm:shortlist` is `short_list`. New runs are tagged `arm:<experiment>`, `run:<run_id>` and `config:<config_version>`.

## How answers are scored

Each routed request gets one outcome, from the first agent the router dispatched to (`score` in [run.py](run.py)):

| The request is | The router | Outcome |
|---|---|---|
| Any | dispatched to no agent | `no_dispatch` |
| An existing task (it has an `owner`) | chose the owner | `correct` |
| An existing task | chose another existing agent | `wrong_agent` |
| An existing task | made up a new agent | `duplicate` |
| A new task (no `owner`) | created a new agent | `correct` |
| A new task | sent it to an existing agent | `wrong_agent` |
| Any | gave a blank name | `malformed` |
| Any | got no answer from the provider, after retries | `error`, counted apart and never as right or wrong |

A **wrong answer** is any outcome but `correct` and `error`. With 24 requests, 2 sizes and 3 repeats, a full run has 144: 120 existing tasks and 24 new ones. The report lists every wrong answer with its cause and trace, and its targets count three things: existing tasks right at each size, duplicates at each size, and the look-alike new tasks named in `gates.yaml` sent to an old agent.

The fresh requests ([fresh_requests.yaml](fresh_requests.yaml)) are judged differently, by the `paired` target in `gates.yaml`: against a `baseline` run of the same requests, at each size. Each request gets the outcome of more than half its answered runs, or `split`. An experiment may be wrong on at most 1 more request than the baseline, and may send no more new tasks to old agents. Duplicates are only reported, not counted as wrong. A request where the router searched and then chose no agent is counted as wrong, and also reported as its own outcome.

## Ledger

One row per run, so a reviewer can go from a decision to the code, the answers and the traces.

| Experiment | Question | Code commit | Results file | Langfuse | Decision record | Outcome | Provenance gaps |
|---|---|---|---|---|---|---|---|
| `baseline` | How does today's app route, with 100 and 1,000 agents? | `aea0d9e`, tag `exp/baseline`. On no branch; its file tree is identical to `d2a2fe8` on main | [baseline.csv](results/baseline.csv) | `arm:baseline`, 144 traces, release `aea0d9e` | Context for ADR 0001 and 0002 | The reference: right agent 59/60 and 60/60; N01/N02 wrong 7 of 12 | Limited to 3 model calls, not 8 (never used more than 2). Owner listed and searches not saved. Checked: every list shown rebuilds to the same size and length, 144/144. |
| `bm25_search` | Can search replace the full list? | Uncommitted at run time (release `b0bc010-dirty`); best match `6101996`, tag `exp/bm25_search` | [bm25_search.csv](results/bm25_search.csv) | `arm:ask-v1`, 144 traces, release `b0bc010-dirty` | ADR 0001 | Rejected: 46 duplicates | Uncommitted at run time, and PR #5 says the runner was tidied after the runs. The list shown was not saved, so it cannot be checked. What could be checked against committed code: every search the router made returns the right agent exactly as saved, 106/106; the first prompt is a fixed number of tokens off the baseline's in each world, as a fixed list of 5 would be. |
| `stricter_rule` | Is it the rule, not the search, that changes the result? | Uncommitted at run time (release `b0bc010-dirty`); best match `6101996`, tag `exp/stricter_rule` | [stricter_rule.csv](results/stricter_rule.csv) | `arm:rule-only-v1`, 144 traces, release `b0bc010-dirty` | ADR 0001 | Rejected: 18 duplicates | Uncommitted at run time. The list shown was not saved and there was no search, so no value can be rebuilt. The first prompt is 10 tokens shorter than the baseline's for all 144 requests: the same list and one fixed prompt change, though which change cannot be proven without the provider's tokenizer. |
| `same_item` | Does reusing for the same item, whatever the job, fix N01/N02 without duplicates? | `f4cc6e0`, tag `exp/same_item`, committed before the run | [same_item.csv](results/same_item.csv), added in `4082249` | Not traced | Issue #7 | Rejected: 6 duplicates; today's rule kept | Not traced. Model, list shown and owner listed not saved. The first prompt is 23 tokens shorter than the baseline's for all 144 requests. |
| `short_list` | Does a short list of 10 meet the targets while cutting the prompt? | `2ae0599`, tag `exp/short_list` | [short_list.csv](results/short_list.csv) | `arm:shortlist`, 144 traces, release `2ae0599` | ADR 0002, issue #11 | Not the default: missed all three targets | Checked: list size, length, owner listed and owner found rebuild as saved, 156/156 and 48/48. |
| `short_list` held out | Was the design tuned to the 24 requests? | `602a2e6`, tag `exp/short_list-held-out` | [short_list.csv](results/short_list.csv), `queries` = `held_out_queries` | `arm:shortlist`, 12 traces, release `602a2e6` | ADR 0002, issue #11 | Both right, 12/12 | As `short_list`. |
| `baseline` on the unseen requests | How does today's app route requests nobody designed for? Run twice to measure noise. | `08c5e5e` | [baseline.csv](results/baseline.csv) and [baseline_rerun.csv](results/baseline_rerun.csv), `queries` = `unseen_requests` | `run:baseline-20261216T075558-08c5e5e`, `run:baseline-20261216T075635-08c5e5e` | ADR 0003, issue #22 | Missed the targets: right 54, 53 / 56, 55; U21/U22 wrong 12 of 12 in both runs. The two runs differ by at most 1. | The rerun ran from a second checkout of `08c5e5e`, because a run started in the same second would have had the same `run_id`. |
| `embedding_search` | Does finding agents by meaning fix the short list's misses, on unseen requests? | `08c5e5e` | [embedding_search.csv](results/embedding_search.csv) | `run:embedding_search-20261216T075558-08c5e5e` | ADR 0003, issue #22 | Made the default as an exception: missed the targets, as the full list did, but U21/U22 wrong 2 of 12 (full list: 12 of 12), and a quarter of the prompt. Sending a new task to an old agent counts as worse than making a duplicate agent. | Two requests hit the provider's rate limit and were run again from `32efee1` (results commit only, same code); the second shows as `32efee1-dirty` because the first one's results were not yet committed. |
| `short_list` on the unseen requests | How does BM25 compare on the same requests? | `08c5e5e` | [short_list.csv](results/short_list.csv), `queries` = `unseen_requests` | `run:short_list-20261216T075558-08c5e5e` | ADR 0003, issue #22 | Worst of the three: right 47 / 44, 20 duplicates, 9 of them because search missed the right agent. | |
| paired run on the fresh requests: `baseline`, `embedding_search`, `explicit_choice` | Does ADR 3's default hold against the baseline on fresh requests, and does an explicit choice with past decisions help? | `d42ad3c`, tag `exp/explicit_choice` | [baseline.csv](results/baseline.csv), [embedding_search.csv](results/embedding_search.csv), [explicit_choice.csv](results/explicit_choice.csv), `queries` = `fresh_requests`, 1 repeat | `run:baseline-20261216T103921-d42ad3c`, `run:embedding_search-20261216T103924-d42ad3c`, `run:explicit_choice-20261216T103926-d42ad3c` | ADR 0004, issue #29 | Paired target met at both sizes. Wrong answers 7, 1, 1 of 74, of which 3 of the baseline's are duplicates. ADR 3 confirmed. `explicit_choice` not adopted: it named 5 new agents "NEW". | `explicit_choice`'s manifest does not record how its examples were chosen (added after the run, in `d1a8073`), so check commit `d42ad3c`. The `NEW: <reason>` lines were not saved. |
| paired run on `claude-sonnet-5-5`: `baseline`, `embedding_search` | Does ADR 3's default hold on a Claude router? | `00fd503`, results in `d4564a3` and `84f88d0` | [results/claude-sonnet-5-5/](results/claude-sonnet-5-5), `queries` = `fresh_requests`, 1 repeat; `python -m evals.report evals/results/claude-sonnet-5-5` | `run:baseline-20261216T120247-00fd503`, `run:embedding_search-20261216T120423-d4564a3` | ADR 0004, issue #30 | Paired target met at both sizes. Wrong answers 8 and 3 of 74, of which 2 of the baseline's are duplicates. First prompt at 1,000 agents 21,956 → 5,067 tokens. | Temperature is the provider's default, because this model rejects any other, so a rerun may differ. The app names `claude-sonnet-4`, which is retired on the Anthropic API. |
| execution check | What does each misroute of the paired run cost? | `b1ceae6` | [execution_check.csv](results/execution_check/execution_check.csv), `python -m evals.execution_check` | Not traced | ADR 0004, issue #29 | 1 wrong answer of 9 misroutes, a new task sent to an old agent | Judges the first reply only; no tool runs. |
| search comparison | Which search lists the right agent most often, offline? | PR #23 | [results/search/](results/search) | No model calls | ADR 0003 | Embeddings chosen | |

Traces of the older runs (`baseline`, `bm25_search`, `stricter_rule`) carry only the request ID (`step_id`) and the variant: their prompts, the agents listed and the tags cannot be read through the Langfuse API. `short_list` traces also record the agents listed and the searches. Rows from before this change have `trace_url`, `run_id` and `config_version` "not recorded".

## Manifests

Every paid run writes a manifest before its first request: the code, the exact prompt and tools, the model, the settings and the data it used. Its `config_version` is stamped on every trace and results row, so any answer can be traced to the setup that produced it, and two runs can be compared field by field.

Each paid run writes `manifests/<run_id>.json` before its first request and never changes it; `<run_id>.done.json` records when it finished. `run_id` is `<experiment>-<UTC time to the second>-<commit>`. The manifest holds the commit, the system prompt as sent (with the experiment's rule), the tools, the model, the runner's settings (list mode, search method, call limit, parallel requests, attempts, temperature), how agents are ranked (search method, embedding model and fastembed version, a hash of the card text), the request file, `gates.yaml` with its targets and `roster_gen.py` with their hashes, sizes and repeats, and the Python and package versions. `config_version` is a short hash of the config and retrieval parts: two runs with the same one sent the router the same thing. Every row and trace carries the `run_id` and `config_version`, and the report warns if the provider answered with a model other than the one asked for. A practice run prints its `config_version` and writes nothing.

Runs from before manifests have none; the ledger gives their commit and what was saved.

## About the first results

The results of 15 December 2026 came from two earlier runners. The current runner sends the same requests: all 1,659 were compared, with the saved answers played back and no paid calls. Only the cache key differs: it names the run, and the model never sees it. One thing now works as in the app: an experiment that offers no search tool answers a search with "delivered". The earlier runner of `stricter_rule` and `same_item` searched anyway, but the router never asked it to. `server/tests/test_eval_run.py` keeps a fingerprint of every request in a shorter run of each experiment, so a change to the runner can be checked the same way. The files were then given the current names and columns, without changing any value.

- "not recorded" means that the earlier runner did not save that value.
- `baseline` was limited to 3 model calls per request. It never used more than 2, so the current limit would not have changed it.
- Their Langfuse tags and commits are in the ledger above.
