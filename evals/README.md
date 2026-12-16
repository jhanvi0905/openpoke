# Routing experiments

These test which agent the router picks for a request (the live routing test, T5). One runner tests every idea, so only the idea differs between two results. People, tasks and agents are synthetic.

| What | Where |
|---|---|
| How to run, practise, or repeat one errored request | `python -m evals.run --help` |
| Results against the targets, every wrong answer with its cause and trace, no API key needed | `python -m evals.report` |
| What differs between two runs' configs | `python -m evals.report --diff <run_a> <run_b>` |
| Check saved results against committed code, no API key needed | `python -m evals.check_provenance` |
| What each run sent the router | [manifests/](manifests), and [manifests/reconstructed/](manifests/reconstructed) for runs before manifests |
| Compare search methods offline, no API key needed | `python -m evals.compare_search --help` |
| Targets, agent sizes and repeats | [gates.yaml](gates.yaml) |
| The requests: the 24 every design used, 2 held out from spec #6, and 24 unseen ones for the next experiment (`--queries`) | [routing_queries.yaml](routing_queries.yaml), [held_out_queries.yaml](held_out_queries.yaml), [unseen_requests.yaml](unseen_requests.yaml) |
| What each experiment changes | [experiments/](experiments) |
| Every answer the router gave | [results/](results), one file per experiment |
| What was decided, and why | [docs/adr/](../docs/adr) |

## Add an experiment

1. Add `experiments/<name>.py` with only what differs from the app. [experiments/\_\_init\_\_.py](experiments/__init__.py) lists the four things it can change, and what to do if an idea needs a fifth.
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
| `embedding_search` | Same as `short_list`, but the 5 matches are found by meaning (embeddings) instead of shared words, aimed at the 8 misses ("team retreat" vs "offsite catering"). | Offline: the right agent is listed for 100% of the original requests and 92% of the unseen ones. Live run: #22. |
| search comparison | Not a routing run. `compare_search.py` checks keyword, meaning and hybrid search with no model calls: only whether the right agent would be listed. | How `embedding_search` was chosen (ADR 0003). |

When `bm25_search` and `short_list` ran, "recent" meant the 5 agents created last. Since #21 it means the 5 used last. In the synthetic worlds these are the same agents.

Old Langfuse tags name the experiments differently: `arm:ask-v1` is `bm25_search`, `arm:rule-only-v1` is `stricter_rule`, `arm:shortlist` is `short_list`. New runs are tagged `arm:<experiment>`, `run:<run_id>` and `config:<config_version>`.

## Ledger

One row per run, so a reviewer can go from a decision to the code, the answers and the traces. The `config_version` of a past run is from its reconstructed manifest: the prompt and tools as the current runner renders them, which #16 showed sends the same requests as the runners that made these results.

| Experiment | Question | Code commit | Results file | Langfuse | Config version | Decision record | Outcome | Provenance gaps |
|---|---|---|---|---|---|---|---|---|
| `baseline` | How does today's app route, with 100 and 1,000 agents? | `aea0d9e`, tag `exp/baseline`. On no branch; its file tree is identical to `d2a2fe8` on main | [baseline.csv](results/baseline.csv) | `arm:baseline`, 144 traces, release `aea0d9e` | `74bb96df9310` | Context for ADR 0001 and 0002 | The reference: right agent 59/60 and 60/60; N01/N02 wrong 7 of 12 | Limited to 3 model calls, not 8 (never used more than 2). Owner listed and searches not saved. Checked: every list shown rebuilds to the same size and length, 144/144. |
| `bm25_search` | Can search replace the full list? | Uncommitted at run time (release `b0bc010-dirty`); best match `6101996`, tag `exp/bm25_search` | [bm25_search.csv](results/bm25_search.csv) | `arm:ask-v1`, 144 traces, release `b0bc010-dirty` | `840c458a2d48` | ADR 0001 | Rejected: 46 duplicates | Uncommitted at run time, and PR #5 says the runner was tidied after the runs. The list shown was not saved, so it cannot be checked. What could be checked against committed code: every search the router made returns the right agent exactly as saved, 106/106; the first prompt is a fixed number of tokens off the baseline's in each world, as a fixed list of 5 would be. |
| `stricter_rule` | Is it the rule, not the search, that changes the result? | Uncommitted at run time (release `b0bc010-dirty`); best match `6101996`, tag `exp/stricter_rule` | [stricter_rule.csv](results/stricter_rule.csv) | `arm:rule-only-v1`, 144 traces, release `b0bc010-dirty` | `4ae56b4a2fa8` | ADR 0001 | Rejected: 18 duplicates | Uncommitted at run time. The list shown was not saved and there was no search, so no value can be rebuilt. The first prompt is 10 tokens shorter than the baseline's for all 144 requests: the same list and one fixed prompt change, though which change cannot be proven without the provider's tokenizer. |
| `same_item` | Does reusing for the same item, whatever the job, fix N01/N02 without duplicates? | `f4cc6e0`, tag `exp/same_item`, committed before the run | [same_item.csv](results/same_item.csv), added in `4082249` | Not traced | `0f5afda1d271` | Issue #7 | Rejected: 6 duplicates; today's rule kept | Not traced. Model, list shown and owner listed not saved. The first prompt is 23 tokens shorter than the baseline's for all 144 requests. |
| `short_list` | Does a short list of 10 meet the targets while cutting the prompt? | `2ae0599`, tag `exp/short_list` | [short_list.csv](results/short_list.csv) | `arm:shortlist`, 144 traces, release `2ae0599` | `e70cfe09660d` | ADR 0002, issue #11 | Not the default: missed all three targets | Checked: list size, length, owner listed and owner found rebuild as saved, 156/156 and 48/48. |
| `short_list` held out | Was the design tuned to the 24 requests? | `602a2e6`, tag `exp/short_list-held-out` | [short_list.csv](results/short_list.csv), `queries` = `held_out_queries` | `arm:shortlist`, 12 traces, release `602a2e6` | `e70cfe09660d` | ADR 0002, issue #11 | Both right, 12/12 | As `short_list`. |
| `embedding_search` | Does finding agents by meaning fix the short list's 8 misses? | Not run yet | | | | ADR 0003 | Live run: #22 | |
| search comparison | Which search lists the right agent most often, offline? | PR #23 | [results/search/](results/search) | No model calls | | ADR 0003 | Embeddings chosen | |

Traces of the older runs (`baseline`, `bm25_search`, `stricter_rule`) carry only the request ID (`step_id`) and the variant: their prompts, the agents listed and the tags cannot be read through the Langfuse API. `short_list` traces also record the agents listed and the searches. Rows from before this change have `trace_url`, `run_id` and `config_version` "not recorded".

## Manifests

Every paid run writes a manifest before its first request: the code, the exact prompt and tools, the model, the settings and the data it used. Its `config_version` is stamped on every trace and results row, so any answer can be traced to the setup that produced it, and two runs can be compared field by field.

Each paid run writes `manifests/<run_id>.json` before its first request and never changes it; `<run_id>.done.json` records when it finished. `run_id` is `<experiment>-<UTC time to the second>-<commit>`. The manifest holds the commit, the system prompt as sent (with the experiment's rule), the tools, the model, the runner's settings (list mode, search method, call limit, parallel requests, attempts, temperature), how agents are ranked (search method, embedding model and fastembed version, a hash of the card text), the request file, `gates.yaml` with its targets and `roster_gen.py` with their hashes, sizes and repeats, and the Python and package versions. `config_version` is a short hash of the config and retrieval parts: two runs with the same one sent the router the same thing. Every row and trace carries the `run_id` and `config_version`, and the report warns if the provider answered with a model other than the one asked for. A practice run prints its `config_version` and writes nothing.

Manifests for the runs before this are in `manifests/reconstructed/`, written by `python -m evals.reconstruct_manifests`. They are marked `"reconstructed": true` and list what could not be recovered, such as the environment and the start time.

## About the first results

The results of 15 December 2026 came from two earlier runners. The current runner sends the same requests: all 1,659 were compared, with the saved answers played back and no paid calls. Only the cache key differs: it names the run, and the model never sees it. One thing now works as in the app: an experiment that offers no search tool answers a search with "delivered". The earlier runner of `stricter_rule` and `same_item` searched anyway, but the router never asked it to. `server/tests/test_eval_run.py` keeps a fingerprint of every request in a shorter run of each experiment, so a change to the runner can be checked the same way. The files were then given the current names and columns, without changing any value.

- "not recorded" means that the earlier runner did not save that value.
- `baseline` was limited to 3 model calls per request. It never used more than 2, so the current limit would not have changed it.
- Their Langfuse tags and commits are in the ledger above.
