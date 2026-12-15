# Routing experiments

These test which agent the router picks for a request (the live routing test, T5). One runner tests every idea, so only the idea differs between two results. People, tasks and agents are synthetic.

| What | Where |
|---|---|
| How to run, practise, or repeat one errored request | `python -m evals.run --help` |
| Results against the targets, no API key needed | `python -m evals.report` |
| Compare search methods offline, no API key needed | `python -m evals.compare_search --help` |
| Targets, agent sizes and repeats | [gates.yaml](gates.yaml) |
| The requests: the 24 every design used, 2 held out from spec #6, and 24 unseen ones for the next experiment (`--queries`) | [routing_queries.yaml](routing_queries.yaml), [held_out_queries.yaml](held_out_queries.yaml), [unseen_requests.yaml](unseen_requests.yaml) |
| What each experiment changes | [experiments/](experiments) |
| Every answer the router gave | [results/](results), one file per experiment |
| What was decided, and why | [docs/adr/](../docs/adr) |

## Add an experiment

1. Add `experiments/<name>.py` with only what differs from the app. [experiments/\_\_init\_\_.py](experiments/__init__.py) lists the four things it can change, and what to do if an idea needs a fifth.
2. Run it with `--practice`. This is free.
3. Commit it, so that each row records the version it tested. Then run it with `--max-requests`. This makes paid model calls.

## About the first results

The results of 15 December 2026 came from two earlier runners. The current runner sends the same requests: all 1,659 were compared, with the saved answers played back and no paid calls. Only the cache key differs: it names the run, and the model never sees it. One thing now works as in the app: an experiment that offers no search tool answers a search with "delivered". The earlier runner of `stricter_rule` and `same_item` searched anyway, but the router never asked it to. `server/tests/test_eval_run.py` keeps a fingerprint of every request in a shorter run of each experiment, so a change to the runner can be checked the same way. The files were then given the current names and columns, without changing any value.

- "not recorded" means that the earlier runner did not save that value.
- `baseline` was limited to 3 model calls per request. It never used more than 2, so the current limit would not have changed it.
- In Langfuse, `bm25_search` has the tag `arm:ask-v1`, `stricter_rule` has `arm:rule-only-v1` and `short_list` has `arm:shortlist`. `same_item` was not traced. New runs are tagged with the experiment's name.
