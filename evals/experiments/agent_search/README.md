# Experiment 1: BM25 search instead of the full agent list

A prototype, not a fix. It was rejected; the [decision record](../../../docs/adr/0001-do-not-replace-agent-list-with-search.md) explains why. Nothing in `server/` uses this code.

The router sees the 5 most recent agents and a `search_agents` tool. The router writes a keyword query. BM25 ranks every agent by its name, purpose and status, and returns the top 5. No embeddings were used. The reuse rule in the prompt is also stricter.

## Files

- `run.py`: the prototype and its test runner.
- `results.csv`: all 288 runs (2 options × 2 sizes × 24 queries × 3 repeats).
- `results_same_item.csv`: all 144 `same-item` runs (2 sizes × 24 queries × 3 repeats).
- `summarise.py`: prints the results next to the baseline, against the live targets. "Open" means a missing or errored request could still decide the target.

## See the results

No API key needed:

```
python -m evals.experiments.agent_search.summarise
```

## Run it again

This makes paid model calls, and needs the same API key as `evals/run_t5.py`. Answers can vary between runs.

```
python -m evals.experiments.agent_search.run --arm search --out /tmp/search.csv
python -m evals.experiments.agent_search.run --arm rule --out /tmp/rule.csv
```

Rows are added to the `--out` file, never overwritten, so start a new run with a new file. One row is one routed request.

## The `same-item` option

For [#7](https://github.com/jhanvi0905/openpoke/issues/7). The router sees the full list and tools, as today. Only the reuse line changes: reuse an agent when the request is about the same item, even if the user now wants something different done with it. The wording gets one run and is not changed afterwards.

```
python -m evals.experiments.agent_search.run --arm same-item --out evals/experiments/agent_search/results_same_item.csv
```

Result, 15 December 2026: the rule missed two of the three live targets, so today's rule stays.

| Agents | Existing tasks right (target 58 of 60) | Duplicates (target 0) | N01/N02 wrong (target 2 of 12 in total) |
|---|---|---|---|
| 100 | 56 of 60 | 4 | 0 of 6 |
| 1,000 | 57 of 60 | 2 | 1 of 6 |

Five of the 6 duplicates are Q20, a question about sushi places near Shinjuku that belongs to "Tokyo Restaurant Search".

To run an errored request again, add its size, repeat and ID to the same command, for example `--sizes 1000 --seeds 2 --ids Q07`. The errored row stays in the file, and the summary uses the first answer each request got.

## The queries

The queries are in `evals/routing_queries.yaml`. People, tasks and agents are synthetic.

## How the results were made

`results.csv` came from a rougher version of `run.py`, on 15 December 2026. The code was then tidied. An offline check confirmed that both versions give the same prompts, tool definition and search results. The model runs were not repeated. Columns were renamed, and the option called `ask` is now `search` (BM25 search).

The runs were uploaded to Langfuse afterwards, under the original names:

| Here | Langfuse tag |
|---|---|
| `search` | `arm:ask-v1` |
| `rule` | `arm:rule-only-v1` |
| both | `stage:fix-test` |
