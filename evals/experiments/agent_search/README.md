# Experiment 1: search instead of the full agent list

A prototype, not a fix. It was rejected; the [decision record](../../../docs/adr/0001-do-not-replace-agent-list-with-search.md) explains why. Nothing in `server/` uses this code.

## Files

- `run.py`: the prototype and its test runner.
- `results.csv`: all 288 runs (2 options × 2 sizes × 24 queries × 3 repeats).
- `summarise.py`: prints the results next to the baseline.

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

The queries are in `evals/routing_queries.yaml`. People, tasks and agents are synthetic.

## How the results were made

`results.csv` came from a rougher version of `run.py`, on 15 December 2026. The code was then tidied. An offline check confirmed that both versions give the same prompts, tool definition and search results. The model runs were not repeated. Columns were renamed, and the option called `ask` is now `search`.

The runs were uploaded to Langfuse afterwards, under the original names:

| Here | Langfuse tag |
|---|---|
| `search` | `arm:ask-v1` |
| `rule` | `arm:rule-only-v1` |
| both | `stage:fix-test` |
