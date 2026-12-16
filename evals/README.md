# Evals: does the router send each request to the right agent?

## Overview

**Reading time.** 2 minutes: Results and Error analysis. To check one number, find its row in Results, then run its command in [Reproduce](#reproduce); every wrong answer links to its trace.

The fix in [AGENT_OVERLOAD.md](../AGENT_OVERLOAD.md) shows the router at most 10 agent cards instead of every agent: the 5 that best match the message by meaning, and the 5 used last. These evals measure what that costs and how routing can fail:

- **Retrieval failure:** the right agent is not on the list.
- **Decision failure:** the right agent is on the list, and the router picks another.

| Eval | Type | Grader | Runs |
|---|---|---|---|
| T1, T2, sprawl ([server/tests/](../server/tests)) | Regression: list size, recall of the right agent, one agent per name, a flat history | Code | Every change, free |
| Offline search comparison ([compare_search.py](compare_search.py)) | Retrieval: recall@10 of each ranking method | Code | Free, local model |
| Live routing ([run.py](run.py)) | Capability: which agent a real model routes to, at 100 and 1,000 agents | Code: the outcome of the first dispatch | Paid |
| Execution check ([execution_check.py](execution_check.py)) | Cost of a misroute: does the agent it went to still answer correctly? | LLM judge | Paid |

Routing is graded on its outcome: the agent the router dispatched to. Outcomes are fixed labels, so no judge model is needed ([Graders](#graders-and-targets)).

**Request sets.** Each request has an ID whose letter names its set ([Datasets](#datasets)):
- **Q and N:** the original 24. Q are existing tasks; N are new tasks, and N01/N02 are look-alikes.
- **H:** 2 held out from all design work.
- **U:** 24 unseen requests, written after the first designs. U21/U22 are the look-alikes.
- **F:** 37 fresh requests, for the paired run.

## Results

Shipped design: `embedding_search`. Counts are out of the N shown. The baseline was run twice on the unseen requests, and the runs differed by at most 1 in any cell, so treat a difference of 1 as noise.

**Live routing.** Each block is one request set on one router model. The columns are the same measures in every block, so a row can be read across models.

| Requests | Router | Design | Wrong answers | New look-alike task → old agent | Duplicates | Right agent on the list | First prompt at 1,000 agents |
|---|---|---|---|---|---|---|---|
| Unseen, N = 144 (24 × 2 sizes × 3 repeats) | `muse-spark-1.3` | `baseline` (full list), 2 runs | 22 and 25 | 12 and 12 of 12 | 10 and 11 | every agent is listed | 14,150 tokens |
| | `muse-spark-1.3` | `short_list` (BM25) | 34 | 5 of 12 | 20 | 105 of 120 | 3,612 |
| | `muse-spark-1.3` | **`embedding_search`** | **15** | **2 of 12** | **7** | **120 of 120** | **3,587** |
| Fresh, N = 74 (37 × 2 sizes) | `muse-spark-1.3` | `baseline` | 7 | 4 of 16 | 3 | every agent is listed | 14,150 |
| | `muse-spark-1.3` | **`embedding_search`** | **1** | **1 of 16** | **0** | 58 of 58 | **3,587** |
| | `muse-spark-1.3` | `explicit_choice` | 1 | 1 of 16 | 0 | 58 of 58 | 3,664 |
| Fresh, N = 74 (same requests) | `claude-sonnet-5-5` | `baseline` | 8 | 6 of 16 | 2 | every agent is listed | 21,956 |
| | `claude-sonnet-5-5` | **`embedding_search`** | **3** | **3 of 16** | **0** | no retrieval misses | **5,067** |

The two models count tokens differently, so compare prompt sizes within a model, not across.

**Offline recall@10.** The right agent among the 10 listed, at 1,000 agents and 3 seeds, with no model calls. The pass mark is 90%.

| Requests | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| Original 24 | 85% | **100%** | 95% |
| Unseen 24 | 75% | **92%** | 90% |

On the original 24, embeddings are at the ceiling (100%), so that set can no longer show a better method. The unseen set still has headroom. Offline recall counts only the 10 cards. Live, `embedding_search` had the right agent 120 of 120 times, because the router also found agents with `search_agents`.

**Execution check.** Of the paired run's 9 misroutes, 1 led to a wrong answer: a new task sent to an old agent.

**Regression tests.** 360 pass. At tag `baseline`, before any fix, 12 failed ([results/baseline_deterministic.txt](results/baseline_deterministic.txt)).

## Error analysis

We read the trace of every wrong answer and sorted it into a failure class. Each class decided the next design. `python -m evals.report` prints every wrong answer with its class and trace link.

| Stage | Failure class | Example | How often | What it led to |
|---|---|---|---|---|
| Retrieval | Right agent not listed, and search misses it, because the words differ | Q16 "food for the team retreat" vs the "Alex Chen catering" agent, whose card says "offsite" and "vegetarian" | 8 of 15 wrong in `short_list` | Rank by meaning: recall@10 85% → 100% (ADR 3) |
| Decision | Search found the right agent, and the router created a new one anyway | Q14 "Push our Friday meal to 2pm.": search returned "Lunch with Alex Chen", and the router created "Friday meal reschedule" | 22 of 46 duplicates in `bm25_search` | The app chooses the list. The router doesn't have to search for it (ADR 1) |
| Decision | Never searched | Q20 "Any good sushi places near Shinjuku…": a new "Sushi Shinjuku search" agent instead of "Tokyo Restaurant Search" | 19 of 46 | As above |
| Decision | A new task sent to an old agent with the same person or topic | U21 "Rohan has a fresh quote for a security audit" → "Rohan vendor quote" | 12 of 12 for the full list | Counted as the worst error, with its own target. `explicit_choice` was tried and rejected (ADRs 3 and 4) |
| Decision | Right agent listed, and a near-duplicate was created anyway | U13 "What hour did I pick for the family celebration on the 3rd?": a new "Family celebration lookup" agent instead of "Mom birthday reminder" | 6 of 6 baseline runs. All 7 duplicates of `embedding_search` on the unseen requests are this class | Accepted as the cheaper error (ADR 3) |
| Decision | The reuse rule was reworded, and one error turned into the other | The strict rule ([below](#reuse-rules-tested)) | N01/N02 wrong 7 → 0 of 12, duplicates 0 → 18 | Today's rule kept. Rule wording cannot fix both errors (ADR 1, [#7](https://github.com/jhanvi0905/openpoke/issues/7)) |
| Decision | Searched, then chose no agent | U19 | 2 runs | Became its own outcome, counted as wrong |
| Test data | The test case was faulty | U11: synthetic filler agents could own the request. U17: the request shares nothing with the owner's history | 2 of 24 unseen requests | A `--check` that rejects such requests before any run |

**Conclusion:** once embeddings fixed retrieval (120 of 120 listed), every remaining error was a decision. More search work could not help, so the work moved to the reuse decision and to fairer measurement.

## Datasets

**Synthetic agent worlds** ([roster_gen.py](roster_gen.py)). No real user has 1,000 agents, and every test request needs a known right answer.
- **Size and seed.** Each world has 100 or 1,000 agents in the app's own file formats. Seeds run 1–3, and timestamps are fixed, so a seed always rebuilds the same world.
- **16 owner agents,** all older than the 5 most recent agents, so the recency slots alone cannot find them.
- **Filler agents** share the owners' senders but not their topics.

**The seeded Gmail inbox.** The owners come from 16 made-up threads, each modelled on a real email. Every address is `*.example`. Each thread sets a trap:

| Trap | Threads | Became |
|---|---|---|
| New thread, known sender | "Budget review meeting" (Nital), "Pricing for Q2" (Meera) | Look-alikes N02 and N01 |
| Similar subject, different sender | "Project budget" / "…vendor quote", "Invoice #4821" / "#4812", "Weekend plans" / "Weekend hike" | Owners that differ by one word or digit |
| Same first name | Alex Chen and Alex Rivera | Q16 |
| Old or noisy | A contract closed two months ago, a newsletter, a receipt | An owner with finished work; threads that should never get an agent |

The app was run on this inbox with `OPENPOKE_BLOCK_SENDS=1`, so nothing was ever sent. A simulated week of use (Langfuse environment `usage-sim`, 91 runs, 27 agents) produced:
- the unseen requests;
- the latency split in ADR 5;
- the summarization failure in [#32](https://github.com/jhanvi0905/openpoke/issues/32).

**Request sets** ([requests/](requests)). Each set is committed before its first run and never edited.

| File | Contents | Why it exists |
|---|---|---|
| `routing_queries.yaml` | 24: 20 existing tasks, 4 new (N01 and N02 are look-alikes) | The baseline set, tag `baseline`. It shaped the designs, so it is weak evidence for them. |
| `held_out_queries.yaml` | 2 | Kept out of all design work |
| `unseen_requests.yaml` | 24 | No design had seen them |
| `fresh_requests.yaml` | 37, all passing `--check` | Two unseen requests were faulty |

## Graders and targets

**Routing outcome**, from the first agent dispatched (`score` in [run.py](run.py)):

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

A **wrong answer** is any outcome except `correct` and `error`.

**Targets**, in [gates.yaml](gates.yaml), pre-registered: committed before the runs they judge.
- **Fixed targets,** for each size:
  - at least 58 of 60 existing tasks right;
  - 0 duplicates;
  - look-alikes wrong at most 2 of 12 times.

  On the unseen requests the full list missed them too, so they could not tell designs apart.
- **Paired target,** for the fresh requests. Each design is judged against a baseline run on the same requests:
  - at most 1 more wrong request, where a duplicate does not count as wrong;
  - no more new tasks sent to old agents;
  - duplicates are reported only.

  This target replaced the fixed ones for the decision in ADR 4.

**How the targets changed.** A target changed only when it stopped separating designs, or when the file disagreed with its spec. The first word of each change says what was done. Only these rows changed; every other target is as set at tag `baseline`.

| Date | Change | Why | Made before the run it judges? |
|---|---|---|---|
| 14 Dec | **Set:** the original targets, tag `baseline` | Pass marks before any fix | Yes |
| 15 Dec | **Edited:** live targets taken from spec [#6](https://github.com/jhanvi0905/openpoke/issues/6); the live limit of 10 listed agents dropped, since T2 already sets it ([#14](https://github.com/jhanvi0905/openpoke/issues/14)) | The file and the spec disagreed | Yes |
| 15 Dec | **Edited:** look-alikes listed per request file ([#15](https://github.com/jhanvi0905/openpoke/issues/15)) | The unseen requests have their own look-alikes | Yes |
| 16 Dec | **Recorded, targets unchanged:** `embedding_search` made the default although it missed the fixed targets | The full list missed them too (53 to 56 of 60 right, 10 and 11 duplicates), so they could not tell designs apart (ADR 3) | No: decided after the run |
| 16 Dec | **Added:** the paired target ([#28](https://github.com/jhanvi0905/openpoke/issues/28)) | A target that compares designs on the same requests | Yes, before any run of the fresh requests |
| 16 Dec | **Edited:** T1 loosened ([#31](https://github.com/jhanvi0905/openpoke/issues/31), ADR 5) | The old T1 passed an agent with no history at all | It is a test, not a run: amended in the same PR as the history cap, with the reason in ADR 5 |
| 16 Dec | **Edited, path only:** request files moved to `requests/` | Tidying; content and hashes unchanged | Not a target change |

**The LLM judge** (execution check, `muse-spark-1.3`) labels whether the agent's first reply is correct. It is not calibrated against human labels, so it informs decisions and gates nothing.

## Threats to validity

- **Synthetic data.** Filler cards are thin ("Handle this: …"), so the owners may be easier to find by meaning than in real use. The inbox and its traps reduce this risk but do not remove it.
- **Small N.** The fresh runs have one repeat each. Wrong counts of 0 to 3 can move by 1 from noise alone.
- **Tuned on the first set.** The original 24 requests shaped every design. Held-out, unseen and fresh requests guard against this, and the decisive runs used only those.
- **Uncalibrated judge.** The execution check rests on 9 cases and an LLM judge that has not been checked against human labels.
- **No conversation history.** Every routed request starts with an empty conversation history ([#33](https://github.com/jhanvi0905/openpoke/issues/33)).
- **Not the app's model.** Most runs used `muse-spark-1.3`, not the app's default model. The decisive comparison was repeated on `claude-sonnet-5-5`.

## Reproduce

None of these needs an API key:

```bash
python -m pytest server/tests                                   # regression evals (360 pass)
python -m evals.report                                          # every result, target and wrong answer
python -m evals.report evals/results/claude-sonnet-5-5
python -m evals.compare_search --queries evals/requests/unseen_requests.yaml            # offline recall
python -m evals.compare_search --queries evals/requests/fresh_requests.yaml --check     # "All 37 requests pass."
```

**A paid run, in four steps:**
1. Add `experiments/<name>.py`, holding only what differs from the app.
2. Run `python -m evals.run <name> --practice`, which is free.
3. Commit.
4. Run it with `--max-requests N`.

To use another router, set `EVAL_MODEL`, `EVAL_BASE_URL` and `EVAL_TEMPERATURE`.

## Provenance

- **A clean tree.** A paid run refuses to start while any file is uncommitted.
- **A manifest first.** Before its first request, each run writes [manifests/](manifests)`<run_id>.json`: the commit, the prompt and tools as sent, the model, the settings, the ranking model's version, and hashes of the requests, `gates.yaml` and `roster_gen.py`.
- **`config_version`.** A version stamp: a hash of what the router is sent, stamped on every results row and every Langfuse trace (tags `run:<run_id>` and `config:<config_version>`). The same `config_version` means the router was sent the same thing.
- **Older runs.** Runs from before manifests are pinned by git tags `exp/*`, and `python -m evals.check_provenance` rebuilds what their router saw.

## Folder map, experiments and ledger

```text
evals/
├── run.py, report.py           live runner (paid) and report (free)
├── compare_search.py           offline recall, and the --check for new requests
├── execution_check.py          misroute cost, judged by an LLM
├── check_provenance.py         saved results against committed code
├── roster_gen.py               synthetic worlds
├── manifest.py, results_file.py
├── gates.yaml                  targets
├── experiments/                one file per design: what differs from the app
├── requests/                   the four request sets
├── manifests/                  one per paid run
└── results/                    every answer, one CSV per experiment
```

| Experiment | Changes | Outcome |
|---|---|---|
| `baseline` | Nothing: the full list | The reference |
| `bm25_search` | 5 newest agents, a BM25 search tool and the strict rule | Rejected: 46 duplicates (ADR 1) |
| `stricter_rule` | The full list with the strict rule | Rejected: 18 duplicates (ADR 1) |
| `same_item` | The full list with the same-item rule | Rejected: 6 duplicates ([#7](https://github.com/jhanvi0905/openpoke/issues/7)) |
| `short_list` | Up to 10 cards: the 5 best BM25 matches and the 5 most recent agents, plus `search_agents` | Not the default: 8 retrieval misses (ADR 2) |
| `embedding_search` | Up to 10 cards: the 5 best matches by embeddings and the 5 agents used last, plus `search_agents` | **Shipped** (ADRs 3 and 4) |
| `explicit_choice` | `embedding_search`, plus "one listed agent or NEW" with past decisions as examples | Rejected: it named agents "NEW" (ADR 4) |

### Reuse rules tested

The router's system prompt has one line telling it when to reuse an agent. Three versions were tested on the full list, 144 routings each on the original 24 requests. N01 and N02 are new tasks that look like old ones.

| Rule | Wording (abridged; exact text in the experiment file) | N01/N02 sent to an old agent, of 12 | Duplicates |
|---|---|---|---|
| Today's rule (kept) | "Always prefer to send messages to a relevant existing agent rather than starting a new one… Don't worry if the agent name is unrelated to the new task if it contains useful context." ([system_prompt.md](../server/agents/interaction_agent/system_prompt.md)) | 7 | 0 |
| Strict rule | "Reuse an agent only when the request continues the exact task on its card: the same object (the same email thread, booking, reminder or search) **and** the same job on it. The same person is not enough." ([stricter_rule.py](experiments/stricter_rule.py)) | 0 | 18 |
| Same-item rule | "Reuse an existing agent when the request is about the same item that agent worked on…, even if the user now wants something different done with it. Sharing only a person or a topic word is not enough." ([same_item.py](experiments/same_item.py)) | 1 | 6 |

<details>
<summary>Ledger: one row per paid run, with code, results, traces and known gaps (13 runs)</summary>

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

</details>

<details>
<summary>About the results of 15 December 2026, and old Langfuse tags</summary>

The results of 15 December 2026 came from two earlier runners. The current runner sends the same requests: all 1,659 were compared, with the saved answers played back and no paid calls. Only the cache key differs: it names the run, and the model never sees it. One thing now works as in the app: an experiment that offers no search tool answers a search with "delivered". The earlier runner of `stricter_rule` and `same_item` searched anyway, but the router never asked it to. `server/tests/test_eval_run.py` keeps a fingerprint of every request in a shorter run of each experiment, so a change to the runner can be checked the same way. The files were then given the current names and columns, without changing any value.

- "not recorded" means that the earlier runner did not save that value.
- `baseline` was limited to 3 model calls per request. It never used more than 2, so the current limit would not have changed it.
- Their Langfuse tags and commits are in the ledger above.

Old Langfuse tags name experiments differently: `arm:ask-v1` is `bm25_search`, `arm:rule-only-v1` is `stricter_rule`, and `arm:shortlist` is `short_list`. When `bm25_search` and `short_list` ran, "recent" meant the agents created last. Since [#21](https://github.com/jhanvi0905/openpoke/issues/21) it means the agents used last; in the synthetic worlds these are the same agents.

</details>
