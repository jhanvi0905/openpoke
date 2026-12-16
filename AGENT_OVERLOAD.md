# Agent overload in OpenPoke

The task: find agent overload in OpenPoke, fix it in code, include tests and evaluators, show the fix improved things, and flag other problems. The sections below follow that order.

**Reading time.** 2 minutes: the table below and §1. 5 minutes: add §2 (the fix) and §4 (why the numbers hold). §5 is the decision trail, one row per step, each linked to its ADR. Every number links to its source in [evals/README.md](evals/README.md).

**Before** is upstream: the router sees every agent. **After** is the shipped short list. The router results come from one run on 37 fresh requests, at 100 and 1,000 agents (74 routings), repeated with two router models:

| Measure | `muse-spark-1.3`: before → after | `claude-sonnet-5-5`: before → after |
|---|---|---|
| Router's first prompt at 1,000 agents | 14,150 → 3,587 tokens | 21,956 → 5,067 tokens |
| Wrong routes (any outcome but correct), of 74 | 7 → 1 | 8 → 3 |
| …of which a new task was sent to an old agent, of 16 | 4 → 1 | 6 → 3 |

The router's prompt is now the same size at any number of agents. Separately, an execution agent's prompt after 500 runs fell from 63,813 to 2,110 tokens (synthetic log, T1, [PR #37](https://github.com/jhanvi0905/openpoke/pull/37)).

**Terms:**
- **owner:** the existing agent a request belongs to.
- **duplicate:** a new agent made for a request that has an owner.
- **wrong reuse:** a new task sent to an old agent.
- **look-alike:** a new task that shares a person or topic with an old agent.
- **T1 and T2:** the regression tests for execution-agent history and for the router's list.
- **Request IDs:** Q and N (original set; N are new tasks), H (held out), U (unseen), F (fresh). See [evals/README.md § Datasets](evals/README.md#datasets).

## 1. Where it shows up

OpenPoke has one **router** (the interaction agent). For each message, the router reuses an existing **execution agent** or creates a new one. Agents are never removed, and four things grow with them:

| What grows | Code | Measured before any fix |
|---|---|---|
| The router's prompt lists every agent ever created, on every turn | [interaction_agent/agent.py](server/agents/interaction_agent/agent.py), `render_active_agents` | 10,915 tokens of names at 1,000 agents |
| Spellings of one name ("Email Sam", "email sam") become separate agents writing to one log | [execution/roster.py](server/services/execution/roster.py) | 300 agents from 300 spellings of 50 names |
| Each execution agent replays its whole log on every run, and receives the current request twice | [execution_agent/agent.py](server/agents/execution_agent/agent.py) | Prompt 4.1× larger at 50 past requests than at 5 |
| The router's conversation history, because summarization always fails | [summarization/](server/services/conversation/summarization) | 35 of 35 summarizer calls failed (Langfuse) |

The long list also hurts routing. Shown every agent, the router sent new tasks to an old agent for the same person in 7 of 12 baseline runs.

## 2. The fix

Before, the router saw every agent:

```text
<agent name="Nital project budget reply" />
<agent name="Rohan vendor quote" />
... one line per agent ever created
```

After, the app chooses at most 10 cards for the current message:

```text
<agent name="Alex Chen catering"
       purpose="Reply to Alex Chen's 'Offsite catering' email asking for vegetarian options."
       status="<first sentence of the agent's latest reply>" />
... 5 best matches by meaning, then the 5 agents used last
990 more agents are not shown. If this request may continue earlier work and no agent
listed above fits, call search_agents before creating a new agent.
```

- **purpose**: the first sentence of the agent's first request.
- **status**: the first sentence of its latest reply.

Both fields are read from the agent's log, with no model call. The prompt holds a bounded working set, and every other agent stays reachable on demand through `search_agents`, so no agent is lost when it leaves the list. Matching uses a local embedding model (bge-small). With it, "food for the team retreat" finds the "offsite catering" agent, although the two share no word. If the model cannot load, ranking falls back to BM25.

| Change | Code | PR |
|---|---|---|
| Short list of cards, plus a `search_agents` tool | [agent_search.py](server/services/execution/agent_search.py), [interaction_agent/](server/agents/interaction_agent) | [#13](https://github.com/jhanvi0905/openpoke/pull/13), [#23](https://github.com/jhanvi0905/openpoke/pull/23), [#34](https://github.com/jhanvi0905/openpoke/pull/34) |
| One agent per name, ignoring case, spacing and punctuation | [roster.py](server/services/execution/roster.py) | [#13](https://github.com/jhanvi0905/openpoke/pull/13) |
| Execution agents see their last 10 runs, a one-line note for older ones, and the request once | [execution_agent/agent.py](server/agents/execution_agent/agent.py) | [#37](https://github.com/jhanvi0905/openpoke/pull/37) |
| Summarizer gets its own timeout; a failed pass keeps the old summary; the router's history is capped | [summarization/](server/services/conversation/summarization) | Branch `fix/summarization-timeout`, not merged |

Kill switch: `ROUTER_ROSTER=full` restores the old behaviour without a deploy.

## 3. Tests and evaluators

Routing is **code-graded**: each answer gets a fixed outcome label from the agent the router dispatched to, so no judge sits between the result and the number.

| Eval | Checks | Command | Cost |
|---|---|---|---|
| Regression suite (code-graded) | T2: at most 10 agents listed, and the right one among them in at least 90% of requests. Sprawl: one agent per name. T1: an agent's prompt stays flat as its history grows. | `pytest server/tests` (360 pass) | Free |
| Offline recall@10 (code-graded) | Which ranking method lists the right agent, measured apart from the router's choice. Whether a new test request is fit to use. | `python -m evals.compare_search` | Free |
| Live routing (code-graded) | Which agent a real model routes each request to, at 100 and 1,000 agents | `python -m evals.run`, then `python -m evals.report` (the report needs no key) | Paid |
| Execution check (model-graded) | Whether a misrouted task still gets a correct answer. The LLM judge is not calibrated against human labels, so it informs and gates nothing. | `python -m evals.execution_check` | Paid |

[evals/README.md](evals/README.md) covers the results, the error analysis, the datasets, the graders and how to reproduce each number.

## 4. Did it improve things?

Yes, on both router models: see the table at the top. The look-alike result also holds on a second request set. On 24 unseen requests (3 repeats at each size), new tasks went to an old agent 12 of 12 times with the full list, and 2 of 12 with the short list.

Why the numbers can be trusted:
- **Pre-registered targets.** The pass marks and test requests were committed (tag `baseline`) before any fix.
- **No tuning on the test set.** The original 24 requests shaped the designs, so the final comparisons used held-out, unseen and fresh requests that no design was built on.
- **Run-to-run variance measured.** The baseline was run twice. The runs differed by at most 1 in any cell.
- **Paired comparison.** The deciding comparison ran baseline and new design on the same requests.
- **Evals changed only when they stopped separating designs.** On the original 24, embeddings hit the ceiling (100%), so those requests could not show a better method; the unseen set, with headroom left (92%), took over. The fixed live targets failed the other way: every design missed them, the full list included, so a paired target was added before the fresh run. Each change is dated, and marked as made before or after the run it judged ([how the targets changed](evals/README.md#graders-and-targets)).

The accepted cost, on the unseen requests at 1,000 agents: 53 of 60 follow-ups reached their owner, against 55 and 56 in the full list's two runs.

## 5. How each decision was made

**Takeaway:** finding the right agent and choosing it are separate failures, and each step fixed the one the last step exposed. Each row is one step. Its evidence produced the decision, and the decision set up the next row. Full reasoning: [ADRs 1–5](docs/adr).

| # | Evidence | Decision |
|---|---|---|
| 1 | Baseline: the router picked the right existing agent 59–60 times of 60, but its prompt grew without limit, and new tasks went to old agents 7 of 12 times. | Overload is mainly a cost problem. The targets were committed before any fix ([PR #4](https://github.com/jhanvi0905/openpoke/pull/4)). |
| 2 | The full list was replaced by a BM25 search tool, and the router made 46 duplicate agents. In 22 of them, search had returned the right agent and the router ignored it. In 19, it never searched. | Rejected. The app, not the router, chooses which agents are shown ([ADR 1](docs/adr/0001-do-not-replace-agent-list-with-search.md)). |
| 3 | The full list was kept and only the reuse rule changed: "reuse an agent only for the same item **and** the same job on it". Wrong reuse fell to 0, but duplicates rose to 18. A looser "same item" rule made 6. | The reuse rule is unchanged. Each wording trades one error for the other ([the three rules](evals/README.md#reuse-rules-tested), [#7](https://github.com/jhanvi0905/openpoke/issues/7)). |
| 4 | A short list of the 5 best BM25 matches and the 5 most recent agents cut the prompt by 75%. 8 of its 9 misses were wording: "retreat" never matched "offsite". | Not the default. Every wrong answer is now labelled retrieval or decision ([ADR 2](docs/adr/0002-keep-the-full-agent-list-as-default.md)). |
| 5 | Offline, the right agent was among the 10 listed in 100% of requests with embeddings, 95% with hybrid ranking and 85% with BM25. | Only embeddings get paid runs ([ADR 3](docs/adr/0003-find-agents-by-embeddings.md)). |
| 6 | On unseen requests, the right agent was listed in 120 of 120 runs, so every remaining error was the router's choice. The full list also missed the fixed targets. | Shipped as a recorded exception, with a rule for reversing it. A new task sent to an old agent counts as worse than a duplicate: it carries the old history into every later run, and nobody notices. A duplicate starts empty and can be merged ([ADR 3](docs/adr/0003-find-agents-by-embeddings.md#live-runs-22)). |
| 7 | Two test requests were faulty, and the baseline itself missed the fixed targets. | A check now rejects unfit requests before any run, and each design is judged against a baseline run on the same requests ([PR #35](https://github.com/jhanvi0905/openpoke/pull/35)). |
| 8 | Paired run: 1 wrong answer against 7. A rule asking for "one listed agent or NEW" created agents named "NEW". | Default confirmed. That rule rejected ([ADR 4](docs/adr/0004-keep-embeddings-after-the-paired-run.md)). |
| 9 | Langfuse: the same request took 2.4 s with 3,000 prompt tokens and with 8,900. Slow runs were spending their time in email search. | History is capped to save tokens. It does not make runs faster. T1 was rewritten: the old version passed an agent with no memory at all and failed any useful history ([ADR 5](docs/adr/0005-cap-execution-agent-history-at-10-turns.md)). |
| 10 | Langfuse: 35 of 35 summarizer calls failed at a hard-coded 60 s timeout. | Fixed on branch `fix/summarization-timeout`, not yet merged ([#32](https://github.com/jhanvi0905/openpoke/issues/32)). |

## 6. Other problems found

| Problem | Evidence | Fix |
|---|---|---|
| Summarization never succeeded, so the router's history grew without limit | Langfuse: 35 of 35 calls at ERROR | Own 180 s timeout, old summary kept on failure, history capped. On a branch, with tests. |
| Agent runs time out at 90 s because of email search, and the timeout does not stop the work (one run went on to 114 s) | Langfuse: 55–65 s per run in the search tool's own model calls ([#27](https://github.com/jhanvi0905/openpoke/issues/27#issuecomment-7767223550)) | Proposed: a time budget in [search_email/tool.py](server/agents/execution_agent/tasks/search_email/tool.py), and cancellation in [batch_manager.py](server/agents/execution_agent/batch_manager.py) |
| Spellings of one name wrote to one log, mixing two agents' histories ("C++" and "C#" already did) | Sprawl test | Fixed ([PR #13](https://github.com/jhanvi0905/openpoke/pull/13)) |
| The current request was sent twice. A plain cap would also have missed trigger runs and timed-out runs. | T1, plus a test for each case | Fixed ([PR #37](https://github.com/jhanvi0905/openpoke/pull/37)) |
| A tracing error could stop a user's turn | Tests | Fixed ([PR #13](https://github.com/jhanvi0905/openpoke/pull/13)) |
| Ranking blocked the server for 1.2 s after a restart, at 1,000 agents | Timing | Ranking moved to a worker thread, and cards cached ([PR #23](https://github.com/jhanvi0905/openpoke/pull/23)) |
| The router can create an agent named "NEW" | The `explicit_choice` experiment | Proposed: reject placeholder names in `send_message_to_agent` ([tools.py](server/agents/interaction_agent/tools.py)) |
| Connecting Gmail failed after Composio retired an endpoint | Every connect attempt returned 500 | Fixed ([PR #18](https://github.com/jhanvi0905/openpoke/pull/18)) |

## 7. Engineering safeguards

Tracing ([PR #2](https://github.com/jhanvi0905/openpoke/pull/2)): structure leaves the machine, content stays on it.
- Prompts, emails and tool results stay local unless `OPENPOKE_TRACE_CONTENT=1`. That setting is ignored in production.
- Thread IDs, message IDs and addresses are hashed with HMAC and a per-install key.
- Errors leave the machine as a category only.
- Prompt versioning: each prompt carries a hash of its template, so a behaviour change can be tied to a prompt change.
- During test runs, Gmail sends are blocked by an allowlist.
- Tracing fails open: a tracing failure cannot fail a turn.

Experiments ([evals/README.md § Provenance](evals/README.md#provenance)): every number traces back to its code, config and data.
- A paid run refuses to start on uncommitted code.
- Before its first request, it writes a manifest: the prompt and tools as sent, the model, the settings, and hashes of the data.
- Every results row and every trace carries the run's `config_version`.
- Every wrong answer links to its trace.

## 8. Limits

- Routing tests use synthetic worlds of 100 and 1,000 agents. Their filler agents have thin cards.
- The paired run was repeated once per design. A count of 0–3 can move by 1 from noise.
- Live runs stop at the routing choice. Answer quality was checked on 9 misroutes, by an LLM judge not calibrated against human labels.
- The routing evals send an empty conversation history ([#33](https://github.com/jhanvi0905/openpoke/issues/33)).
- The app's default model, `claude-sonnet-4`, is retired.

## Where to find things

| You want | Go to |
|---|---|
| Results, error analysis, datasets, how to reproduce | [evals/README.md](evals/README.md) |
| The reasoning behind each decision | [docs/adr/](docs/adr), 0001 → 0005 |
| The before and after of each change | The PRs, each with *Evidence* and *Merge Danger* sections: [#4](https://github.com/jhanvi0905/openpoke/pull/4), [#5](https://github.com/jhanvi0905/openpoke/pull/5), [#13](https://github.com/jhanvi0905/openpoke/pull/13), [#23](https://github.com/jhanvi0905/openpoke/pull/23), [#25](https://github.com/jhanvi0905/openpoke/pull/25), [#34](https://github.com/jhanvi0905/openpoke/pull/34), [#35](https://github.com/jhanvi0905/openpoke/pull/35), [#36](https://github.com/jhanvi0905/openpoke/pull/36), [#38](https://github.com/jhanvi0905/openpoke/pull/38), [#37](https://github.com/jhanvi0905/openpoke/pull/37) |
| Specs and open work | Issues [#3](https://github.com/jhanvi0905/openpoke/issues/3), [#6](https://github.com/jhanvi0905/openpoke/issues/6), [#17](https://github.com/jhanvi0905/openpoke/issues/17), [#27](https://github.com/jhanvi0905/openpoke/issues/27). Label [`deferred`](https://github.com/jhanvi0905/openpoke/issues?q=label%3Adeferred) means known and left for later. |
| The code of each past experiment | Git tags `baseline` and `exp/*` |
