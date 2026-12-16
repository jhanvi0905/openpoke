# 4. Cap an execution agent's history at 10 turns

Date: 2026-12-16. Status: accepted. Spec: [#31](https://github.com/jhanvi0905/openpoke/issues/31), part of [#27](https://github.com/jhanvi0905/openpoke/issues/27).

## Decision

An execution agent's prompt shows its last 10 turns in full, and one line for older ones: how many, since when, and the first request. The current request is sent once, and requests that have not run yet are left out. T1 is amended to match.

## Why

- **This limits prompt size, not run time.** #31 assumed a long history makes runs slow. Langfuse showed otherwise. The same request took 2.4 s with 3,000 and with 8,900 prompt tokens. The runs that hit the 90 s timeout spend 55–65 s in `task_email_search`'s own model calls and 16–27 s fetching from Gmail. The agent's own model calls take 4–18 s.
- **Unbounded growth is still a fault.** Recurring agents such as `overnight-email-triage` add a turn on every run. On main their prompt grows until it costs too much or no longer fits the model.
- **10 turns, not 3.** No real agent has had more than 6 past requests (91 traced runs), so 10 changes nothing seen today and still bounds the recurring case. With 3, agents doing multi-step work would lose older drafts and threads.
- **A one-line note, not a model-written summary.** A summary would add a model call to every run, and nothing shows that agents need one.

## T1 amended

T1 required the prompt at 50 past requests to be within 5% of the prompt at 5. That allowed at most about 4 turns, so the test chose the design. It also passed with no history at all. The amendment adds a check instead of loosening one: the code passed the old T1 too. T1 now checks three things:

- The prompt at 500 past requests is within 5% of the prompt at 50.
- The current request appears once.
- An agent with up to 6 past turns still sees all of them.

## Caveats

- The timings come from `muse-ember-1.1`, the model of the usage-sim runs, with 3 runs per arm. They are not from the app's default, `claude-sonnet-4`.
- An agent past 10 turns loses the detail of older ones. It can find a draft again with `gmail_list_drafts` (about 1 s). It can find a thread only with `task_email_search`, the slow tool.
