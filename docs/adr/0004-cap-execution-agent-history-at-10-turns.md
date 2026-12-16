# 4. Cap an execution agent's history at 10 turns

Date: 2026-12-16. Status: accepted. Spec: [#31](https://github.com/jhanvi0905/openpoke/issues/31), part of [#27](https://github.com/jhanvi0905/openpoke/issues/27).

## Decision

An execution agent's prompt shows its last 10 runs in full, plus one line for older ones: how many, since when, and the first entry. Every run, whether the router or a trigger started it, logs a run line naming its request as it starts. A turn runs from one run line to the next. The current request is sent once, as the message. T1 is loosened to allow 10 turns.

## Why

- **This limits prompt size, not run time.** #31 assumed a long history makes runs slow. Langfuse showed otherwise. The same request took 2.4 s with 3,000 and with 8,900 prompt tokens. The runs that hit the 90 s timeout spend 55–65 s in `task_email_search`'s own model calls and 16–27 s fetching from Gmail. The agent's own model calls take 4–18 s.
- **Unbounded growth is still a fault.** A recurring agent adds a turn on every trigger run, and every later run pays for all of them. In a test, a daily agent's prompt grew from 883 tokens to 35,923 after 365 runs. With the cap it stays at 2,079 after 30 runs and after 365.
- **Turns start at run lines, not at requests or answers.** Trigger runs log no request, and a run that times out logs no answer. Splitting the log at either of those let such runs escape the cap, and when two runs of one agent overlapped, the current request could be sent twice.
- **10 turns, not 3.** No real agent has had more than 8 runs (91 traced runs, 27 agents, none from triggers), so 10 changes nothing seen today and still bounds long-running agents. With 3, agents doing multi-step work would lose older drafts and threads.
- **A one-line note, not a model-written summary.** A summary would add a model call to every run, and nothing shows that agents need one.

## T1 loosened

The old T1 required the prompt at 50 past requests to be within 5% of the prompt at 5. That allows at most about 4 turns, and a cap of 10 fails it. The goal "old agents must not cost more and more" did not choose 4 turns. The pass mark did, on the assumption that a longer history makes runs slow, which Langfuse has since disproved. So T1 is loosened, on purpose, and gains a check it never had. It now checks:

- The prompt at 500 past runs is within 5% of the prompt at 50, for routed runs, trigger runs, timed-out runs and logs written before run lines existed.
- The current request appears once.
- An agent with up to 8 past runs, the most any real agent has had, still sees all of them, so a cap cannot pass by throwing history away.

## Caveats

- The timings come from `muse-ember-1.1`, the model of the usage-sim runs, with 3 runs per arm. They are not from the app's default, `claude-sonnet-4`.
- An agent past 10 turns loses the detail of older ones. It can find a draft again with `gmail_list_drafts` (about 1 s). It can find a thread only with `task_email_search`, the slow tool.
- When two runs of one agent overlap, the first run's later work is logged after the second run's line, so it shows under the second run's turn. Nothing is lost or sent twice.

## Corrections

Earlier versions of this ADR said:
- The cap covered recurring agents, when trigger runs were not capped.
- No agent had more than 6 past requests. That counted requests, not runs, and T1's check used 6; it now uses 8.
- The amendment "adds a check instead of loosening one". It does loosen T1, as explained above.
