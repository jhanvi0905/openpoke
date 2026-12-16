"""stricter_rule (traced as arm:rule-only-v1): keep the full list; change only the reuse rule.

The rule: reuse an agent only for the same item and the same job on it. Run to separate the rule's effect from the
search's in bm25_search. Result: N01/N02 fixed (0 of 12), but 18 duplicates: too strict. Rejected: see ADR 1.
"""

from evals.experiments import Experiment

RULE = (
    "Reuse an agent only when the request continues the exact task on its card: the same object (the same email "
    "thread, booking, reminder or search) **and** the same job on it. The same person is not enough, and the same "
    "person plus a shared topic word is still not enough. For example, if an agent is replying to Sam's \"Contract "
    "renewal\" email, then \"Sam wants a call about pricing\" is a new task and gets a new agent."
)
EXPERIMENT = Experiment(rule=RULE)
