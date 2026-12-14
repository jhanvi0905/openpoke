"""The full list, but an agent is reused only for the same item and the same job on it. Rejected: see ADR 1."""

from evals.experiments import Experiment

RULE = (
    "Reuse an agent only when the request continues the exact task on its card: the same object (the same email "
    "thread, booking, reminder or search) **and** the same job on it. The same person is not enough, and the same "
    "person plus a shared topic word is still not enough. For example, if an agent is replying to Sam's \"Contract "
    "renewal\" email, then \"Sam wants a call about pricing\" is a new task and gets a new agent."
)
EXPERIMENT = Experiment(rule=RULE)
