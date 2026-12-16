"""same_item: the full list with a looser rule.

Reuse an agent when the request is about the same item (the same email thread, booking, reminder or search), even if
the job differs. Result: N01/N02 wrong 1 of 12, but still 6 duplicates (5 of them Q20, the sushi request), so
today's rule was kept. Not traced in Langfuse. Rejected: see issue #7 and ADR 2.
"""

from evals.experiments import Experiment

EXPERIMENT = Experiment(rule=(
    "When using `send_message_to_agent`, reuse an existing agent when the request is about the same item that agent "
    "worked on (the same email thread, booking, reminder or search), even if the user now wants something different "
    "done with it. Pass the request on by using that agent's exact `agent_name`. Sharing only a person or a topic "
    "word is not enough: that is a new task and gets a new agent."
))
