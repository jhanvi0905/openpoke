"""The full list, but an agent is reused for the same item, whatever the job on it. Rejected: see ADR 2."""

from evals.experiments import Experiment

EXPERIMENT = Experiment(rule=(
    "When using `send_message_to_agent`, reuse an existing agent when the request is about the same item that agent "
    "worked on (the same email thread, booking, reminder or search), even if the user now wants something different "
    "done with it. Pass the request on by using that agent's exact `agent_name`. Sharing only a person or a topic "
    "word is not enough: that is a new task and gets a new agent."
))
