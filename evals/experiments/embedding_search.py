"""The short list, with agents found by meaning: the winner of the offline comparison. See ADR 3.

Needs the model: pip install -r server/requirements-search.txt. A paid run refuses to start without it.
"""

from evals.experiments import Experiment

EXPERIMENT = Experiment(settings={"router_roster": "shortlist", "router_search": "embedding"})
