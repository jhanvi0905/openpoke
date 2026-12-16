"""embedding_search: short_list, but the 5 matches are found by meaning (embeddings) instead of shared words.

Aimed at short_list's 8 misses ("team retreat" vs "offsite catering"). Offline, the right agent is listed for 100% of
the original requests and 92% of the unseen ones. Not run live yet: #22. See ADR 3.

Needs the model: pip install -r server/requirements-search.txt. A paid run refuses to start without it.
"""

from evals.experiments import Experiment

EXPERIMENT = Experiment(settings={"router_roster": "shortlist", "router_search": "embedding"})
