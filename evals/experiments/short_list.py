"""The app's short list: the 5 best BM25 matches, the 5 newest agents and a search tool. Not the default: see ADR 2."""

from evals.experiments import Experiment

EXPERIMENT = Experiment(settings={"router_roster": "shortlist"})
