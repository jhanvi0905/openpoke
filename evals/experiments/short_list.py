"""short_list (traced as arm:shortlist): the app's short list instead of the full list.

The router sees at most 10 agents: the 5 best keyword (BM25) matches for the request and the 5 recent ones, each with
its purpose and latest status, plus a search tool for the rest; today's rule. Result: prompt 14k -> 3.6k tokens, but 9
duplicates, 8 of them because the keyword match never surfaced the right agent. Not the default: see ADR 2.
"""

from evals.experiments import Experiment

EXPERIMENT = Experiment(settings={"router_roster": "shortlist"})
