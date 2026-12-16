"""baseline: the app as it ships, unchanged.

The router sees every agent's name and is told to reuse an existing agent where it can. Result: right agent 59/60
and 60/60, but new tasks that look like old ones (N01, N02) went to old agents 7 of 12 times, and the prompt is about
14k tokens at 1,000 agents. The starting point of ADRs 1 and 2.
"""

from evals.experiments import Experiment

EXPERIMENT = Experiment()
