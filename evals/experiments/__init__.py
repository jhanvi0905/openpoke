"""One file per experiment. Each says only how it differs from the app.

An experiment can change five things: the fields of ``Experiment``. If an idea needs something
else, extend the runner for every experiment in its own commit, and show that the existing
experiments still send identical requests before testing the idea.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path


@dataclass(frozen=True)
class Tool:
    """An extra tool. ``answer`` takes the arguments and returns the text for the router and the agents it shows."""

    schema: dict
    answer: Callable[[dict], tuple[str, list[str]]]

    @property
    def name(self) -> str:
        return self.schema["function"]["name"]


@dataclass(frozen=True)
class Experiment:
    """The defaults are the app as it ships."""

    rule: str = ""  # replaces the prompt's reuse line
    agent_list: Callable[[], str] | None = None  # renders <active_agents>, from the app's own roster and logs
    tools: tuple[Tool, ...] = ()
    settings: dict = field(default_factory=dict)  # of server.config.Settings
    examples: Callable[[str], str] | None = None  # for a request, text sent between <active_agents> and the request


NAMES = sorted(path.stem for path in Path(__file__).parent.glob("*.py") if path.stem != "__init__")


def load(name: str) -> Experiment:
    return import_module(f"evals.experiments.{name}").EXPERIMENT
