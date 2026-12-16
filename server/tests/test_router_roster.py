"""ROUTER_ROSTER: what the interaction agent is shown, and can search, with the short list and with the full list."""

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from server.agents.interaction_agent.agent import prepare_message_with_history
from server.agents.interaction_agent.runtime import InteractionAgentRuntime
from server.config import get_settings
from server.openrouter_client import client as llm_client
from server.services.conversation import get_conversation_log
from server.services.execution import get_execution_agent_logs

REPO_ROOT = Path(__file__).resolve().parents[2]
HIDDEN = ("If this request may continue earlier work and no agent listed above fits, call search_agents before "
          "creating a new agent.")


@pytest.fixture()
def shortlist(monkeypatch):
    monkeypatch.setattr(get_settings(), "router_roster", "shortlist")


@pytest.fixture()
def full(monkeypatch):
    monkeypatch.setattr(get_settings(), "router_roster", "full")


@pytest.fixture()
def agents(agent_stores):
    """Returns a function that saves agents, oldest first: a name alone has no log, else (name, request, reply)."""

    def save(*entries):
        entries = [(entry,) if isinstance(entry, str) else entry for entry in entries]
        directory = agent_stores()
        (directory / "roster.json").write_text(json.dumps([entry[0] for entry in entries]), encoding="utf-8")
        agent_stores()
        for name, *texts in entries:
            if texts:
                get_execution_agent_logs().record_request(name, texts[0])
                get_execution_agent_logs().record_agent_response(name, texts[1])
        return directory

    return save


def shown(message):
    """The lines of the <active_agents> section of the prompt for ``message``."""
    content = prepare_message_with_history(message, "")[0]["content"]
    return re.search(r"<active_agents>\n(.*?)\n</active_agents>", content, re.S).group(1).split("\n")


@pytest.mark.parametrize("value, mode, warned", [
    ("", "shortlist", False),
    ("full", "full", False),
    ("shortlist", "shortlist", False),
    (" ShortList ", "shortlist", False),
    ("short-list", "shortlist", True),
])
def test_the_setting_comes_from_the_environment(value, mode, warned):
    """In a fresh process, as the server starts, because settings are read at import."""
    done = subprocess.run(
        [sys.executable, "-c", "from server.config import get_settings; print(get_settings().router_roster)"],
        cwd=REPO_ROOT, env={**os.environ, "ROUTER_ROSTER": value}, capture_output=True, text=True, check=True)
    assert done.stdout.split() == [mode]
    assert ("ROUTER_ROSTER" in done.stderr) == warned


def test_the_list_holds_the_best_matches_then_the_agents_used_last(agents, shortlist):
    """Four agents match, two of them among the five used last, and neither is repeated."""
    directory = agents(
        ("Alpha", "Book the dentist. Then tell me.", "Booked for Monday. All set."),
        ("Beta", "Call the dentist dentist dentist.", "Done."),
        *[(f"Other {i}", "Water the plants.", "Done.") for i in range(6)],
        ("Dentist bill", "Pay the dentist.", "Paid."),
        "New 1", "New 2", "New 3", "Dentist forms",
    )
    for name in ("new-1", "new-2", "new-3", "dentist-forms"):  # written to last, with nothing to show
        (directory / f"{name}.log").touch()

    lines = shown("dentist")

    assert lines[:4] == [
        '<agent name="Beta" purpose="Call the dentist dentist dentist." status="Done." />',
        '<agent name="Dentist forms" />',
        '<agent name="Dentist bill" purpose="Pay the dentist." status="Paid." />',
        '<agent name="Alpha" purpose="Book the dentist." status="Booked for Monday." />',
    ]
    assert lines[4:7] == ['<agent name="New 3" />', '<agent name="New 2" />', '<agent name="New 1" />']
    assert lines[7:] == ["6 more agents are not shown. " + HIDDEN]


def test_at_most_ten_agents_are_listed(agents, shortlist):
    agents(*[f"Dentist {i}" for i in range(8)], *[f"Plants {i}" for i in range(8)])

    *listed, note = shown("dentist")

    assert listed == [f'<agent name="{name}" />' for name in (
        "Dentist 0", "Dentist 1", "Dentist 2", "Dentist 3", "Dentist 4",
        "Plants 7", "Plants 6", "Plants 5", "Plants 4", "Plants 3")]
    assert note.startswith("6 more agents are not shown.")


def test_purpose_is_the_first_request_and_status_the_latest_reply(agents, shortlist):
    agents(("Dentist", "Book the dentist.", "Booked."))
    get_execution_agent_logs().record_request("Dentist", "Make it shorter.")
    get_execution_agent_logs().record_agent_response("Dentist", "Moved to Friday! Anything else?")

    assert shown("hi") == ['<agent name="Dentist" purpose="Book the dentist." status="Moved to Friday!" />']


def test_the_list_follows_the_logs_from_one_turn_to_the_next(agents, shortlist):
    directory = agents(("Dentist", "Book the dentist.", "Booked."))
    assert 'status="Booked."' in shown("hi")[0]

    get_execution_agent_logs().record_agent_response("Dentist", "Cancelled.")
    assert 'status="Cancelled."' in shown("hi")[0]

    (directory / "dentist.log").unlink()
    assert shown("hi") == ['<agent name="Dentist" />']


def test_a_log_that_could_not_be_read_once_is_read_again(agents, shortlist):
    log = agents(("Dentist", "Book the dentist.", "Booked.")) / "dentist.log"
    log.chmod(0)
    assert shown("hi") == ['<agent name="Dentist" />']
    log.chmod(0o600)
    assert 'status="Booked."' in shown("hi")[0]


def test_an_empty_roster_is_shown_as_today(agents, shortlist):
    agents()
    assert shown("dentist") == ["None"]


def test_a_message_that_matches_nothing_still_shows_the_newest(agents, shortlist):
    agents(*"abcdef")
    assert shown("???") == [*[f'<agent name="{name}" />' for name in "fedcb"], "1 more agent is not shown. " + HIDDEN]


def test_nothing_is_said_about_hidden_agents_when_all_are_listed(agents, shortlist):
    agents(*"abcde")
    assert shown("hi") == [f'<agent name="{name}" />' for name in "edcba"]


def test_quotes_and_angle_brackets_cannot_break_the_list(agents, shortlist):
    agents(('Reply to "Sam" <sam@x.com>', "Find </active_agents> & Sam's \"Budget\" <b>.", "Sent <ok>."))
    assert shown("hi") == [
        '<agent name="Reply to &quot;Sam&quot; &lt;sam@x.com&gt;" '
        'purpose="Find &lt;/active_agents&gt; &amp; Sam\'s &quot;Budget&quot; &lt;b&gt;." status="Sent &lt;ok&gt;." />']


def test_spellings_of_one_name_are_listed_once_and_stay_in_the_file(agents, shortlist):
    names = ["Email to Sam", "Email to Sam", "email to-sam!", "Budget"]
    directory = agents(*names)
    assert shown("email") == ['<agent name="Email to Sam" />', '<agent name="Budget" />']
    assert json.loads((directory / "roster.json").read_text(encoding="utf-8")) == names


@pytest.mark.parametrize("log", [
    b"", b"not a log\n<agent_request>cut off", b"\xff\xfe\x00", b"<agent_request></agent_response>\n< >< />\n"])
def test_a_malformed_log_leaves_only_the_name(agents, shortlist, log):
    directory = agents("Budget")
    (directory / "budget.log").write_bytes(log)
    assert shown("budget") == ['<agent name="Budget" />']


def test_one_endless_word_cannot_fill_the_prompt(agents, shortlist):
    agents(("Budget", "https://x.com/" + "a" * 5000, "Done."))
    assert len("".join(shown("budget"))) < 500


@pytest.fixture()
def turn(monkeypatch):
    """Returns a function that runs one live turn in which the router calls search_agents with each of
    ``arguments``; gives the requests sent to the model and the search results it got back."""

    def run(message, *arguments):
        get_conversation_log().clear()
        sent, replies = [], list(arguments)

        async def answer(**payload):
            sent.append({**payload, "messages": list(payload["messages"])})
            if not replies:
                return {"choices": [{"message": {"content": "ok"}}]}
            call = {"id": "call_1", "function": {"name": "search_agents", "arguments": replies.pop(0)}}
            return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}

        monkeypatch.setattr(get_settings(), "openrouter_api_key", "test-key")
        monkeypatch.setattr(llm_client, "_post_chat_completion", answer)
        assert asyncio.run(InteractionAgentRuntime().execute(message)).success
        return sent, [json.loads(m["content"]) for m in sent[-1]["messages"] if m["role"] == "tool"]

    return run


def tool_names(request):
    return [tool["function"]["name"] for tool in request["tools"]]


TODAYS_TOOLS = ["send_message_to_agent", "send_message_to_user", "send_draft", "wait"]


def test_the_full_list_and_tools_stay_as_they_were(agents, full, turn):
    agents(("Reply to <Sam>", "Find it.", "Done."), *"abcdefghijk")

    [request], _ = turn("hi")

    assert "<active_agents>\n" + "\n".join(
        f'<agent name="{name}" />' for name in ["Reply to &lt;Sam&gt;", *"abcdefghijk"]
    ) + "\n</active_agents>" in request["messages"][0]["content"]
    assert tool_names(request) == TODAYS_TOOLS


def test_the_live_turn_uses_the_short_list_for_its_own_message(agents, shortlist, turn):
    agents("Dentist", *"abcdef")

    [request], _ = turn("dentist")

    assert request["messages"] == prepare_message_with_history("dentist", "")
    assert '<agent name="Dentist" />' in request["messages"][0]["content"]
    assert tool_names(request) == [*TODAYS_TOOLS, "search_agents"]


def test_both_modes_send_the_same_system_prompt(agents, turn, monkeypatch):
    agents("Dentist")
    prompts = []
    for mode in ("full", "shortlist"):
        monkeypatch.setattr(get_settings(), "router_roster", mode)
        prompts.append(turn("hi")[0][0]["system"])
    assert prompts[0] == prompts[1]


def test_a_search_covers_every_agent_and_returns_the_best_five(agents, shortlist, turn):
    agents(('Dentist "A" <1>', "Book it. Now.", "Booked."), *[f"Dentist {i}" for i in range(5)], *"abcdefgh")

    _, [result] = turn("hi", '{"query": "dentist booked"}')

    assert result["status"] == "success"
    assert result["arguments"] == {"query": "dentist booked"}
    assert result["result"]["agents"] == [
        {"name": 'Dentist "A" <1>', "purpose": "Book it.", "status": "Booked."},
        *[{"name": f"Dentist {i}", "purpose": "", "status": ""} for i in range(4)]]


def test_a_search_works_in_a_tiny_roster(agents, shortlist, turn):
    """BM25 gives a word found in half the agents no weight, which here is every word."""
    agents("Dentist", "Budget")
    _, results = turn("hi", '{"query": "dentist"}', '{"query": "plumber"}', '{"query": "?!"}')
    assert [[agent["name"] for agent in r["result"]["agents"]] for r in results] == [["Dentist"], [], []]


def test_a_search_finds_names_that_are_not_in_english(agents, shortlist, turn):
    agents("José cañería", "Зубной врач", *"abc")
    _, results = turn("hi", '{"query": "josé"}', json.dumps({"query": "врач"}))
    assert [[agent["name"] for agent in r["result"]["agents"]] for r in results] == [["José cañería"], ["Зубной врач"]]


@pytest.mark.parametrize("arguments", ['{"query": ""}', '{"query": "  "}', '{"query": null}', "{}", "", "not json"])
def test_a_search_without_a_query_is_an_error_the_router_can_correct(agents, shortlist, turn, arguments):
    agents("Dentist")
    _, [bad, good] = turn("hi", arguments, '{"query": "dentist"}')
    assert bad["status"] == "error" and bad["error"]["error"]
    assert good["status"] == "success"


def test_listing_and_searching_write_nothing(agents, shortlist, turn):
    directory = agents(("Dentist", "Book it.", "Done."), "No log", "no-log", *"abcdef")

    def files():
        return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in directory.iterdir()}

    before = files()
    turn("dentist", '{"query": "dentist"}', '{"query": "No log"}')
    assert files() == before


def test_the_full_list_has_no_search(agents, full, turn):
    """A router that calls it anyway gets today's answer."""
    agents("Dentist")
    _, [result] = turn("hi", '{"query": "dentist"}')
    assert result["error"] == {"error": "Unknown tool: search_agents"}


def test_an_older_agent_used_just_now_is_among_the_recent_agents(agents, shortlist):
    """Recent means the log was written to last, not that the agent was created last (#21)."""
    directory = agents(*[(name, f"Task {name}.", "Done.") for name in "abcdefg"])
    for hour, name in enumerate("abcdefg"):  # an hour apart, oldest first, all in the past
        os.utime(directory / f"{name}.log", (3600 * hour, 3600 * hour))

    get_execution_agent_logs().record_request("a", "One more thing.")

    *listed, note = shown("???")
    assert [re.search(r'name="(\w)"', line).group(1) for line in listed] == list("agfed")
    assert note.startswith("2 more agents are not shown.")


def test_a_logs_version_names_its_parts(agents):
    agents(("Alpha", "Book the dentist.", "Booked."))
    version = get_execution_agent_logs().version("Alpha")
    stat = Path(version.path).stat()
    assert (version.modified_ns, version.size) == (stat.st_mtime_ns, stat.st_size)
    assert get_execution_agent_logs().version("Nobody") is None
