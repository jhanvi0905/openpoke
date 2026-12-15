"""The unseen requests of issue #15 follow the rules the issue sets for them."""

from __future__ import annotations

import re

import pytest
import yaml

from evals.experiments import NAMES, load
from evals.report import EVALS_DIR, GATES


def read(name: str) -> dict:
    return yaml.safe_load((EVALS_DIR / name).read_text(encoding="utf-8"))


UNSEEN = read("unseen_requests.yaml")["queries"]
ROUTING = read("routing_queries.yaml")
CARDS = {agent["name"]: f"{agent['name']} {agent['first_task']}" for agent in ROUTING["owner_agents"]}
LOOK_ALIKES = [query for query in UNSEEN if query["kind"] == "look_alike"]
# People may be named, as Q13 names Nital: a paraphrase is about the item, not about who sent it.
PEOPLE = {"nital", "shah", "rohan", "mehta", "meera", "iyer", "alex", "chen", "rivera", "sam", "patel",
          "priya", "nair", "jordan", "lee", "mom"}

# Words that carry no topic: a request may share these with anything.
FILLER = set("""
a about after again all also am an and any are as ask at be before but by can could did do does done for from get
go going has have he her him his how i i'll i'm if in into is it it's its just know let me more my no not now of on
one or our out please said say she so some still than that the their them then there these they this those to too
up us was we we're what when where which who why will with would yes you your
""".split())


def words(text: str) -> set[str]:
    found = {re.sub(r"'s$", "", word).strip("'") for word in re.findall(r"[a-z0-9']+", text.lower())}
    return found - FILLER - {""}


OLD_WORDS = words(" ".join(query["text"] for query in ROUTING["queries"] + read("held_out_queries.yaml")["queries"])
                  + " " + " ".join(load(name).rule for name in NAMES))


def test_there_are_20_follow_ups_and_4_new_tasks_with_unique_ids():
    assert len(UNSEEN) == 24
    assert len({query["id"] for query in UNSEEN}) == 24
    assert sum(query["owner"] is not None for query in UNSEEN) == 20
    assert all(query["owner"] in CARDS for query in UNSEEN if query["owner"])


def test_every_existing_agent_with_a_card_is_asked_about():
    assert {query["owner"] for query in UNSEEN if query["owner"]} == set(CARDS)


def test_about_half_the_follow_ups_share_no_word_with_their_owners_card():
    follow_ups = [query for query in UNSEEN if query["owner"]]
    unshared = [query["id"] for query in follow_ups
                if not (words(query["text"]) & words(CARDS[query["owner"]])) - PEOPLE]
    assert len(unshared) >= 10, unshared
    assert all(query["kind"] == "paraphrase" for query in follow_ups if query["id"] in unshared)
    assert all(query["kind"] == "keyword" for query in follow_ups if query["id"] not in unshared)


def test_two_of_the_new_tasks_are_look_alikes_that_the_live_targets_judge():
    assert len(LOOK_ALIKES) == 2
    assert all(query["owner"] is None and query["looks_like"] in CARDS for query in LOOK_ALIKES)
    assert sorted(query["id"] for query in LOOK_ALIKES) == GATES["live"]["look_alikes"]["unseen_requests"]


@pytest.mark.parametrize("query", LOOK_ALIKES, ids=lambda query: query["id"])
def test_a_look_alike_shares_a_person_and_a_topic_word_with_the_agent_it_looks_like(query):
    shared = words(query["text"]) & words(CARDS[query["looks_like"]])
    assert shared & PEOPLE and shared - PEOPLE, shared


@pytest.mark.parametrize("query", UNSEEN, ids=lambda query: query["id"])
def test_no_request_reuses_words_from_the_old_requests_or_the_rules(query):
    allowed = PEOPLE | (words(CARDS[query["owner"]]) if query["owner"] else set())
    if query.get("looks_like"):
        allowed |= words(CARDS[query["looks_like"]])
    assert not (words(query["text"]) & OLD_WORDS) - allowed
