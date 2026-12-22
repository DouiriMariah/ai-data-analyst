"""Tests for analyst/quota.py (Task 5): shared answer cache + per-session question limit.

The LLM is never called: FakeClient (from test_agent.py) replays canned responses.
"""

import duckdb
import pytest

from analyst import quota
from analyst.agent import COULD_NOT_ANSWER, ask
from tests.test_agent import FakeClient, final_answer, rate_limit_error


@pytest.fixture
def con():
    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE data AS SELECT * FROM (VALUES ('Meta', 100.0)) AS t(channel, spend)")
    return c


@pytest.fixture
def cache():
    return quota.AnswerCache()


def make_ask(client):
    """An ask() that uses the fake client, like the app would use the real one."""
    return lambda con, question: ask(con, question, client=client)


def test_same_question_twice_calls_model_once(con, cache):
    client = FakeClient([final_answer("Meta spent 100.")])  # only ONE response queued
    session = {}
    for _ in range(2):
        result = quota.answer_question(con, "dataset-1", "Total spend?", cache, session,
                                       make_ask(client))
        assert result["answer"] == "Meta spent 100."
    assert len(client.calls) == 1
    assert session[quota.COUNTER_KEY] == 1  # the cached answer did not count


def test_cache_is_shared_across_sessions(con, cache):
    client = FakeClient([final_answer("Meta spent 100.")])
    quota.answer_question(con, "dataset-1", "Total spend?", cache, {}, make_ask(client))
    other_visitor = {}
    quota.answer_question(con, "dataset-1", "Total spend?", cache, other_visitor, make_ask(client))
    assert len(client.calls) == 1
    assert other_visitor.get(quota.COUNTER_KEY, 0) == 0


def test_cache_key_depends_on_dataset(con, cache):
    client = FakeClient([final_answer("A"), final_answer("B")])
    a = quota.answer_question(con, "dataset-1", "Total spend?", cache, {}, make_ask(client))
    b = quota.answer_question(con, "dataset-2", "Total spend?", cache, {}, make_ask(client))
    assert (a["answer"], b["answer"]) == ("A", "B")


def test_rate_limit_error_is_not_cached(con, cache, monkeypatch):
    monkeypatch.setattr("analyst.agent.time.sleep", lambda s: None)
    client = FakeClient([rate_limit_error(), rate_limit_error(), final_answer("Meta spent 100.")])
    session = {}
    first = quota.answer_question(con, "d", "Total spend?", cache, session, make_ask(client))
    second = quota.answer_question(con, "d", "Total spend?", cache, session, make_ask(client))
    assert first["answer"] != "Meta spent 100."  # rate-limit message
    assert second["answer"] == "Meta spent 100."  # the model was called again


def test_could_not_answer_is_not_cached(con, cache):
    client = FakeClient([final_answer(""), final_answer("Meta spent 100.")])
    first = quota.answer_question(con, "d", "Total spend?", cache, {}, make_ask(client))
    second = quota.answer_question(con, "d", "Total spend?", cache, {}, make_ask(client))
    assert first["answer"] == COULD_NOT_ANSWER
    assert second["answer"] == "Meta spent 100."


def test_eleventh_new_question_is_blocked(con, cache):
    client = FakeClient([final_answer(f"Answer {i}") for i in range(11)])
    session = {}
    for i in range(10):
        result = quota.answer_question(con, "d", f"Question {i}?", cache, session, make_ask(client))
        assert result["answer"] == f"Answer {i}"
    blocked = quota.answer_question(con, "d", "Question 10?", cache, session, make_ask(client))
    assert blocked["answer"] == quota.DEMO_LIMIT_MESSAGE
    assert len(client.calls) == 10  # no model call for the 11th


def test_cached_answer_still_served_after_limit(con, cache):
    client = FakeClient([final_answer(f"Answer {i}") for i in range(10)])
    session = {}
    for i in range(10):
        quota.answer_question(con, "d", f"Question {i}?", cache, session, make_ask(client))
    again = quota.answer_question(con, "d", "Question 3?", cache, session, make_ask(client))
    assert again["answer"] == "Answer 3"


def test_question_text_is_normalized_for_the_key():
    assert quota.cache_key("d", "  ROAS by  channel? ") == quota.cache_key("d", "roas by channel?")
