"""Tests for analyst/agent.py and run_sql (Task 2).

The LLM is never called: a FakeClient replays canned responses, so these
tests run offline, for free, and always give the same result.
"""

import copy
import json
import os
from types import SimpleNamespace

import duckdb
import httpx2
import openai
import pandas as pd
import pytest

from analyst.agent import (
    COULD_NOT_ANSWER,
    DAILY_LIMIT_MESSAGE,
    RATE_LIMIT_MESSAGE,
    ask,
    load_local_secrets,
    rate_limit_info,
)
from analyst.db import run_sql


# ---------- helpers ----------

class FakeClient:
    """Mimics client.chat.completions.create(). Returns the queued responses in order."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []  # messages sent on each call
        self.kwargs = []  # all arguments of each call
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs["messages"]))
        self.kwargs.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def tool_call(sql, call_id="call_1"):
    """A model response that asks to run one SQL query."""
    call = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name="run_sql", arguments=json.dumps({"query": sql})),
    )
    message = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def final_answer(text):
    """A model response with a text answer and no tool call."""
    message = SimpleNamespace(role="assistant", content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# Shape of Gemini's 429 body (OpenAI-compatible endpoint), with made-up values.
GEMINI_429_BODY = [{"error": {
    "code": 429,
    "status": "RESOURCE_EXHAUSTED",
    "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                         "quotaValue": "10"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34s"},
    ],
}}]


# Same shape, but the per-day quota was hit.
GEMINI_429_DAILY_BODY = [{"error": {
    "code": 429,
    "status": "RESOURCE_EXHAUSTED",
    "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                         "quotaValue": "500"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "20s"},
    ],
}}]


def rate_limit_error(body=None):
    """The error the openai SDK raises on HTTP 429."""
    response = httpx2.Response(429, request=httpx2.Request("POST", "http://fake"))
    return openai.RateLimitError("rate limited", response=response, body=body)


def server_error():
    """The error the openai SDK raises on HTTP 503 (model overloaded)."""
    response = httpx2.Response(503, request=httpx2.Request("POST", "http://fake"))
    return openai.InternalServerError("unavailable", response=response, body=None)


@pytest.fixture
def sleeps(monkeypatch):
    """Record waits instead of really sleeping (keeps tests fast)."""
    waited = []
    monkeypatch.setattr("analyst.agent.time.sleep", waited.append)
    return waited


@pytest.fixture
def con():
    """A small `data` table: 3 channels with spend."""
    c = duckdb.connect(":memory:")
    c.execute("""
        CREATE TABLE data AS
        SELECT * FROM (VALUES ('Meta', 100.0), ('Email', 20.0), ('Meta', 50.0), ('Google', 80.0))
        AS t(channel, spend)
    """)
    return c


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "fake-model")


GOOD_SQL = "SELECT channel, SUM(spend) AS spend FROM data GROUP BY channel ORDER BY spend DESC"


# ---------- run_sql ----------

def test_run_sql_returns_columns_rows_and_count(con):
    result = run_sql(con, GOOD_SQL)
    assert result["ok"] is True
    assert result["columns"] == ["channel", "spend"]
    assert result["rows"][0] == ["Meta", 150.0]
    assert result["row_count"] == 3
    assert result["truncated"] is False


def test_run_sql_truncates_at_200_rows(con):
    result = run_sql(con, "SELECT * FROM range(250)")
    assert result["ok"] is True
    assert len(result["rows"]) == 200
    assert result["row_count"] == 250
    assert result["truncated"] is True


def test_run_sql_bad_sql_returns_error(con):
    result = run_sql(con, "SELECT nope FROM data")
    assert result["ok"] is False
    assert "nope" in result["error"]


# ---------- agent loop ----------

def test_tool_call_then_final_answer(con):
    client = FakeClient([tool_call(GOOD_SQL), final_answer("Meta had the highest spend at $150.")])
    result = ask(con, "Total spend by channel?", client=client)

    assert result["answer"] == "Meta had the highest spend at $150."
    assert result["sql"] == GOOD_SQL
    assert isinstance(result["df"], pd.DataFrame)
    assert list(result["df"]["channel"]) == ["Meta", "Google", "Email"]
    assert result["trace"] == [{"sql": GOOD_SQL, "ok": True, "error": None}]


def test_system_prompt_has_schema_samples_and_metrics(con):
    client = FakeClient([final_answer("ok")])
    ask(con, "Total spend?", client=client)
    system = client.calls[0][0]["content"]
    assert "channel" in system and "VARCHAR" in system  # schema
    assert "Meta" in system  # sample rows
    for metric in ["CTR", "CPC", "CVR", "CPA", "ROAS", "NULLIF"]:
        assert metric in system


def test_system_prompt_has_granularity_and_ordering_rules(con):
    client = FakeClient([final_answer("ok")])
    ask(con, "Daily revenue?", client=client)
    system = client.calls[0][0]["content"]
    assert "Never collapse those rows into a single summary row" in system
    assert "one row per day / channel / region / month" in system
    assert "ORDER BY the date column ascending" in system


def test_system_prompt_has_chart_friendly_rule(con):
    client = FakeClient([final_answer("ok")])
    ask(con, "Best channel by ROAS?", client=client)
    system = client.calls[0][0]["content"]
    assert "Put the metric the question asks about as the FIRST number column." in system
    assert ("For a comparison or a 'best X' question, return all compared rows "
            "sorted by that metric, not only the winner.") in system


def test_model_is_called_with_temperature_0(con):
    client = FakeClient([tool_call(GOOD_SQL), final_answer("done")])
    ask(con, "Total spend?", client=client)
    assert [kw.get("temperature") for kw in client.kwargs] == [0, 0]


def test_sql_error_is_sent_back_and_fixed(con):
    bad = "SELECT chanel, SUM(spend) FROM data GROUP BY chanel"
    client = FakeClient([
        tool_call(bad, "call_1"),
        tool_call(GOOD_SQL, "call_2"),
        final_answer("Meta had the highest spend."),
    ])
    result = ask(con, "Total spend by channel?", client=client)

    assert [step["ok"] for step in result["trace"]] == [False, True]
    assert result["trace"][0]["error"]
    assert result["sql"] == GOOD_SQL
    # The error message was sent back to the model as the tool result.
    tool_messages = [m for m in client.calls[1] if m["role"] == "tool"]
    assert "chanel" in tool_messages[0]["content"]


def test_model_is_told_when_result_is_truncated(con):
    client = FakeClient([tool_call("SELECT * FROM range(250)"), final_answer("done")])
    ask(con, "List everything", client=client)
    tool_message = [m for m in client.calls[1] if m["role"] == "tool"][0]
    assert "truncated" in tool_message["content"].lower()
    assert "250" in tool_message["content"]


def test_fourth_tool_call_is_refused(con):
    client = FakeClient([tool_call(GOOD_SQL, f"call_{i}") for i in range(4)])
    result = ask(con, "Total spend?", client=client)

    assert result["answer"] == COULD_NOT_ANSWER
    assert len(result["trace"]) == 3


def test_unrelated_question_no_tool_call(con):
    client = FakeClient([final_answer("Sorry, I can only answer questions about this data.")])
    result = ask(con, "What's the weather in Paris?", client=client)

    assert result["answer"] == "Sorry, I can only answer questions about this data."
    assert result["sql"] is None
    assert result["df"] is None
    assert result["trace"] == []


def test_rate_limit_retries_once_then_succeeds(con, sleeps):
    client = FakeClient([rate_limit_error(), final_answer("Email has the best ROAS.")])
    result = ask(con, "ROAS by channel?", client=client)

    assert result["answer"] == "Email has the best ROAS."
    assert len(sleeps) == 1 and 0 < sleeps[0] <= 10


def test_rate_limit_twice_gives_friendly_message(con, sleeps):
    client = FakeClient([rate_limit_error(GEMINI_429_BODY), rate_limit_error(GEMINI_429_BODY)])
    result = ask(con, "Total spend?", client=client)

    assert result["answer"] == RATE_LIMIT_MESSAGE
    assert result["sql"] is None
    assert sleeps == [10]  # API asked for 34 s, the app waits at most 10 s
    assert result["rate_limit"]["quota_id"] == "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"


def test_server_error_retries_once_then_succeeds(con, sleeps):
    client = FakeClient([server_error(), final_answer("Email has the best ROAS.")])
    result = ask(con, "ROAS by channel?", client=client)

    assert result["answer"] == "Email has the best ROAS."
    assert len(sleeps) == 1 and 0 < sleeps[0] <= 10


def test_rate_limit_info_reads_gemini_details():
    info = rate_limit_info(rate_limit_error(GEMINI_429_BODY))
    assert info == {
        "quota_id": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
        "quota_value": "10",
        "retry_delay": 34.0,
    }


def test_rate_limit_info_without_details():
    info = rate_limit_info(rate_limit_error(None))
    assert info == {"quota_id": None, "quota_value": None, "retry_delay": None}


# ---------- Task 3: guardrail in the agent ----------

def test_per_day_rate_limit_is_not_retried(con, sleeps):
    client = FakeClient([rate_limit_error(GEMINI_429_DAILY_BODY), final_answer("never used")])
    result = ask(con, "Total spend?", client=client)

    assert result["answer"] == DAILY_LIMIT_MESSAGE
    assert sleeps == []  # no wait, no retry
    assert len(client.calls) == 1


def test_per_minute_rate_limit_is_retried_once(con, sleeps):
    client = FakeClient([rate_limit_error(GEMINI_429_BODY), final_answer("Email has the best ROAS.")])
    result = ask(con, "ROAS by channel?", client=client)

    assert result["answer"] == "Email has the best ROAS."
    assert len(client.calls) == 2
    assert len(sleeps) == 1


def test_refused_sql_goes_back_to_model_and_into_trace(con):
    client = FakeClient([
        tool_call("DELETE FROM data WHERE channel = 'Meta'"),
        final_answer("Sorry, this app is read-only: I can't change or delete data."),
    ])
    result = ask(con, "Delete the Meta rows.", client=client)

    assert result["trace"][0]["ok"] is False
    assert result["trace"][0]["error"].startswith("Refused: ")
    tool_message = [m for m in client.calls[1] if m["role"] == "tool"][0]
    assert "Refused: " in tool_message["content"]
    assert con.execute("SELECT COUNT(*) FROM data").fetchall()[0][0] == 4  # nothing deleted


def test_system_prompt_says_app_is_read_only(con):
    client = FakeClient([final_answer("ok")])
    ask(con, "Delete everything", client=client)
    system = client.calls[0][0]["content"]
    assert "change or delete data" in system
    assert "read-only" in system


# ---------- local secrets helper ----------

def test_load_local_secrets_fills_only_missing_vars(tmp_path, monkeypatch):
    secrets = tmp_path / "secrets.toml"
    secrets.write_text('LLM_BASE_URL = "http://from-file"\nLLM_MODEL = "file-model"\n')
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", "already-set")

    load_local_secrets(secrets)

    assert os.environ["LLM_BASE_URL"] == "http://from-file"
    assert os.environ["LLM_MODEL"] == "already-set"


def test_load_local_secrets_missing_file_is_ok(tmp_path):
    load_local_secrets(tmp_path / "nope.toml")  # no error


# ---------- token usage ----------

def with_usage(response, prompt, completion, total):
    response.usage = SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)
    return response


def small_table():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE data AS SELECT 1 AS n")
    return con


def test_ask_adds_up_the_tokens_of_all_model_calls():
    client = FakeClient([
        with_usage(tool_call("SELECT n FROM data"), 100, 10, 115),
        with_usage(final_answer("It is 1."), 150, 20, 170),
    ])
    result = ask(small_table(), "What is n?", client=client)
    assert result["usage"] == {"prompt_tokens": 250, "completion_tokens": 30, "total_tokens": 285}


def test_ask_usage_is_none_when_the_provider_gives_none():
    result = ask(small_table(), "What is n?", client=FakeClient([final_answer("It is 1.")]))
    assert result["usage"] is None
