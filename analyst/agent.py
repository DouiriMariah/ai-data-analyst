"""The AI analyst: an LLM tool-use loop with one tool, run_sql(query).

Provider-agnostic: the openai SDK is pointed at any OpenAI-compatible endpoint
with 3 env vars (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL).
"""

import json
import os
import time
import tomllib
from pathlib import Path

import openai
import pandas as pd

from analyst.db import get_sample_rows, get_schema, run_sql

MAX_TOOL_CALLS = 3
COULD_NOT_ANSWER = "I couldn't answer this reliably."
RATE_LIMIT_MESSAGE = "Too many requests, please try again in a minute."
DAILY_LIMIT_MESSAGE = "The demo has reached its daily limit, please try again tomorrow."
API_ERROR_MESSAGE = "The AI service is not available right now, please try again later."
ENV_VARS = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
MAX_RATE_LIMIT_WAIT = 10  # seconds the app waits before its one retry on a 429
SERVER_ERROR_WAIT = 5  # seconds before the one retry on a 5xx (server busy)

# The one tool the model can call, in OpenAI function-calling format.
TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": "Run one read-only DuckDB SELECT query on the table `data` and get the result.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "One DuckDB SELECT statement."},
            },
            "required": ["query"],
        },
    },
}]

METRICS = """\
- CTR (click-through rate) = clicks / impressions
- CPC (cost per click) = spend / clicks
- CVR (conversion rate) = conversions / clicks
- CPA (cost per acquisition) = spend / conversions
- ROAS (return on ad spend) = revenue / spend"""


def load_local_secrets(path=".streamlit/secrets.toml"):
    """For scripts run outside Streamlit: copy missing LLM_* vars from the secrets file
    into os.environ. Values are never printed. Vars already set are kept."""
    path = Path(path)
    if not path.exists():
        return
    with open(path, "rb") as f:
        secrets = tomllib.load(f)
    for name in ENV_VARS:
        if name not in os.environ and name in secrets:
            os.environ[name] = str(secrets[name])


def make_client():
    """Build the openai client from env vars. Raises if they are missing (names only, no values)."""
    missing = [name for name in ENV_VARS if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"LLM is not configured. Missing: {', '.join(missing)}")
    # max_retries=0: the SDK would otherwise retry 429s and 5xx itself, with long waits.
    # ask() does its own single, short retry instead (see _call_model).
    return openai.OpenAI(
        base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"], max_retries=0,
    )


def _find_key(data, key):
    """First value of `key` anywhere inside nested dicts/lists, or None."""
    if isinstance(data, dict):
        if key in data:
            return data[key]
        data = list(data.values())
    if isinstance(data, list):
        for item in data:
            found = _find_key(item, key)
            if found is not None:
                return found
    return None


def rate_limit_info(error):
    """Which limit a 429 hit, read from the error body (Gemini format).
    Returns {"quota_id", "quota_value", "retry_delay" (seconds)}; None when not given.
    The body never contains the API key."""
    body = error.body
    delay = _find_key(body, "retryDelay")  # e.g. "34s"
    try:
        delay = float(str(delay).rstrip("s")) if delay is not None else None
    except ValueError:
        delay = None
    return {
        "quota_id": _find_key(body, "quotaId"),  # e.g. "...PerMinute..." or "...PerDay..."
        "quota_value": _find_key(body, "quotaValue"),
        "retry_delay": delay,
    }


def is_daily_limit(info):
    """True if a 429 was caused by the per-day quota (waiting a few seconds won't help)."""
    return "perday" in str(info.get("quota_id") or "").lower()


def _call_model(client, **kwargs):
    """Call the model; on a 429 (rate limit) or 5xx (e.g. 503 overloaded),
    wait (max 10 s) and retry once. A second failure is raised to the caller.
    A 429 from the per-day quota is raised at once, without retry."""
    try:
        return client.chat.completions.create(**kwargs)
    except openai.RateLimitError as e:
        info = rate_limit_info(e)
        if is_daily_limit(info):
            raise
        delay = info["retry_delay"] or MAX_RATE_LIMIT_WAIT
        time.sleep(min(delay, MAX_RATE_LIMIT_WAIT))
    except openai.InternalServerError:
        time.sleep(SERVER_ERROR_WAIT)
    return client.chat.completions.create(**kwargs)


def build_system_prompt(con):
    """Schema + 3 sample rows + metric definitions + rules."""
    schema = "\n".join(f"- {name} ({col_type})" for name, col_type in get_schema(con))
    samples = get_sample_rows(con, 3).to_csv(index=False)
    return f"""You are a data analyst helping a marketing team. You answer questions about
one DuckDB table named `data`.

Columns:
{schema}

3 sample rows (CSV):
{samples}
Metric definitions (if the columns exist):
{METRICS}

Rules:
- The table name is `data`. Use the run_sql tool to get numbers; never guess them.
- Read-only: write one single SELECT (or WITH ... SELECT) statement per call.
- Compute ratios over a group as SUM(x) / SUM(y), never as an average of daily ratios.
- Use NULLIF to avoid division by zero, e.g. SUM(revenue) / NULLIF(SUM(spend), 0).
- Use clear column aliases (e.g. roas, total_spend) and ORDER BY the main metric.
- Return the granularity the question asks for: 'daily', 'by channel', 'per region', 'monthly' → one row per day / channel / region / month. Never collapse those rows into a single summary row. The one-sentence answer summarizes the rows; the table keeps them.
- For time series, ORDER BY the date column ascending.
- Put the metric the question asks about as the FIRST number column. For a comparison or a 'best X' question, return all compared rows sorted by that metric, not only the winner.
- If a query fails, read the error and fix the SQL.
- If the question is unrelated to this data, refuse politely in one sentence and do not call the tool.
- If the user asks to change or delete data, do not call the tool: refuse politely and explain that this app is read-only.
- Final answer: ONE sentence in plain English for a marketing manager, citing the key number."""


def _message_to_dict(message):
    """Turn the model's reply into a dict we can send back in the history.
    Real SDK objects are dumped as-is (keeps provider extras such as Gemini's
    thought signatures); test fakes are converted by hand."""
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {
        "role": "assistant",
        "content": message.content,
        "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in message.tool_calls
        ],
    }


def _tool_result_text(result):
    """What the model sees after a run_sql call."""
    if not result["ok"]:
        return f"SQL error: {result['error']}"
    payload = {"columns": result["columns"], "rows": result["rows"], "row_count": result["row_count"]}
    text = json.dumps(payload, default=str)
    if result["truncated"]:
        text += (f"\nNote: the result was truncated: showing the first {len(result['rows'])} "
                 f"of {result['row_count']} rows. Aggregate further if you need all of it.")
    return text


def _add_usage(usage, response):
    """Add the tokens of one model call to the running totals (if the provider gives them)."""
    tokens = getattr(response, "usage", None)
    if tokens is None:
        return
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        usage[name] = usage.get(name, 0) + (getattr(tokens, name, 0) or 0)


def _result(answer, last_ok=None, trace=None, rate_limit=None, usage=None):
    """The dict returned by ask()."""
    df = None
    if last_ok is not None:
        df = pd.DataFrame(last_ok["rows"], columns=last_ok["columns"])
    return {
        "answer": answer,
        "sql": last_ok["sql"] if last_ok else None,
        "df": df,
        "trace": trace or [],
        "rate_limit": rate_limit,  # details of the 429, if one stopped the agent
        "usage": usage or None,  # tokens added up over all model calls
    }


def ask(con, question, client=None):
    """Answer a question about the `data` table.

    Returns {"answer": str, "sql": str | None, "df": DataFrame | None,
             "trace": [{sql, ok, error}], "rate_limit": dict | None,
             "usage": {prompt_tokens, completion_tokens, total_tokens} | None}.
    """
    if client is None:
        client = make_client()
    model = os.environ.get("LLM_MODEL", "")
    messages = [
        {"role": "system", "content": build_system_prompt(con)},
        {"role": "user", "content": question},
    ]
    trace = []
    usage = {}
    last_ok = None  # last successful query and its result

    # Up to 3 tool calls, plus one more turn for the final answer.
    for _ in range(MAX_TOOL_CALLS + 1):
        try:
            # temperature=0: same question → same answer between runs.
            response = _call_model(
                client, model=model, messages=messages, tools=TOOLS, temperature=0,
            )
        except openai.RateLimitError as e:
            info = rate_limit_info(e)
            message = DAILY_LIMIT_MESSAGE if is_daily_limit(info) else RATE_LIMIT_MESSAGE
            return _result(message, last_ok, trace, info, usage=usage)
        except openai.OpenAIError:
            # No details shown: never risk leaking config in the UI.
            return _result(API_ERROR_MESSAGE, last_ok, trace, usage=usage)

        _add_usage(usage, response)
        message = response.choices[0].message
        if not message.tool_calls:
            return _result(message.content or COULD_NOT_ANSWER, last_ok, trace, usage=usage)

        messages.append(_message_to_dict(message))
        for call in message.tool_calls:
            if len(trace) >= MAX_TOOL_CALLS:
                return _result(COULD_NOT_ANSWER, last_ok, trace, usage=usage)
            try:
                query = json.loads(call.function.arguments)["query"]
            except (json.JSONDecodeError, KeyError, TypeError):
                query = ""
            result = run_sql(con, query) if query else {"ok": False, "error": "Missing 'query' argument."}

            trace.append({"sql": query, "ok": result["ok"], "error": result.get("error")})
            if result["ok"]:
                last_ok = {**result, "sql": query}
            messages.append({"role": "tool", "tool_call_id": call.id, "content": _tool_result_text(result)})

    return _result(COULD_NOT_ANSWER, last_ok, trace, usage=usage)
