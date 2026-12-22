"""Protect the free-tier LLM quota of the public demo.

- AnswerCache: successful answers, shared by all visitors, keyed by dataset + question.
- answer_question(): serves from the cache, else checks the per-session limit, then asks the agent.
"""

import hashlib
import threading
from collections import OrderedDict

from analyst.agent import (
    API_ERROR_MESSAGE,
    COULD_NOT_ANSWER,
    DAILY_LIMIT_MESSAGE,
    RATE_LIMIT_MESSAGE,
)

MAX_NEW_QUESTIONS = 10  # per browser session; cached answers do not count
COUNTER_KEY = "new_questions_asked"  # name of the counter in the session state
DEMO_LIMIT_MESSAGE = ("Demo limit reached for this session. "
                      "Clone the repo to run it with your own key.")
# Answers that must never be cached: errors, limits and failed attempts.
NOT_CACHEABLE = {COULD_NOT_ANSWER, RATE_LIMIT_MESSAGE, DAILY_LIMIT_MESSAGE, API_ERROR_MESSAGE}


def dataset_id(content):
    """Short fingerprint of the dataset's bytes: same file -> same id."""
    return hashlib.sha256(content).hexdigest()


def cache_key(dataset, question):
    """Dataset id + question, ignoring case and extra spaces."""
    normalized = " ".join(question.lower().split())
    return f"{dataset}:{normalized}"


def is_cacheable(result):
    """Only real answers are cached (no error, no rate limit, no 'couldn't answer')."""
    return result["answer"] not in NOT_CACHEABLE and not result.get("rate_limit")


class AnswerCache:
    """A small thread-safe dict. When full, the oldest answer is dropped."""

    def __init__(self, max_size=500):
        self.max_size = max_size
        self._items = OrderedDict()
        self._lock = threading.Lock()  # Streamlit serves visitors from several threads

    def get(self, key):
        with self._lock:
            return self._items.get(key)

    def put(self, key, value):
        with self._lock:
            self._items[key] = value
            if len(self._items) > self.max_size:
                self._items.popitem(last=False)

    def clear(self):
        with self._lock:
            self._items.clear()


# One cache for the whole server process = shared by every visitor.
SHARED_CACHE = AnswerCache()


def _limit_result():
    return {"answer": DEMO_LIMIT_MESSAGE, "sql": None, "df": None, "trace": [],
            "rate_limit": None, "limit_reached": True}


def answer_question(con, dataset, question, cache, session, ask_fn):
    """Answer from the cache if possible; otherwise count a new question and call ask_fn.

    session: a dict-like store for this browser session (st.session_state in the app).
    """
    key = cache_key(dataset, question)
    cached = cache.get(key)
    if cached is not None:
        return cached

    asked = session.get(COUNTER_KEY, 0)
    if asked >= MAX_NEW_QUESTIONS:
        return _limit_result()
    session[COUNTER_KEY] = asked + 1

    result = ask_fn(con, question)
    if is_cacheable(result):
        cache.put(key, result)
    return result
