"""Shared test setup."""

import pytest

from analyst import quota


@pytest.fixture(autouse=True)
def empty_answer_cache():
    """The answer cache is shared by the whole process: start each test with it empty."""
    quota.SHARED_CACHE.clear()
    yield
    quota.SHARED_CACHE.clear()
