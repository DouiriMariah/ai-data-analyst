"""SQL guardrail: allow exactly one read-only SELECT statement.

DuckDB's own parser does the checking (no regex): it splits the text into
statements and gives each one a type (SELECT, DROP, PRAGMA, ...).
"""

import json

import duckdb

# DuckDB's parser labels SHOW, DESCRIBE and SUMMARIZE as SELECT. In the parse tree
# they appear as a "SHOW_REF" table reference, so we look for that node.
SHOW_NODE = "SHOW_REF"


def _has_show_node(tree):
    """True if any node of the parse tree (nested dicts/lists) has type SHOW_REF."""
    if isinstance(tree, dict):
        if tree.get("type") == SHOW_NODE:
            return True
        tree = list(tree.values())
    if isinstance(tree, list):
        return any(_has_show_node(item) for item in tree)
    return False


def _parse_tree(query):
    """DuckDB's parse tree of a SELECT, as a dict (from json_serialize_sql)."""
    con = duckdb.connect(":memory:")  # empty throwaway connection, only used to parse
    try:
        text = con.execute("SELECT json_serialize_sql(?)", [query]).fetchall()[0][0]
    finally:
        con.close()
    return json.loads(text)


def is_safe_select(query):
    """Return (True, "") if `query` is exactly one SELECT (or WITH ... SELECT).
    Otherwise return (False, reason)."""
    if not query or not query.strip():
        return False, "the query is empty"

    try:
        statements = duckdb.extract_statements(query)
    except duckdb.Error as e:
        first_line = str(e).splitlines()[0]
        return False, f"DuckDB could not parse the query ({first_line})"

    if len(statements) == 0:
        return False, "the query is empty"
    if len(statements) > 1:
        return False, f"the query has {len(statements)} statements"

    kind = statements[0].type.name  # e.g. "SELECT", "DROP", "PRAGMA"
    if kind != "SELECT":
        return False, f"{kind} statements are not allowed"

    tree = _parse_tree(query)
    if tree.get("error"):
        return False, "DuckDB could not parse the query"
    if _has_show_node(tree):
        return False, "SHOW / DESCRIBE / SUMMARIZE commands are not allowed"
    return True, ""
