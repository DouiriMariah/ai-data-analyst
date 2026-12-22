"""Load a CSV into an in-memory DuckDB table named `data`, and preview it."""

import os
import tempfile

import duckdb
import pandas as pd

from analyst.guard import is_safe_select

TABLE = "data"
REFUSED_SUFFIX = "Only one read-only SELECT statement is allowed."


def load_csv(source):
    """Load a CSV into a new in-memory DuckDB, in a table named `data`.

    source: a file path (str) or the raw bytes of an uploaded file.
    Column types are auto-detected by DuckDB.
    Raises ValueError with a clear message if the file is empty or not a valid CSV.
    """
    if isinstance(source, (bytes, bytearray)):
        if not source.strip():
            raise ValueError("The file is empty.")
        # DuckDB reads CSVs from disk, so write the uploaded bytes to a temp file.
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        try:
            tmp.write(source)
            tmp.close()
            return _load_path(tmp.name)
        finally:
            os.remove(tmp.name)
    return _load_path(str(source))


def _load_path(path):
    """Load the CSV file at `path` into a new connection."""
    if not os.path.exists(path):
        raise ValueError(f"File not found: {path}")
    if os.path.getsize(path) == 0:
        raise ValueError("The file is empty.")

    con = duckdb.connect(":memory:")
    try:
        # Bound parameters are not allowed in CREATE TABLE AS, so escape quotes in the path.
        safe_path = path.replace("'", "''")
        con.execute(f"CREATE TABLE {TABLE} AS SELECT * FROM read_csv_auto('{safe_path}')")
    except duckdb.Error as e:
        con.close()
        raise ValueError(f"This file is not a valid CSV: {e}") from None

    if get_row_count(con) == 0:
        con.close()
        raise ValueError("The file has no data rows.")

    # Defense in depth: once the CSV is loaded, queries may not read local files
    # or URLs, and the lock stops anyone turning that back on.
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def get_row_count(con):
    """Number of rows in the `data` table."""
    with con.cursor() as cur:  # own cursor: all visitors share one connection
        return cur.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchall()[0][0]


def get_schema(con):
    """List of (column_name, type) for the `data` table, in column order."""
    with con.cursor() as cur:
        rows = cur.execute(f"DESCRIBE {TABLE}").fetchall()
    return [(row[0], row[1]) for row in rows]


def get_sample_rows(con, n=5):
    """First n rows of the `data` table, as a pandas DataFrame."""
    with con.cursor() as cur:
        return cur.execute(f"SELECT * FROM {TABLE} LIMIT {int(n)}").df()


def run_sql(con, query, max_rows=200):
    """Run one SQL query and return a plain dict (easy to send to the LLM).

    Success: {"ok": True, "columns": [...], "rows": [...], "row_count": n, "truncated": bool}
    Failure: {"ok": False, "error": "<DuckDB error message>"}
    Refused: {"ok": False, "error": "Refused: <reason>. Only one read-only SELECT ..."}
    Only the first `max_rows` rows are returned; row_count is the full count.
    """
    # Guardrail first: anything but one SELECT is never executed.
    safe, reason = is_safe_select(query)
    if not safe:
        return {"ok": False, "error": f"Refused: {reason}. {REFUSED_SUFFIX}"}

    # A new cursor per query, so concurrent users never share one cursor.
    cur = con.cursor()
    try:
        cur.execute(query)
        columns = [col[0] for col in cur.description] if cur.description else []
        rows = cur.fetchall() if cur.description else []
    except duckdb.Error as e:
        return {"ok": False, "error": str(e)}
    finally:
        cur.close()

    return {
        "ok": True,
        "columns": columns,
        "rows": [list(row) for row in rows[:max_rows]],
        "row_count": len(rows),
        "truncated": len(rows) > max_rows,
    }
