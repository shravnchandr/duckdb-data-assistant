"""Read-only DuckDB query execution and local schema retrieval."""

import functools
import threading
from pathlib import Path
from typing import Any

import duckdb
import yaml

from . import trace

LOCAL_DIR = Path(__file__).resolve().parent
ROOT = LOCAL_DIR.parent
DATA_DIR = LOCAL_DIR / "data"
AGENTS_TABLE = "agents"


def table_index_name(agent: str) -> str:
    """Index with one row (and one embedding) per table, used by vector schema retrieval."""
    return f"{agent}_tables"


@functools.cache
def catalog_location() -> tuple[str, str]:
    """(catalog, schema) the endpoint queries, read once from the endpoint config."""
    with open(ROOT / "endpoint" / "data_assistant" / "config.yaml") as f:
        uc = yaml.safe_load(f)["sql_catalog"]
    return uc["catalog_name"], uc["schema_name"]


def db_path() -> Path:
    catalog, _ = catalog_location()
    return DATA_DIR / f"{catalog}.duckdb"


_db: duckdb.DuckDBPyConnection | None = None
_db_lock = threading.Lock()


def _database() -> duckdb.DuckDBPyConnection:
    global _db
    with _db_lock:
        if _db is None:
            path = db_path()
            if not path.exists():
                raise FileNotFoundError(
                    f"Local database not found at {path}. Run `uv run --only-group local python -m local.seed_db` first."
                )
            # Read-only: LLM-generated SQL must not be able to modify the dummy data.
            _db = duckdb.connect(str(path), read_only=True, config={"enable_external_access": "false"})
        return _db


def agent_registry() -> dict[str, tuple[str, str]]:
    """Agents defined by the loaded dataset: {agent: (index_table, description)}."""
    return dict(_read_agent_registry())


@functools.cache
def _read_agent_registry() -> dict[str, tuple[str, str]]:
    # Read once: the database is opened read-only and the connection lives for the whole process, so
    # the registry cannot change while it runs. A failed read raises and is retried on the next call.
    catalog, schema = catalog_location()
    conn = _database().cursor()
    try:
        rows = conn.execute(
            f"SELECT agent, index_table, description FROM {catalog}.{schema}.{AGENTS_TABLE} ORDER BY ordinal"
        ).fetchall()
    except duckdb.CatalogException as e:
        raise RuntimeError(
            f"{db_path()} has no {AGENTS_TABLE} table. Rebuild it with `python -m local.seed_db`."
        ) from e
    finally:
        conn.close()
    return {agent: (index_table, description) for agent, index_table, description in rows}


def read_table_index(agent: str) -> list[tuple[str, int, list[float] | None]]:
    """(table name, row count, embedding) for every table of an agent."""
    catalog, schema = catalog_location()
    conn = _database().cursor()
    try:
        return conn.execute(
            f"SELECT table_name, row_count, embedding FROM {catalog}.{schema}.{table_index_name(agent)} "
            "ORDER BY table_name"
        ).fetchall()
    except duckdb.CatalogException as e:
        raise RuntimeError(
            f"{db_path()} has no {table_index_name(agent)} table. Rebuild it with `python -m local.seed_db`."
        ) from e
    finally:
        conn.close()


# ============================================================
# SQL warehouse
# ============================================================
class LocalCursor:
    """A DuckDB cursor with tracing for query execution."""

    def __init__(self, cursor: duckdb.DuckDBPyConnection) -> None:
        self._cursor = cursor

    @property
    def description(self):
        return self._cursor.description

    def execute(self, operation: str, parameters: Any = None) -> "LocalCursor":
        try:
            statements = self._cursor.extract_statements(operation)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise ValueError("Expected a single read-only SELECT query.")
            self._cursor.execute(statements[0], parameters)
        except Exception as e:
            trace.record("sql_execute", sql=operation, ok=False, error=str(e))
            raise
        trace.record("sql_execute", sql=operation, ok=True)
        return self

    def fetchall(self) -> list[tuple]:
        rows = self._cursor.fetchall()
        trace.record("sql_rows", row_count=len(rows))
        return rows

    def fetch_limited(self, limit: int) -> tuple[list[tuple], bool]:
        """Fetch at most `limit` rows. Returns (rows, truncated): truncated is True if more rows exist."""
        rows = self._cursor.fetchmany(limit + 1)
        truncated = len(rows) > limit
        rows = rows[:limit]
        trace.record("sql_rows", row_count=len(rows), truncated=truncated)
        return rows, truncated

    def close(self) -> None:
        self._cursor.close()


class LocalConnection:
    def __init__(self) -> None:
        self._conn = _database().cursor()  # per-thread handle onto the shared DB

    def cursor(self) -> LocalCursor:
        return LocalCursor(self._conn.cursor())

    def close(self) -> None:
        self._conn.close()


def connect() -> LocalConnection:
    return LocalConnection()


# ============================================================
# Vector search
# ============================================================
class LocalVectorIndex:
    def __init__(self, index_name: str) -> None:
        self.index_name = index_name

    def similarity_search(
        self,
        query_vector: list[float] | None = None,
        columns: list[str] | None = None,
        num_results: int = 10,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return column metadata in index order or ranked by cosine similarity."""
        columns = columns or ["*"]
        where, filter_params = [], []
        for column, value in (kwargs.get("filters") or {}).items():
            values = list(value) if isinstance(value, (list, tuple)) else [value]
            if not values:
                # An empty list matches nothing; "IN ()" would be a syntax error.
                where.append("FALSE")
                continue
            where.append(f"{column} IN ({', '.join('?' for _ in values)})")
            filter_params += values
        where_sql = f" WHERE {' AND '.join(where)}" if where else ""

        is_zero_vector = not query_vector or not any(query_vector)
        conn = _database().cursor()
        try:
            if is_zero_vector:
                rows = conn.execute(
                    f"SELECT {', '.join(columns)}, 0.0 AS score FROM {self.index_name}{where_sql} "
                    f"ORDER BY table_name, ordinal LIMIT ?",
                    [*filter_params, num_results],
                ).fetchall()
            else:
                missing = conn.execute(
                    f"SELECT count(*) FROM {self.index_name} WHERE embedding IS NULL"
                ).fetchone()[0]
                if missing:
                    raise RuntimeError(
                        f"{self.index_name} has {missing} rows without embeddings. "
                        "Run `python -m local.seed_db --with-embeddings`."
                    )
                rows = conn.execute(
                    f"SELECT {', '.join(columns)}, "
                    f"list_cosine_similarity(embedding, ?::DOUBLE[]) AS score "
                    f"FROM {self.index_name}{where_sql} ORDER BY score DESC LIMIT ?",
                    [list(query_vector), *filter_params, num_results],
                ).fetchall()
        finally:
            conn.close()

        data_array = [list(row) for row in rows]
        table_col = columns.index("table_name") if "table_name" in columns else None
        column_col = columns.index("column_name") if "column_name" in columns else None
        trace.record(
            "schema_retrieval",
            index=self.index_name,
            rows=len(rows),
            tables=sorted({row[table_col] for row in rows}) if table_col is not None else [],
            zero_query_vector=is_zero_vector,
            filters=kwargs.get("filters"),
            hits=[(row[table_col], row[column_col], row[-1]) for row in rows]
            if table_col is not None and column_col is not None
            else [],
        )
        return {
            "manifest": {"column_count": len(columns) + 1},
            "result": {"row_count": len(data_array), "data_array": data_array},
        }

