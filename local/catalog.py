"""Shared helpers for writing a local database: tables, schema indexes and the agent registry.

Every dataset loader writes the same layout so the endpoint can discover its agents:

- `<schema>.agents` lists each agent, the index table that describes its tables and
  the description the router shows the model.
- `<schema>.<agent>_schema` holds one row per column, with descriptions, example
  values, keys and optional embeddings.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from tempfile import TemporaryDirectory

import duckdb

from .llm import LocalEmbeddings
from .warehouse import AGENTS_TABLE, catalog_location, db_path, table_index_name


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str
    primary_key: bool = False
    reference: tuple[str, str] | None = None


@dataclass(frozen=True)
class IndexEntry:
    table: str
    table_description: str
    column: Column
    examples: list[str]
    nullable: bool = False


def fq(table: str) -> str:
    catalog, schema = catalog_location()
    return f"{catalog}.{schema}.{table}"


@contextmanager
def staged_database() -> Iterator[duckdb.DuckDBPyConnection]:
    """Build a fresh database next to the live one and swap it in only on success."""
    catalog, schema = catalog_location()
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = path.parent.joinpath(temp_dir, path.name)
        with duckdb.connect(str(staged)) as conn:
            conn.execute(f"CREATE SCHEMA {schema}")
            yield conn
        staged.replace(path)
    print(f"Wrote {path}")


def index_table_name(agent: str) -> str:
    return f"{agent}_schema"


@dataclass(frozen=True)
class TableDoc:
    """What the table index stores about one table."""

    table: str
    description: str
    row_count: int
    columns: list[Column]


def table_document(doc: TableDoc) -> str:
    """The text embedded for a table: its name, description and column names with their descriptions.

    Column names and descriptions are included so that a question about, say, "population" can match a table
    whose own description does not use that word.
    """
    columns = "; ".join(f"{col.name}: {col.description.split('. ')[0].rstrip('.')}" for col in doc.columns)
    return f"Table {doc.table}: {doc.description}\nColumns: {columns}"


def write_table_index(
    conn: duckdb.DuckDBPyConnection, agent: str, docs: list[TableDoc], embeddings: LocalEmbeddings | None
) -> None:
    """One row per table for schema retrieval (see endpoint/data_assistant/utility/schema_retrieval.py).

    Embeddings are optional: without them the index still lists the tables, and vector retrieval explains how to
    build them.
    """
    texts = [table_document(doc) for doc in docs]
    vectors = embeddings.embed_documents(texts) if embeddings else [None] * len(docs)
    conn.execute(f"""
        CREATE TABLE {fq(table_index_name(agent))} (
            table_name VARCHAR, description VARCHAR, row_count BIGINT, content VARCHAR, embedding DOUBLE[]
        )
    """)
    conn.executemany(
        f"INSERT INTO {fq(table_index_name(agent))} VALUES (?, ?, ?, ?, ?)",
        [(fq(d.table), d.description, d.row_count, text, vector) for d, text, vector in zip(docs, texts, vectors, strict=True)],
    )


def write_index(conn: duckdb.DuckDBPyConnection, agent: str, entries: list[IndexEntry]) -> None:
    """One row per column: the source of the schema text the planner sees, and of the foreign keys."""
    catalog, schema = catalog_location()
    rows = []
    for ordinal, e in enumerate(entries):
        ref_table, ref_col = e.column.reference or (None, None)
        rows.append((
            ordinal, f"Table: {e.table_description}\nColumn: {e.column.description}",
            f"{catalog}.{schema}", fq(e.table), e.column.name, e.column.type, e.column.primary_key,
            e.nullable, e.examples, ref_table is not None, fq(ref_table) if ref_table else None, ref_col,
        ))
    conn.execute(f"""
        CREATE TABLE {fq(index_table_name(agent))} (
            ordinal INTEGER, content VARCHAR, database_name VARCHAR, table_name VARCHAR,
            column_name VARCHAR, column_type VARCHAR, is_primary_key BOOLEAN, nullable BOOLEAN,
            example VARCHAR[], is_foreign_key BOOLEAN, related_table VARCHAR,
            related_column VARCHAR, embedding DOUBLE[]
        )
    """)
    conn.executemany(
        f"INSERT INTO {fq(index_table_name(agent))} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(*row, None) for row in rows],
    )


def write_agents(conn: duckdb.DuckDBPyConnection, descriptions: dict[str, str]) -> None:
    """Register the agents the router may choose, in the order given."""
    conn.execute(
        f"CREATE TABLE {fq(AGENTS_TABLE)} (ordinal INTEGER, agent VARCHAR, index_table VARCHAR, description VARCHAR)"
    )
    conn.executemany(
        f"INSERT INTO {fq(AGENTS_TABLE)} VALUES (?, ?, ?, ?)",
        [(i, agent, index_table_name(agent), text) for i, (agent, text) in enumerate(descriptions.items())],
    )
