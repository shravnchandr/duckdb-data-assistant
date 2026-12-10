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
from .warehouse import AGENTS_TABLE, catalog_location, db_path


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


def write_index(
    conn: duckdb.DuckDBPyConnection,
    agent: str,
    entries: list[IndexEntry],
    embeddings: LocalEmbeddings | None,
) -> None:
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
    texts = [f"{row[3]}.{row[4]} ({row[5]})\n{row[1]}" for row in rows]
    vectors = embeddings.embed_documents(texts) if embeddings else [None] * len(rows)
    conn.executemany(
        f"INSERT INTO {fq(index_table_name(agent))} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(*row, vector) for row, vector in zip(rows, vectors, strict=True)],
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
