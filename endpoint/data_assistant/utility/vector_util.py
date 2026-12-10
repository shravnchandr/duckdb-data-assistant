"""Build schema context from local DuckDB metadata."""

import functools
from collections import defaultdict

from endpoint.data_assistant.utility.schema_retrieval import SelectedTable, TableCandidate, select_tables
from local import trace
from local.llm import LocalEmbeddings, embedding_model_name
from local.warehouse import read_column_index, read_table_index
from loguru import logger


def format_schema_from_documents(documents):
    """
    Format column metadata as a schema description.
    """
    schema_map = defaultdict(
        lambda: {"description": "", "pks": [], "columns": [], "relationships": []}
    )

    for doc in documents:
        (
            content,
            db_name,
            table_name,
            col_name,
            col_type,
            is_pk,
            nullable,
            examples,
            is_fk,
            rel_table,
            rel_col,
            *rest,
        ) = doc
        table_desc = ""
        col_desc = ""

        if content:
            parts = content.split("\n", 1)

            if len(parts) > 0 and ":" in parts[0]:
                table_desc = parts[0].split(":", 1)[1].strip()

            if len(parts) > 1 and ":" in parts[1]:
                col_desc = parts[1].split(":", 1)[1].strip()
            elif len(parts) > 1:
                col_desc = parts[1].strip()

        if table_desc:
            schema_map[table_name]["description"] = table_desc

        if is_pk:
            schema_map[table_name]["pks"].append(col_name)  # type:ignore

        col_data = {
            "name": col_name,
            "type": col_type,
            "nullable": bool(nullable),
            "desc": col_desc,
            "examples": examples if isinstance(examples, list) else [],
        }
        schema_map[table_name]["columns"].append(col_data)  # type:ignore

        if is_fk and rel_table and rel_col:
            rel_str = f"-> JOINS TO {rel_table} ON {col_name} = {rel_col}"
            schema_map[table_name]["relationships"].append(rel_str)  # type:ignore

    output_lines = []

    for table_name, data in schema_map.items():
        output_lines.append(f"TABLE: {table_name}")

        if data["description"]:
            output_lines.append(f"  Description: {data['description']}")

        if data["pks"]:
            output_lines.append(f"  PK: {', '.join(data['pks'])}")

        # Columns
        if data["columns"]:
            output_lines.append("  COLUMNS:")
            for col in data["columns"]:
                # Format examples list: [Examples: A, B, C]
                ex_str = ""
                if col["examples"]:  # type:ignore
                    # Take first 3-5 examples to keep it clean, or all if you prefer
                    joined_ex = ", ".join(str(x) for x in col["examples"][:5])  # type:ignore
                    if len(col["examples"]) > 5:  # type:ignore
                        joined_ex += ", ..."
                    ex_str = f" [Examples: {joined_ex}]"

                output_lines.append(
                    f"    - {col['name']} ({col['type']}{', can be null' if col['nullable'] else ''}): "
                    f"{col['desc']} {ex_str}"
                )  # type:ignore

        # Relationships
        if data["relationships"]:
            output_lines.append("  RELATIONSHIPS:")
            for rel in data["relationships"]:
                output_lines.append(f"    {rel}")

        # Add a blank line between tables
        output_lines.append("")

    return "\n".join(output_lines)


@functools.lru_cache(maxsize=2)
def _embeddings(model_name: str) -> LocalEmbeddings:
    """Load the embedding model once per model name; loading FastEmbed's ONNX model takes seconds."""
    return LocalEmbeddings()


SCHEMA_INDEX_COLUMNS = [
    "content",
    "database_name",
    "table_name",
    "column_name",
    "column_type",
    "is_primary_key",
    "nullable",
    "example",
    "is_foreign_key",
    "related_table",
    "related_column",
]
def _column_docs(catalog_name: str, schema_name: str, agents: dict[str, str]) -> list:
    """Column metadata of every table the agents own, in SCHEMA_INDEX_COLUMNS order."""
    indexes = [f"{catalog_name}.{schema_name}.{index}" for index in agents.values()]
    docs = [list(row) for index in indexes for row in read_column_index(index, SCHEMA_INDEX_COLUMNS)]
    trace.record("schema_retrieval", index=", ".join(indexes), rows=len(docs), tables=sorted({doc[2] for doc in docs}))
    return docs


def select_schema_tables(
    catalog_name: str, schema_name: str, agents: dict[str, str], query: str, retrieval: dict | None = None
) -> tuple[list[SelectedTable], list]:
    """Vector mode's table choice for a question, and the column docs of all the agents' tables.

    Separate from retrieve_schema_context so the evaluation (local/eval_retrieval.py) runs exactly the same code.
    """
    retrieval = retrieval or {}
    docs = _column_docs(catalog_name, schema_name, agents)
    candidates = []
    for agent in agents:
        for table, row_count, vector in read_table_index(agent):
            if vector is None:
                raise RuntimeError(
                    "Tables have no embeddings. Rebuild with `python -m local.seed_db --with-embeddings`, "
                    "using the same LOCAL_EMBEDDING_MODEL as the runner."
                )
            candidates.append(TableCandidate(table, row_count, vector))
    # doc layout follows SCHEMA_INDEX_COLUMNS: [2]=table, [8]=is_fk, [9]=related_table
    foreign_keys = sorted({(doc[2], doc[9]) for doc in docs if doc[8] and doc[9]})

    question_vector = _embeddings(embedding_model_name()).embed_query(query)
    sizes = {len(c.vector) for c in candidates}
    if sizes != {len(question_vector)}:
        raise RuntimeError(
            f"The table embeddings have {sorted(sizes)} dimensions but {embedding_model_name()} gives "
            f"{len(question_vector)}. Rebuild with `python -m local.seed_db --with-embeddings` using the same "
            "LOCAL_EMBEDDING_MODEL as the runner."
        )
    selected = select_tables(
        question_vector,
        candidates,
        foreign_keys,
        top_k=int(retrieval.get("top_k", 4)),
        lookup_max_rows=int(retrieval.get("lookup_max_rows", 100)),
        bridge_slack=int(retrieval.get("bridge_slack", 1)),
        include_parents=bool(retrieval.get("include_parents", True)),
    )
    return selected, docs


def retrieve_schema_context(
    catalog_name: str,
    schema_name: str,
    agents: dict[str, str],
    query: str | None = None,
    retrieval: dict | None = None,
) -> str:
    """Build the schema text for the query-plan prompt.

    agents maps each agent the question uses to its column index table. Several agents are retrieved together,
    so join paths between their tables (such as closed_deals -> sellers) are found.

    retrieval["mode"]:
      "full"   (default) every table of the agents.
      "vector" only the tables chosen by schema_retrieval.select_tables: the top_k tables most similar to the
               question, the bridge tables that join them, and small lookup tables they reference.
    """
    retrieval = retrieval or {}
    if retrieval.get("mode", "full") != "vector":
        return format_schema_from_documents(_column_docs(catalog_name, schema_name, agents))
    if not query:
        raise ValueError("Vector schema retrieval needs the user query.")

    selected, docs = select_schema_tables(catalog_name, schema_name, agents, query, retrieval)
    trace.record(
        "schema_selection",
        candidates=len({doc[2] for doc in docs}),
        tables=[(t.name, t.reason, t.score, t.detail) for t in selected],
    )
    logger.info(
        f"[SchemaRetrieval] vector | selected={[(t.name.rsplit('.', 1)[-1], t.reason) for t in selected]}"
    )
    keep = {t.name for t in selected}
    return format_schema_from_documents([doc for doc in docs if doc[2] in keep])
