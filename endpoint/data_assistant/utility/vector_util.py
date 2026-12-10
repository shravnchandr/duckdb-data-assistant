"""Build schema context from local DuckDB metadata."""

import functools
from collections import defaultdict
from typing import cast

from local.llm import LocalEmbeddings, embedding_model_name
from local.warehouse import LocalVectorIndex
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
ALL_ROWS = 10000


def _search(index, query_vector: list[float], num_results: int, filters: dict | None = None) -> list:
    extra = {"filters": filters} if filters else {}
    search_results = index.similarity_search(
        query_vector=query_vector,
        columns=SCHEMA_INDEX_COLUMNS,
        num_results=num_results,
        **extra,
    )
    return cast(list, search_results["result"].get("data_array") or [])


def retrieve_schemas_str(
    catalog_name: str,
    schema_name: str,
    collection_name: str,
    query: str | None = None,
    retrieval: dict | None = None,
) -> str:
    """
    Builds the schema context for the query-plan prompt.

    retrieval["mode"]:
      "full"   (default) every column in the index, i.e. an all-zero query vector.
      "vector" embed `query`, keep the `top_k` most similar columns, then add the
               primary/foreign keys of every matched table so join paths survive.
               Uses the embedding model that built the local index.
    """
    retrieval = retrieval or {}
    full_index_name = f"{catalog_name}.{schema_name}.{collection_name}"
    index = LocalVectorIndex(full_index_name)

    if retrieval.get("mode", "full") != "vector":
        return format_schema_from_documents(_search(index, [], ALL_ROWS))

    if not query:
        raise ValueError("Vector schema retrieval needs the user query.")
    query_vector = _embeddings(embedding_model_name()).embed_query(query)
    hits = _search(index, query_vector, int(retrieval.get("top_k", 25)))

    # doc layout follows SCHEMA_INDEX_COLUMNS: [2]=table, [3]=column, [5]=is_pk, [8]=is_fk
    matched_tables = sorted({doc[2] for doc in hits})
    table_docs = (
        # Key columns only need the matched tables' metadata, not similarity scores.
        _search(index, [], ALL_ROWS, filters={"table_name": matched_tables})
        if matched_tables
        else []
    )
    hit_columns = {(doc[2], doc[3]) for doc in hits}
    key_docs = [
        doc for doc in table_docs if (doc[2], doc[3]) not in hit_columns and (doc[5] or doc[8])
    ]
    logger.info(
        f"[SchemaRetrieval] vector | index={full_index_name} | hits={len(hits)} | "
        f"tables={len(matched_tables)} | added_keys={len(key_docs)}"
    )
    return format_schema_from_documents(hits + key_docs)
