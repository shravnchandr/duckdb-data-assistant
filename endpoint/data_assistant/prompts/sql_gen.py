from langchain_core.prompts import ChatPromptTemplate

SQL_GEN_PROMPT = ChatPromptTemplate.from_template("""
Write one read-only DuckDB SELECT query for this plan:

{query_plan}

Use the exact table and column names in the plan. Quote identifiers with double
quotes when necessary. Use VARCHAR for text casts, LIMIT to cap results, and
native DuckDB functions. Return only the SQL.
""")

SQL_FIX_PROMPT_TEMPLATE = ChatPromptTemplate.from_template("""
Correct this DuckDB query while preserving its intent.

Query:
{invalid_sql}

Error:
{error_message}

Return one read-only SELECT query using DuckDB syntax. Return only the SQL.
""")
