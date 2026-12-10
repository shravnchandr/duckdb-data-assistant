from langchain_core.prompts import ChatPromptTemplate

SQL_GEN_SYSTEM_PROMPT = """
Write one read-only DuckDB SELECT query that implements the query plan in the user message.

- Use the fully qualified table names and the exact column names in the plan. Give tables short aliases.
- Use the join type the plan gives for each join.
- Quote identifiers with double quotes only when necessary.
- Use native DuckDB functions, for example date_trunc('month', ts), date_diff('day', start, end) and strftime.
- Cast to VARCHAR for text and to DOUBLE before dividing integers.
- Give every selected column a distinct, readable name.
- Follow the plan's Group By and Sort Order. Do not add columns or filters the plan does not list.
- Use the LIMIT the plan gives. Otherwise add LIMIT 100 to queries that return individual records, and do not
  limit aggregated results.

Return only the SQL.
"""

SQL_GEN_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SQL_GEN_SYSTEM_PROMPT), ("human", "<query_plan>\n{query_plan}\n</query_plan>")]
)

SQL_FIX_SYSTEM_PROMPT = """
A DuckDB query failed. Correct it so that it still answers the question as the plan intends. The user message holds
the question, the query plan, the failed query and the error.

## Rules
- Use only tables and columns from the schema below. If a column is missing from a table, find the table that has
  it in the schema and join to it along a listed relationship.
- Never swap in a different column because its name is similar or the error suggests it. A replacement column must
  mean what the plan intends, according to the schema descriptions.
- Keep the plan's filters, grouping, aggregation and ordering.

Return one read-only SELECT query and nothing else.

## Schema
{schema_context}
"""

SQL_FIX_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SQL_FIX_SYSTEM_PROMPT),
        (
            "human",
            "<question>\n{question}\n</question>\n\n<query_plan>\n{query_plan}\n</query_plan>\n\n"
            "<failed_query>\n{invalid_sql}\n</failed_query>\n\n<error>\n{error_message}\n</error>",
        ),
    ]
)
