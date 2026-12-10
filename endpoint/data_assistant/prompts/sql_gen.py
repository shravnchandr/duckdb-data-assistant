from langchain_core.prompts import ChatPromptTemplate

SQL_GEN_PROMPT = ChatPromptTemplate.from_template("""
Write one read-only DuckDB SELECT query that implements this plan:

{query_plan}

- Use the fully qualified table names and the exact column names in the plan. Give tables short aliases.
- Quote identifiers with double quotes only when necessary.
- Use native DuckDB functions, for example date_trunc('month', ts), date_diff('day', start, end) and strftime.
- Cast to VARCHAR for text and to DOUBLE before dividing integers.
- Follow the plan's Group By and Sort Order. Do not add columns or filters the plan does not list.
- Use the LIMIT the plan gives. Otherwise add LIMIT 100 to queries that return individual records, and do not
  limit aggregated results.

Return only the SQL.
""")

SQL_FIX_PROMPT_TEMPLATE = ChatPromptTemplate.from_template("""
A DuckDB query failed. Correct it so that it still answers the question as the plan intends.

## Question
{question}

## Schema
{schema_context}

## Query plan
{query_plan}

## Failed query
{invalid_sql}

## Error
{error_message}

## Rules
- Use only tables and columns from the schema. If a column is missing from a table, find the table that has it in
  the schema and join to it along a listed relationship.
- Never swap in a different column because its name is similar or the error suggests it. A replacement column must
  mean what the plan intends, according to the schema descriptions.
- Keep the plan's filters, grouping, aggregation and ordering.

Return one read-only SELECT query and nothing else.
""")
