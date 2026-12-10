# Query workflow

`data_assistant/llm_chain.py` assembles the router, SQL workers, and synthesis
step into one LangChain runnable. The CLI uses this runnable directly.

The router chooses from the agents registered in the local database's `agents`
table (written by `local/seed_db.py`).
Each agent receives table metadata from the local database, plans a query, and
runs that query in DuckDB. When the router picks several agents, one agent plans
a single query over all their tables. A failed query is repaired by a model call
that sees the question, schema and plan. The synthesis step writes the answer and
chart from the rows and each query plan, in the language the router detected.
The result includes the underlying query rows and token usage.

If a model call fails, the answer says so instead of reporting that no data was
found; details go to the log. Prompts are in `data_assistant/prompts/`, with fixed
instructions first so providers can cache them.

## Conversation history

Requests carry `conversation_history`, a list of `{"role": "user" | "assistant", "content": ...}` messages,
oldest first. An assistant message may also include the `table` and `chart` the client received
(`final_table_data` and `final_chart_data`), so follow-ups such as "sort that" or "translate the chart" can use
them.

The router sees only the last `max_messages` messages, and only the latest answer keeps its table and chart,
cut to `max_table_rows` rows and marked with its total row count. Both limits are in `config.yaml`. Requests to
sort or filter a table that was cut are answered with a new query instead of by editing the partial table.
