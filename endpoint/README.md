# Query workflow

`data_assistant/llm_chain.py` assembles the router, SQL workers, and synthesis
step into one LangChain runnable. The CLI uses this runnable directly.

The router chooses from the agents registered in the local database's `agents`
table (written by `local/seed_db.py`).
Each agent receives table metadata from the local database, plans a query, and
runs that query in DuckDB. When the router picks several agents, one agent plans
a single query over all their tables. The synthesis step formats the answer and chart.
The result includes the underlying query rows and token usage.
