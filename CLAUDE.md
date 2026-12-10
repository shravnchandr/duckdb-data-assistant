# Project notes

Run the local assistant from the repository root with `uv run --locked python -m local.run`.
Use `uv run --locked python -m local.seed_db` to rebuild the Olist database (downloads from Kaggle on first run).
Run the tests with `uv run --locked pytest`. They fake the model and need neither an API key nor the database.

- `local/warehouse.py` opens the read-only DuckDB database and reads schema metadata.
- `local/seed_db.py` loads the Olist CSVs and the reference data (`local/reference_data.py`) into tables, schema indexes and the `agents` registry.
- `local/catalog.py` writes the schema index and agent registry layout the endpoint reads.
- `endpoint/data_assistant/chains/` implements routing, SQL and synthesis.
- `endpoint/data_assistant/utility/schema_retrieval.py` picks tables for the optional vector retrieval mode; `local/eval_retrieval.py` measures it.
- `base_config.yaml` defines the model aliases and parameters. The local environment selects the model provider.
