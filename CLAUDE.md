# Project notes

Run the local assistant from the repository root with `uv run --locked python -m local.run`.
Use `uv run --locked python -m local.seed_db` to rebuild the database (downloads the Olist data from Kaggle and the
reference data on first run). Add `--with-embeddings` when vector retrieval is needed.
Run the tests with `uv run --locked pytest`. They fake the model and need neither an API key nor the database.
`local/.env` holds API keys: don't read or print it.

- `local/warehouse.py` opens the read-only DuckDB database and reads schema metadata.
- `local/seed_db.py` defines every table and column description and loads the Olist CSVs and the reference data
  (`local/reference_data.py`) into tables, schema indexes and the `agents` registry. Rebuild after changing it.
- `local/catalog.py` writes the schema index, table index and agent registry layout the endpoint reads.
- `core/llm_gateway.py` makes every model call: shared chat models, merged parameters, and dropping parameters
  a model rejects.
- `endpoint/data_assistant/chains/` implements routing, SQL and synthesis; `endpoint/data_assistant/prompts/`
  holds their prompts.
- `endpoint/data_assistant/utility/schema_retrieval.py` picks tables for the optional vector retrieval mode;
  `local/eval_retrieval.py` measures it.
- `base_config.yaml` defines the model aliases and parameters. The local environment selects the model provider.

## Conventions

- Keep prompts general. Facts about the data (meanings, units, formulas, which statuses count) belong in the
  table and column descriptions in `local/seed_db.py`. Prefer fixing the data model, such as a derived column
  or a table at the right grain, over adding a prompt rule.
- Don't use test questions or their answers as prompt examples.
- Prompts keep fixed text in the system message and per-request input last, so providers can cache them;
  `tests/test_prompts.py` enforces this.
- Model behaviour varies between runs. Judge a prompt or data change by running the same questions several times,
  and check figures against hand-written SQL. Run `local.eval_retrieval` after changing retrieval or descriptions.
