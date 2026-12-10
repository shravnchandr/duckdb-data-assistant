# Local runner

See the [project README](../README.md) for setup. Query results are based on
the Olist e-commerce and marketing funnel datasets and the Brazilian reference data.

| Option | Effect |
|---|---|
| No question | Start an interactive session. Follow-ups can refer to the previous answer, its table and chart. |
| `--llm gpt-4.1` | Model alias from `base_config.yaml`. Locally every alias runs the model in `LOCAL_LLM_MODEL`. |
| `--show-prompts` | Show rendered prompts and intermediate model responses. |
| `--json` | Print the assistant's structured response. |
| `--plot` | Open a generated chart in a browser. |
| `--verbose` | Stream detailed logs to the terminal. |
| `--retrieval vector` | Send the planner only the tables relevant to the question (see the README's schema retrieval section). |
| `--top-k 4` | Set the number of tables matched by similarity in vector mode, before bridge and lookup tables. |

The seed command writes `local/data/validation_catalog.duckdb`. Use `--source <dir>`
and `--reference-source <dir>` to load CSVs you already have. By default it
stores table metadata without embeddings. To use optional vector retrieval,
embed the tables with the same embedding model that the runner will use, and
check retrieval quality with `local.eval_retrieval`.

```bash
uv run --locked python -m local.seed_db --with-embeddings
uv run --locked python -m local.eval_retrieval
uv run --locked python -m local.run --retrieval vector "Which state had the longest average delivery time?"
```

The default embedding model uses FastEmbed. Set `LOCAL_EMBEDDING_MODEL` in
`local/.env` to choose a different model. The default full-schema mode needs
only the chat model.
