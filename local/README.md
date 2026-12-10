# Local runner

See the [project README](../README.md) for setup. Query results are based on
the Olist e-commerce and marketing funnel datasets.

| Option | Effect |
|---|---|
| No question | Start an interactive session. Follow-ups can refer to the previous answer, its table and chart. |
| `--show-prompts` | Show rendered prompts and intermediate model responses. |
| `--json` | Print the assistant's structured response. |
| `--plot` | Open a generated chart in a browser. |
| `--verbose` | Stream detailed logs to the terminal. |
| `--retrieval vector` | Retrieve relevant schema columns by embedding similarity. |
| `--top-k 25` | Set the number of columns selected per agent in vector mode. |

The seed command writes `local/data/validation_catalog.duckdb`. By default it
stores column metadata without embeddings. To use optional vector retrieval,
build the index with the same embedding model that the runner will use.

```bash
uv run --locked python -m local.seed_db --with-embeddings
uv run --locked python -m local.run --retrieval vector "Which state had the longest average delivery time?"
```

The default embedding model uses FastEmbed. Set `LOCAL_EMBEDDING_MODEL` in
`local/.env` to choose a different model. The default full-schema mode needs
only the chat model.
