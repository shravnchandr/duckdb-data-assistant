# Local data assistant

Ask questions about local DuckDB tables in natural language. The assistant routes
questions to the relevant dataset, plans and runs read-only SQL, and returns an
answer with a table or chart when appropriate.

## Quick start

Requires Python 3.12, uv and a free [Kaggle](https://www.kaggle.com) account.

```bash
git clone https://github.com/shravnchandr/duckdb-data-assistant.git
cd duckdb-data-assistant
uv sync --locked
cp local/.env.example local/.env
```

Set `LOCAL_LLM_MODEL` and the credentials for that provider in `local/.env`.
Create a Kaggle API token (Kaggle → Settings → API → Create New Token) and save
it as `~/.kaggle/kaggle.json`, or set `KAGGLE_USERNAME` and `KAGGLE_KEY` in
`local/.env`. Then build the database and ask a question:

```bash
uv run --locked python -m local.seed_db
uv run --locked python -m local.run "Chart monthly revenue in 2017"
```

The first seed downloads about 45 MB from Kaggle; later rebuilds reuse the files.

Start the CLI without a question for interactive chat. Use `--json` for the
structured response, `--show-prompts` to inspect the model inputs, or `--plot`
to open charts in a browser.

## Data

The seed command downloads the public [Olist Brazilian e-commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
and [Olist marketing funnel](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist)
datasets from Kaggle into `local/data/raw/olist` and loads them into DuckDB. It
uses Kaggle API credentials from `KAGGLE_USERNAME` and `KAGGLE_KEY` or
`~/.kaggle/kaggle.json`. To skip the download, pass `--source <dir>` with the 11 CSVs.
The data is not included in this repository. Olist publishes it on Kaggle under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

| Agent | Tables | Example question |
|---|---|---|
| commerce | `orders`, `order_items`, `order_payments`, `order_reviews`, `products`, `category_translation`, `customers`, `sellers`, `geolocation` | Which product categories had the worst average review score? |
| marketing | `marketing_qualified_leads`, `closed_deals` | What is the lead conversion rate by acquisition channel? |

The loader renames `product_name_lenght` and `product_description_lenght` to
`..._length`, and reduces the geolocation file to one row per zip code prefix so
it can be joined without multiplying rows. Review text and category names are in
Portuguese. A question that needs both agents is answered by one query over all
their tables, joining marketing's `closed_deals` to commerce's `sellers` through
`seller_id`.

## Tests

```bash
uv run --locked pytest
```

The tests replace the model with canned responses and use an in-memory DuckDB
table, so they need neither an API key nor the Olist database.

SQL stays on the local machine. The configured model provider receives the
question, schema context with example values, the query plans, and the query
rows used to write the answer. See [local runner documentation](local/README.md) for options.
