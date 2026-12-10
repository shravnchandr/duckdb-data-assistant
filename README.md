# DuckDB data assistant

[![tests](https://github.com/shravnchandr/duckdb-data-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/shravnchandr/duckdb-data-assistant/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Ask questions in plain English or Portuguese about Olist's Brazilian e-commerce data.
An LLM routes each question, plans read-only DuckDB SQL, and answers in the question's
language with a table or chart. Follow-ups such as "and in 2018?" build on the last answer.

**Key finding:** on this 17-table schema, sending the planner the whole schema beat
retrieving only relevant tables (RAG). When retrieval missed one table, `exchange_rates`,
the answer reported revenue ten times too high, with no error. See
[Schema retrieval](#schema-retrieval-rag) for the measurements.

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

The first seed downloads about 45 MB from Kaggle and a few MB of public reference
data; later rebuilds reuse the files.

Start the CLI without a question for interactive chat. Use `--json` for the
structured response, `--show-prompts` to inspect the model inputs, or `--plot`
to open charts in a browser. See the [local runner documentation](local/README.md)
for every option.

## How it works

1. **Route.** The router picks the datasets (agents) a question needs, or answers
   directly for greetings and for operations on the previous answer, such as
   translating it. It also rewrites follow-ups as standalone questions and notes the
   user's language.
2. **Plan.** For each question, a planner reads the schema of the chosen agents (table
   and column descriptions with example values and join paths) and writes a query plan.
   A question that needs both datasets gets one plan over all their tables.
3. **Run.** The plan becomes one read-only DuckDB query. If it fails, a repair step
   that sees the question, schema and plan fixes it. Results are capped at 1,000 rows.
4. **Answer.** The answer step writes the response and chart from the rows and the
   plan, in the user's language.

The [query workflow documentation](endpoint/README.md) covers the code and the
conversation history format.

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
| commerce (reference data) | `regions`, `states`, `municipalities`, `calendar`, `exchange_rates`, `inflation` | Which region has the highest revenue per capita? |
| marketing | `marketing_qualified_leads`, `closed_deals` | What is the lead conversion rate by acquisition channel? |

The reference tables come from public Brazilian sources and are downloaded on the
first seed to `local/data/raw/reference`, with no credentials needed. To seed without
network access, pass `--reference-source <dir>` with the six CSVs:

- `regions`, `states`, `municipalities`: population and GDP from
  [IBGE](https://servicodados.ibge.gov.br/api/docs), Brazil's statistics office.
- `calendar`: every day from Sep 2016 to Dec 2018, with national holidays from
  [BrasilAPI](https://brasilapi.com.br/docs) and Black Friday, Cyber Monday and Mother's Day.
- `exchange_rates`, `inflation`: USD/BRL rates and IPCA inflation from
  [Banco Central do Brasil](https://dadosabertos.bcb.gov.br/). Every day has a rate; weekends and
  holidays carry the latest business day's.

They join through foreign keys: `customers` and `sellers` have a municipality key (city
and state, normalized the same way on both sides), `orders` has `order_purchase_date`
(to `calendar` and `exchange_rates`), `calendar.month_start` joins to `inflation`, and
state codes join to `states`, which join to `regions`.

The loader also prepares the Olist data:

- `orders` gains `days_late` (positive late, negative early) and `is_late`, so the
  sign of a delivery delay is in the column name rather than in a formula.
- `product_name_lenght` and `product_description_lenght` become `..._length`.
- The geolocation file is reduced to one row per zip code prefix, so it can be
  joined without multiplying rows.
- Leads with no recorded channel get `unknown`, the same value as untracked ones.

Review text and category names are in Portuguese. A question that needs both agents
is answered by one query over all their tables, joining marketing's `closed_deals` to
commerce's `sellers` through `seller_id`.

## Configuration

- `local/.env`: the chat model (`LOCAL_LLM_MODEL`, any LangChain `provider:model`), its
  API key, the optional embedding model, and Kaggle credentials.
- `base_config.yaml`: model parameters sent with every call (`temperature`,
  `max_retries`, `timeout`). A parameter the model rejects as unsupported, such as
  `temperature` on models that accept only their default, is dropped automatically
  for the rest of the session.
- `endpoint/data_assistant/config.yaml`: row limits, SQL repair attempts, how much
  conversation history the router sees, and schema retrieval.

## Schema retrieval (RAG)

By default the query planner sees every table of the agents a question uses. That fits
easily in the prompt and stays identical across questions, so the provider caches it.
Vector mode instead sends only the tables that look relevant, which is what a much
larger schema would need:

```bash
uv run --locked python -m local.seed_db --with-embeddings   # embed each table once
uv run --locked python -m local.run --retrieval vector "Which region has the highest revenue per capita?"
```

How a question becomes a schema:

1. **Index** (`local/catalog.py`, at seed time). Each table gets one embedding of its
   name, description and column names, stored in `<agent>_tables`.
2. **Rank** (`endpoint/data_assistant/utility/schema_retrieval.py`). The question is
   embedded with the same model, and the `top_k` tables with the highest cosine
   similarity are "matched".
3. **Bridge**. Foreign keys form a graph of tables. Search finds the tables on simple
   join paths between matched tables, up to `bridge_slack` joins longer than the shortest
   path, because the shortest one isn't always the one the question means.
4. **Lookup**. Small tables a selected table references (`lookup_max_rows`) and every
   parent of a matched table (`include_parents`) are added.
5. **Format** (`endpoint/data_assistant/utility/vector_util.py`). Only the selected
   tables' columns go into the planner's prompt. The CLI prints each selected table with
   its reason and similarity.

Steps 2–4 are pure functions, tested in `tests/test_schema_retrieval.py`. The settings
are under `schema_retrieval` in `endpoint/data_assistant/config.yaml`.

`local.eval_retrieval` checks retrieval against hand-listed tables for 21 questions,
without calling a chat model:

```bash
uv run --locked python -m local.eval_retrieval --top-k 3 --verbose
```

On this schema, retrieving every needed table for all 21 questions took `top_k: 4`,
which sends about 74% of the full schema text. With `top_k: 3` it was 19 of 21, and the
misses were silent: a missing `exchange_rates` table produced a revenue figure ten times
too high, with no error. So full mode stays the default here; vector mode pays off once a
schema is too large to send whole.

## Tests

```bash
uv run --locked pytest
```

The tests replace the model with canned responses and use in-memory DuckDB tables,
so they need neither an API key nor the Olist database.

## Privacy

SQL runs on the local machine against a read-only database. The configured model
provider receives the question, the recent conversation, the schema with example
values, the query plans, and the query rows used to write the answer.
