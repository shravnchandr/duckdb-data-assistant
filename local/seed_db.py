"""Build the local database from the Olist Brazilian e-commerce and marketing funnel datasets on Kaggle.

Creates two agents:
  commerce   orders, items, payments, reviews, products, customers, sellers, geolocation
  marketing  marketing-qualified leads and the deals closed with them

The CSVs are downloaded once to local/data/raw/olist using Kaggle API credentials
from KAGGLE_USERNAME / KAGGLE_KEY or ~/.kaggle/kaggle.json. Pass --source to load
CSVs you downloaded yourself.
"""

import argparse
import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import requests

from .bootstrap import install
from .catalog import Column, IndexEntry, TableDoc, fq, staged_database, write_agents, write_index, write_table_index
from .llm import LocalEmbeddings
from .reference_data import FILES as REFERENCE_FILES
from .reference_data import REFERENCE_DIR, city_key_sql
from .reference_data import download as download_reference_data
from .warehouse import DATA_DIR

RAW_DIR = DATA_DIR / "raw" / "olist"
KAGGLE_DATASETS = {
    "olistbr/brazilian-ecommerce": [
        "olist_customers_dataset.csv",
        "olist_geolocation_dataset.csv",
        "olist_order_items_dataset.csv",
        "olist_order_payments_dataset.csv",
        "olist_order_reviews_dataset.csv",
        "olist_orders_dataset.csv",
        "olist_products_dataset.csv",
        "olist_sellers_dataset.csv",
        "product_category_name_translation.csv",
    ],
    "olistbr/marketing-funnel-olist": [
        "olist_closed_deals_dataset.csv",
        "olist_marketing_qualified_leads_dataset.csv",
    ],
}


@dataclass(frozen=True)
class Table:
    csv: str
    description: str
    columns: list[Column]
    renames: dict[str, str] | None = None  # target column -> CSV column
    cleanups: dict[str, str] | None = None  # target column -> SQL expression over CSV columns, applied at load
    select: str | None = None  # custom SELECT over `src`, used instead of the column casts
    source: str = "olist"  # "olist" (Kaggle CSVs) or "reference" (public reference data, see reference_data.py)


ID = "(32-character hexadecimal)"
BRL = "in Brazilian reais (BRL)"

TABLES: dict[str, dict[str, Table]] = {
    "commerce": {
        "orders": Table(
            "olist_orders_dataset.csv",
            "One row per order placed on the Olist marketplace, with its status and lifecycle timestamps. "
            "Regular activity runs from Jan 2017 to Aug 2018: before that there are only 329 orders (none in "
            "Nov 2016), and after it only 20 stray orders in Sep and Oct 2018, none delivered. Treat Aug 2018 "
            "as the latest complete month. For delivery timeliness use days_late and is_late: most orders arrive "
            "before the promised date, so average days_late is negative almost everywhere, and the latest "
            "deliveries are those with the highest days_late or the highest share of is_late.",
            [
                Column("order_id", "VARCHAR", f"Unique order identifier {ID}.", primary_key=True),
                Column("customer_id", "VARCHAR", "Order-level customer key; each order has its own customer_id. "
                       "Use customers.customer_unique_id to count distinct people.",
                       reference=("customers", "customer_id")),
                Column("order_status", "VARCHAR", "Order status: delivered, shipped, canceled, unavailable, "
                       "invoiced, processing, created or approved. Counts of orders placed include every "
                       "status. For revenue or sales, exclude canceled and unavailable orders unless the "
                       "question says otherwise."),
                Column("order_purchase_timestamp", "TIMESTAMP", "When the customer placed the order. "
                       "Use this for monthly order and revenue trends."),
                Column("order_purchase_date", "DATE", "Date the order was placed; joins to calendar.date and "
                       "exchange_rates.date.", reference=("calendar", "date")),
                Column("order_approved_at", "TIMESTAMP", "When payment was approved. Null if never approved."),
                Column("order_delivered_carrier_date", "TIMESTAMP", "When the seller handed the order to the "
                       "carrier. Null if not shipped."),
                Column("order_delivered_customer_date", "TIMESTAMP", "When the customer received the order. "
                       "Null if not delivered."),
                Column("order_estimated_delivery_date", "TIMESTAMP", "Delivery date promised to the customer "
                       "at purchase."),
                Column("days_late", "INTEGER", "Days the order arrived after the promised date: positive means "
                       "late, negative means early, 0 means on the promised day. Null if not delivered."),
                Column("is_late", "BOOLEAN", "True if the order arrived after the promised day (days_late > 0). "
                       "Null if not delivered. The share of late orders is avg(is_late::INTEGER)."),
            ],
            cleanups={
                "order_purchase_date": "CAST(order_purchase_timestamp AS TIMESTAMP)",
                # Derived at load, so the sign is in the column's name rather than in a formula to apply.
                "days_late": "date_diff('day', CAST(order_estimated_delivery_date AS TIMESTAMP), "
                             "CAST(order_delivered_customer_date AS TIMESTAMP))",
                # Late means after the promised day; the promised date has no time of day.
                "is_late": "date_diff('day', CAST(order_estimated_delivery_date AS TIMESTAMP), "
                           "CAST(order_delivered_customer_date AS TIMESTAMP)) > 0",
            },
        ),
        "order_items": Table(
            "olist_order_items_dataset.csv",
            "Bridge table with one row per item in an order, linking orders to products and sellers. "
            f"Revenue (GMV) is sum(price), plus freight_value when shipping is included; amounts {BRL}.",
            [
                Column("order_id", "VARCHAR", "Order containing this item.", primary_key=True,
                       reference=("orders", "order_id")),
                Column("order_item_id", "INTEGER", "Sequence number of the item within the order (1, 2, ...). "
                       "The number of items in an order is its max order_item_id.", primary_key=True),
                Column("product_id", "VARCHAR", "Product sold.", reference=("products", "product_id")),
                Column("seller_id", "VARCHAR", "Seller who fulfilled the item.", reference=("sellers", "seller_id")),
                Column("shipping_limit_date", "TIMESTAMP", "Deadline for the seller to hand the item to the carrier."),
                Column("price", "DOUBLE", f"Item price {BRL}, excluding freight."),
                Column("freight_value", "DOUBLE", f"Freight charged for this item {BRL}."),
            ],
        ),
        "order_payments": Table(
            "olist_order_payments_dataset.csv",
            f"Payments for each order. An order can be paid with several methods, one row per payment; amounts {BRL}.",
            [
                Column("order_id", "VARCHAR", "Order being paid.", primary_key=True, reference=("orders", "order_id")),
                Column("payment_sequential", "INTEGER", "Sequence number of this payment within the order.",
                       primary_key=True),
                Column("payment_type", "VARCHAR", "Payment method: credit_card, boleto (Brazilian bank slip), "
                       "voucher, debit_card or not_defined."),
                Column("payment_installments", "INTEGER", "Number of installments chosen for credit card payments."),
                Column("payment_value", "DOUBLE", f"Amount paid {BRL}, including freight."),
            ],
        ),
        "order_reviews": Table(
            "olist_order_reviews_dataset.csv",
            "Customer satisfaction reviews submitted after delivery, about one per order. Review titles and "
            "messages are free text written by customers in Brazilian Portuguese and are often empty.",
            [
                Column("review_id", "VARCHAR", f"Review identifier {ID}. A few reviews cover several orders."),
                Column("order_id", "VARCHAR", "Order being reviewed.", reference=("orders", "order_id")),
                Column("review_score", "INTEGER", "Satisfaction score from 1 (worst) to 5 (best)."),
                Column("review_comment_title", "VARCHAR", "Review title in Portuguese. Usually null."),
                Column("review_comment_message", "VARCHAR", "Review text in Portuguese. Null for about 59% of reviews."),
                Column("review_creation_date", "TIMESTAMP", "When the satisfaction survey was sent to the customer."),
                Column("review_answer_timestamp", "TIMESTAMP", "When the customer answered the survey."),
            ],
        ),
        "products": Table(
            "olist_products_dataset.csv",
            "Products sold on Olist with their Portuguese category name and physical attributes. Join "
            "category_translation for English category names.",
            [
                Column("product_id", "VARCHAR", f"Unique product identifier {ID}.", primary_key=True),
                Column("product_category_name", "VARCHAR", "Category name in Portuguese snake_case. Null for "
                       "about 2% of products.", reference=("category_translation", "product_category_name")),
                Column("product_name_length", "INTEGER", "Number of characters in the product name."),
                Column("product_description_length", "INTEGER", "Number of characters in the product description."),
                Column("product_photos_qty", "INTEGER", "Number of published product photos."),
                Column("product_weight_g", "INTEGER", "Weight in grams."),
                Column("product_length_cm", "INTEGER", "Length in centimetres."),
                Column("product_height_cm", "INTEGER", "Height in centimetres."),
                Column("product_width_cm", "INTEGER", "Width in centimetres."),
            ],
            renames={
                "product_name_length": "product_name_lenght",
                "product_description_length": "product_description_lenght",
            },
        ),
        "category_translation": Table(
            "product_category_name_translation.csv",
            "Maps Portuguese product category names to English. Two categories (pc_gamer and "
            "portateis_cozinha_e_preparadores_de_alimentos) have no translation, so LEFT JOIN and fall back "
            "to the Portuguese name.",
            [
                Column("product_category_name", "VARCHAR", "Category name in Portuguese.", primary_key=True),
                Column("product_category_name_english", "VARCHAR", "Category name in English snake_case."),
            ],
        ),
        "customers": Table(
            "olist_customers_dataset.csv",
            "Customer location for each order. customer_id is unique per order; customer_unique_id identifies "
            "the person, so repeat customers have several customer_id values.",
            [
                Column("customer_id", "VARCHAR", "Order-level customer key, joins to orders.customer_id.",
                       primary_key=True),
                Column("customer_unique_id", "VARCHAR", "Identifier of the person. Count distinct values to "
                       "count customers."),
                Column("customer_zip_code_prefix", "VARCHAR", "First five digits of the customer's postal code.",
                       reference=("geolocation", "zip_code_prefix")),
                Column("customer_city", "VARCHAR", "Customer city in lowercase Portuguese without accents."),
                Column("customer_state", "VARCHAR", "Two-letter Brazilian state code, for example SP, RJ or MG.",
                       reference=("states", "state_code")),
                Column("customer_municipality_key", "VARCHAR", "Normalized city and state that join to "
                       "municipalities.municipality_key, for city population. About 0.6% of customers are in "
                       "districts that are not municipalities and have no match.",
                       reference=("municipalities", "municipality_key")),
            ],
            cleanups={"customer_municipality_key": f"{city_key_sql('customer_city')} || '|' || customer_state"},
        ),
        "sellers": Table(
            "olist_sellers_dataset.csv",
            "Sellers who fulfilled orders on Olist and their location. seller_id also appears in the marketing "
            "funnel's closed deals.",
            [
                Column("seller_id", "VARCHAR", f"Unique seller identifier {ID}.", primary_key=True),
                Column("seller_zip_code_prefix", "VARCHAR", "First five digits of the seller's postal code.",
                       reference=("geolocation", "zip_code_prefix")),
                Column("seller_city", "VARCHAR", "Seller city in lowercase Portuguese."),
                Column("seller_state", "VARCHAR", "Two-letter Brazilian state code.",
                       reference=("states", "state_code")),
                Column("seller_municipality_key", "VARCHAR", "Normalized city and state that join to "
                       "municipalities.municipality_key. Sellers in districts or with misspelled cities have no match.",
                       reference=("municipalities", "municipality_key")),
            ],
            cleanups={"seller_municipality_key": f"{city_key_sql('seller_city')} || '|' || seller_state"},
        ),
        "geolocation": Table(
            "olist_geolocation_dataset.csv",
            "Approximate location of each Brazilian postal code prefix, one row per prefix: the average of all "
            "points recorded for it and its most common city and state.",
            [
                Column("zip_code_prefix", "VARCHAR", "First five digits of a postal code.", primary_key=True),
                Column("latitude", "DOUBLE", "Average latitude."),
                Column("longitude", "DOUBLE", "Average longitude."),
                Column("city", "VARCHAR", "Most common city name for the prefix."),
                Column("state", "VARCHAR", "Two-letter Brazilian state code.", reference=("states", "state_code")),
            ],
            # The raw file has ~1M points with many per prefix; joining it directly multiplies rows.
            select="""
                SELECT geolocation_zip_code_prefix AS zip_code_prefix,
                       avg(CAST(geolocation_lat AS DOUBLE)) AS latitude,
                       avg(CAST(geolocation_lng AS DOUBLE)) AS longitude,
                       mode(geolocation_city) AS city,
                       mode(geolocation_state) AS state
                FROM src GROUP BY geolocation_zip_code_prefix
            """,
        ),
        "regions": Table(
            "regions.csv",
            "Brazil's five regions with population and GDP summed from their states (IBGE). Use it for region-level "
            "figures such as revenue per person in a region.",
            [
                Column("region_code", "VARCHAR", "Region code: N (North), NE (Northeast), CO (Center-West), "
                       "SE (Southeast) or S (South).", primary_key=True),
                Column("region_name", "VARCHAR", "Region name in Portuguese: Norte, Nordeste, Centro-Oeste, "
                       "Sudeste or Sul."),
                Column("state_count", "INTEGER", "Number of states in the region."),
                Column("population_2017", "INTEGER", "IBGE population estimate for 2017."),
                Column("population_2018", "INTEGER", "IBGE population estimate for 2018."),
                Column("gdp_2017_brl", "BIGINT", "Gross domestic product in 2017, in Brazilian reais."),
                Column("gdp_per_capita_2017_brl", "DOUBLE", "GDP per person in 2017, in Brazilian reais."),
            ],
            source="reference",
        ),
        "states": Table(
            "states.csv",
            "Brazil's 26 states and the Federal District (DF), with population and GDP from IBGE, the national "
            "statistics office. Use it for state-level per-capita figures; use regions for region-level figures.",
            [
                Column("state_code", "VARCHAR", "Two-letter state code, as in customer_state and seller_state.",
                       primary_key=True),
                Column("state_name", "VARCHAR", "State name in Portuguese."),
                Column("region_code", "VARCHAR", "Region the state belongs to.", reference=("regions", "region_code")),
                Column("population_2017", "INTEGER", "IBGE population estimate for 2017."),
                Column("population_2018", "INTEGER", "IBGE population estimate for 2018."),
                Column("gdp_2017_brl", "BIGINT", "Gross domestic product in 2017, in Brazilian reais."),
                Column("gdp_per_capita_2017_brl", "DOUBLE", "GDP per person in 2017, in Brazilian reais."),
            ],
            source="reference",
        ),
        "municipalities": Table(
            "municipalities.csv",
            "Brazil's municipalities (cities and towns) with their state and 2018 population, from IBGE.",
            [
                Column("municipality_key", "VARCHAR", "Normalized name and state, such as 'sao paulo|SP'; joins "
                       "to customers.customer_municipality_key and sellers.seller_municipality_key.",
                       primary_key=True),
                Column("municipality_id", "INTEGER", "IBGE municipality code."),
                Column("municipality_name", "VARCHAR", "Official name in Portuguese, with accents."),
                Column("state_code", "VARCHAR", "Two-letter state code.", reference=("states", "state_code")),
                Column("population_2018", "INTEGER", "IBGE population estimate for 2018."),
            ],
            cleanups={"municipality_key": f"{city_key_sql('municipality_name')} || '|' || state_code"},
            source="reference",
        ),
        "calendar": Table(
            "calendar.csv",
            "One row per day from Sep 2016 to Dec 2018, with Brazilian national holidays and the biggest "
            "e-commerce dates. Join on orders.order_purchase_date for weekday, holiday or sales-event analysis.",
            [
                Column("date", "DATE", "The day.", primary_key=True),
                Column("year", "INTEGER", "Year."),
                Column("month", "INTEGER", "Month number, 1 to 12."),
                Column("month_start", "DATE", "First day of the month; joins to inflation.month.",
                       reference=("inflation", "month")),
                Column("weekday", "VARCHAR", "Day of the week in English, for example Monday."),
                Column("is_weekend", "BOOLEAN", "True on Saturday and Sunday."),
                Column("holiday_name", "VARCHAR", "Name of the national holiday in Portuguese, such as Natal or "
                       "Carnaval; null on other days."),
                Column("is_holiday", "BOOLEAN", "True on national holidays."),
                Column("is_business_day", "BOOLEAN", "True on weekdays that are not national holidays."),
                Column("retail_event", "VARCHAR", "Black Friday, Cyber Monday or Mother's Day (second Sunday of "
                       "May, a major gift date in Brazil); null on other days."),
            ],
            source="reference",
        ),
        "exchange_rates": Table(
            "exchange_rates.csv",
            "US dollar exchange rate (PTAX selling rate) from Banco Central do Brasil, one row per day from Sep "
            "2016 to Dec 2018; weekends and holidays carry the latest business day's rate. To convert an amount in "
            "BRL to USD, join on the date and divide by usd_brl.",
            [
                Column("date", "DATE", "The day.", primary_key=True, reference=("calendar", "date")),
                Column("usd_brl", "DOUBLE", "Brazilian reais per US dollar."),
                Column("rate_date", "DATE", "Business day the rate was published; earlier than date on weekends "
                       "and holidays."),
            ],
            source="reference",
        ),
        "inflation": Table(
            "inflation.csv",
            "Monthly consumer price inflation in Brazil (IPCA) from Banco Central do Brasil, Sep 2016 to Dec "
            "2018. Join on calendar.month_start or date_trunc('month', a date).",
            [
                Column("month", "DATE", "First day of the month.", primary_key=True),
                Column("ipca_pct", "DOUBLE", "Price change during the month, in percent."),
            ],
            source="reference",
        ),
    },
    "marketing": {
        "marketing_qualified_leads": Table(
            "olist_marketing_qualified_leads_dataset.csv",
            "Marketing-qualified leads (MQLs): businesses that asked to sell on Olist through a landing page "
            "between Jun 2017 and May 2018. A lead converted if it has a row in closed_deals.",
            [
                Column("mql_id", "VARCHAR", f"Unique lead identifier {ID}.", primary_key=True),
                Column("first_contact_date", "DATE", "Date the lead first signed up on a landing page."),
                Column("landing_page_id", "VARCHAR", "Landing page where the lead signed up."),
                Column("origin", "VARCHAR", "Acquisition channel, for example organic_search, paid_search, "
                       "social, direct_traffic, email, referral, display, or unknown when the channel was not tracked."),
            ],
            cleanups={"origin": "coalesce(origin, 'unknown')"},  # 60 leads have no origin recorded
        ),
        "closed_deals": Table(
            "olist_closed_deals_dataset.csv",
            "Leads that a sales representative converted into Olist sellers, with the profile captured "
            "during the sale (Dec 2017 to Nov 2018). Sales cycle in days is date_diff('day', first_contact_date, won_date). Profile "
            "fields other than business_segment, lead_type and business_type are mostly null.",
            [
                Column("mql_id", "VARCHAR", "Lead that was won.", primary_key=True,
                       reference=("marketing_qualified_leads", "mql_id")),
                Column("seller_id", "VARCHAR", "Seller account created for the won lead. Joins to the commerce "
                       "sellers and order_items tables; about 45% of these sellers made a sale there.",
                       reference=("sellers", "seller_id")),
                Column("sdr_id", "VARCHAR", "Sales development representative who qualified the lead."),
                Column("sr_id", "VARCHAR", "Sales representative who closed the deal."),
                Column("won_date", "TIMESTAMP", "When the deal was closed."),
                Column("business_segment", "VARCHAR", "Seller's business segment in English, for example "
                       "home_decor, health_beauty or car_accessories."),
                Column("lead_type", "VARCHAR", "Lead type, for example online_medium, online_big, industry, "
                       "offline or online_beginner."),
                Column("lead_behaviour_profile", "VARCHAR", "DISC behaviour profile: cat (steadiness), eagle "
                       "(dominance), wolf (conscientiousness), shark (influence), or a combination."),
                Column("has_company", "BOOLEAN", "Whether the lead has a registered company."),
                Column("has_gtin", "BOOLEAN", "Whether the lead's products have GTIN barcodes."),
                Column("average_stock", "VARCHAR", "Declared average stock range, for example 5-20 or 50-200."),
                Column("business_type", "VARCHAR", "reseller, manufacturer or other."),
                Column("declared_product_catalog_size", "DOUBLE", "Number of products the lead declared."),
                Column("declared_monthly_revenue", "DOUBLE", f"Monthly revenue the lead declared {BRL}. 0 usually "
                       "means not declared."),
            ],
        ),
    },
}

AGENTS = {
    "commerce": (
        "Olist Brazilian e-commerce marketplace, about 100k orders, mostly Jan 2017 to Aug 2018: orders and "
        "delivery timestamps, order items with prices and freight in BRL, payments, customer review scores "
        "and Portuguese review text, products and categories (Portuguese with English translations), "
        "customers, sellers and their Brazilian cities and states. Also Brazilian reference data: regions, "
        "states and municipalities with population and GDP, a calendar with holidays and sales events such as Black "
        "Friday, daily USD/BRL exchange rates and monthly inflation."
    ),
    "marketing": (
        "Olist seller acquisition funnel: about 8k marketing-qualified leads with "
        "signup date (Jun 2017 to May 2018), landing page and acquisition channel, and 842 closed deals with sales reps, won date "
        "(Dec 2017 to Nov 2018), business segment, lead type and declared revenue. Closed deals carry the seller_id the seller "
        "uses in the commerce data."
    ),
}


# ============================================================
# Download
# ============================================================
def kaggle_auth() -> tuple[str, str]:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"]
    path = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if not path.exists():
        raise RuntimeError(
            "Kaggle credentials not found. Set KAGGLE_USERNAME and KAGGLE_KEY in local/.env, create "
            f"{path}, or download the CSVs yourself and pass --source."
        )
    creds = json.loads(path.read_text())
    return creds["username"], creds["key"]


def download(target: Path) -> None:
    auth = kaggle_auth()
    target.mkdir(parents=True, exist_ok=True)
    for dataset, files in KAGGLE_DATASETS.items():
        if all((target / name).exists() for name in files):
            continue
        print(f"Downloading {dataset} from Kaggle...")
        with TemporaryDirectory() as temp_dir:
            archive = Path(temp_dir) / "dataset.zip"
            with requests.get(
                f"https://www.kaggle.com/api/v1/datasets/download/{dataset}", auth=auth, stream=True, timeout=60
            ) as response:
                response.raise_for_status()
                with open(archive, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            with zipfile.ZipFile(archive) as zf:
                # Extract only the expected files by name; ignore anything else in the archive.
                for name in files:
                    (target / name).write_bytes(zf.read(name))


# ============================================================
# Load
# ============================================================
def table_sql(table: Table, csv_path: Path) -> str:
    quoted_path = str(csv_path).replace("'", "''")  # SQL string literal: double any single quote
    src = f"read_csv('{quoted_path}', header=true, all_varchar=true)"
    if table.select:
        return f"WITH src AS (SELECT * FROM {src}) {table.select}"
    renames, cleanups = table.renames or {}, table.cleanups or {}

    def source(col: Column) -> str:
        return cleanups.get(col.name) or f'"{renames.get(col.name, col.name)}"'

    exprs = ", ".join(f'CAST({source(col)} AS {col.type}) AS "{col.name}"' for col in table.columns)
    return f"SELECT {exprs} FROM {src}"


def table_profile(
    conn: duckdb.DuckDBPyConnection, table: str, columns: list[str]
) -> tuple[int, dict[str, tuple[list[str], bool]]]:
    """Row count, and per column its five most frequent values (trimmed for long text) and whether it has nulls.

    Row and null counts come from one scan of the table; the examples need one grouped scan per column.
    """
    non_null_counts = ", ".join('count("' + column + '")' for column in columns)
    counts = conn.execute(f"SELECT count(*), {non_null_counts} FROM {fq(table)}").fetchone()
    row_count, non_null = counts[0], counts[1:]
    profile = {}
    for column, filled in zip(columns, non_null, strict=True):
        examples = conn.execute(f"""
            SELECT left(CAST("{column}" AS VARCHAR), 80) FROM {fq(table)}
            WHERE "{column}" IS NOT NULL GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 5
        """).fetchall()
        profile[column] = ([row[0] for row in examples], filled < row_count)
    return row_count, profile


def build(source: Path = RAW_DIR, *, with_embeddings: bool = False, reference_source: Path | None = None) -> None:
    install()
    source = source.resolve()
    if source == RAW_DIR.resolve():
        download(source)
    missing = [name for files in KAGGLE_DATASETS.values() for name in files if not (source / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing CSVs in {source}: {', '.join(missing)}")

    if reference_source is None:
        download_reference_data(REFERENCE_DIR)
        reference_source = REFERENCE_DIR
    reference_source = reference_source.resolve()
    missing = [name for name in REFERENCE_FILES if not (reference_source / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing reference CSVs in {reference_source}: {', '.join(missing)}")
    sources = {"olist": source, "reference": reference_source}

    embeddings = LocalEmbeddings() if with_embeddings else None
    with staged_database() as conn:
        for agent, tables in TABLES.items():
            entries, table_docs = [], []
            for name, table in tables.items():
                conn.execute(f"CREATE TABLE {fq(name)} AS {table_sql(table, sources[table.source] / table.csv)}")
                count, profile = table_profile(conn, name, [col.name for col in table.columns])
                print(f"  {agent}.{name}: {count:,} rows")
                for col in table.columns:
                    examples, nullable = profile[col.name]
                    entries.append(IndexEntry(name, table.description, col, examples, nullable))
                table_docs.append(TableDoc(name, table.description, count, table.columns))
            write_index(conn, agent, entries)
            write_table_index(conn, agent, table_docs, embeddings)
        write_agents(conn, AGENTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=RAW_DIR,
                        help=f"Directory holding the 11 Olist CSVs (default: {RAW_DIR}, downloaded if missing).")
    parser.add_argument("--reference-source", type=Path,
                        help=f"Directory holding the reference CSVs (default: {REFERENCE_DIR}, downloaded if missing).")
    parser.add_argument("--with-embeddings", action="store_true",
                        help="Embed each table for optional vector schema retrieval (--retrieval vector).")
    args = parser.parse_args()
    build(args.source, with_embeddings=args.with_embeddings, reference_source=args.reference_source)
