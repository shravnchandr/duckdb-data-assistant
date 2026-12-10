"""Edge cases: agent name matching, empty index filters, instrumenting once, table profiling, lateness columns."""

import duckdb

import endpoint.data_assistant.chains.sql.sql_run as sql_run
import local.seed_db as seed_db
import local.warehouse as warehouse
from endpoint.data_assistant.utility.vector_util import format_schema_from_documents
from local.seed_db import TABLES, table_profile, table_sql


def test_sql_agent_matches_registered_names_case_insensitively(monkeypatch, fake_llm, duckdb_cursor):
    monkeypatch.setattr(sql_run, "agent_registry", lambda: {"Commerce": ("commerce_schema", "Orders")})
    collections = []
    monkeypatch.setattr(sql_run, "retrieve_schema_context", lambda **kw: collections.append(kw["agents"]) or "schema")
    monkeypatch.setattr(sql_run, "get_db_cursor", lambda: (type("C", (), {"close": lambda self: None})(), duckdb_cursor))
    fake_llm("plan", "SELECT count(*) AS n FROM orders")
    result = sql_run.run_sql_agent({"agent_name": "commerce", "revised_query": "q", "llm": "m", "catalog_name": "c",
                                    "schema_name": "s", "max_sql_retries": 0})
    assert result["error"] is None and result["result_data"] == [{"n": 2}]
    assert result["agent_name"] == "Commerce"
    assert collections == [{"Commerce": "commerce_schema"}]


def test_empty_filter_list_matches_nothing(monkeypatch):
    conn = duckdb.connect()
    conn.execute("CREATE TABLE idx (table_name VARCHAR, ordinal INTEGER, column_name VARCHAR)")
    conn.execute("INSERT INTO idx VALUES ('orders', 0, 'order_id')")
    monkeypatch.setattr(warehouse, "_database", lambda: conn)
    result = warehouse.LocalVectorIndex("idx").similarity_search(columns=["table_name", "column_name"], filters={"table_name": []})
    assert result["result"]["row_count"] == 0


def test_load_pipeline_instruments_once(monkeypatch):
    import endpoint.data_assistant.chains.sql.chain as sql_chain
    import local.run as cli
    from endpoint.data_assistant.config import llm_service

    for obj, name in [(llm_service, "invoke"), (sql_chain, "run_sql_agent"), (sql_run, "retrieve_schema_context"),
                      (cli, "_instrumented")]:
        monkeypatch.setattr(obj, name, getattr(obj, name))
    monkeypatch.setattr(cli, "_instrumented", False)
    cli.load_pipeline()
    wrapped = (llm_service.invoke, sql_chain.run_sql_agent, sql_run.retrieve_schema_context)
    cli.load_pipeline()
    assert (llm_service.invoke, sql_chain.run_sql_agent, sql_run.retrieve_schema_context) == wrapped


def test_table_profile_counts_rows_nulls_and_examples(monkeypatch):
    monkeypatch.setattr(seed_db, "fq", lambda table: table)
    conn = duckdb.connect()
    conn.execute("CREATE TABLE t AS SELECT * FROM (VALUES ('a', 1), ('a', NULL), ('b', 2)) v(code, n)")
    count, profile = table_profile(conn, "t", ["code", "n"])
    assert count == 3
    assert profile == {"code": (["a", "b"], False), "n": (["1", "2"], True)}


def test_schema_text_marks_nullable_columns():
    doc = lambda col, nullable: ["Table: T\nColumn: d", "db", "db.s.t", col, "INTEGER", False, nullable, [], False, None, None]
    text = format_schema_from_documents([doc("a", False), doc("b", True)])
    assert "- a (INTEGER): d" in text and "- b (INTEGER, can be null): d" in text


def test_days_late_and_is_late_are_derived_from_the_promised_day(tmp_path):
    columns = ["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at",
               "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"]
    rows = [
        ["late", "c", "delivered", "2018-01-01 10:00:00", "", "", "2018-01-12 09:00:00", "2018-01-10 00:00:00"],
        ["same_day", "c", "delivered", "2018-01-01 10:00:00", "", "", "2018-01-10 18:00:00", "2018-01-10 00:00:00"],
        ["early", "c", "delivered", "2018-01-01 10:00:00", "", "", "2018-01-05 09:00:00", "2018-01-10 00:00:00"],
        ["open", "c", "shipped", "2018-01-01 10:00:00", "", "", "", "2018-01-10 00:00:00"],
    ]
    csv = tmp_path / "orders.csv"
    csv.write_text("\n".join(",".join(r) for r in [columns, *rows]) + "\n")
    result = duckdb.connect().execute(
        f"SELECT order_id, days_late, is_late FROM ({table_sql(TABLES['commerce']['orders'], csv)})"
    ).fetchall()
    assert result == [("late", 2, True), ("same_day", 0, False), ("early", -5, False), ("open", None, None)]
