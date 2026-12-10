"""SQL execution, repair and error reporting (audit #2 and #9)."""

from endpoint.data_assistant.chains.sql.chain import _aggregate_result
from endpoint.data_assistant.chains.sql.sql_run import SQLRepairManager
from endpoint.data_assistant.chains.synthesize.util import postprocess_convert_sql_output_to_table
from endpoint.data_assistant.schema import DataAssistantState

GOOD_SQL = "SELECT order_id, price FROM orders ORDER BY order_id"


def run(cursor, sql, max_retries, context=None):
    return SQLRepairManager(sql, cursor, "commerce", "test-model", max_retries, context).execute()


def test_success_returns_rows_and_no_error(duckdb_cursor, fake_llm):
    llm = fake_llm()
    rows, sql, error = run(duckdb_cursor, GOOD_SQL, max_retries=2)
    assert rows == [{"order_id": 1, "price": 10.5}, {"order_id": 2, "price": 20.0}]
    assert (sql, error) == (GOOD_SQL, None)
    assert llm.calls == []


def test_no_retries_reports_the_actual_error(duckdb_cursor, fake_llm):
    fake_llm()
    rows, _, error = run(duckdb_cursor, "SELECT missing FROM orders", max_retries=0)
    assert rows == []
    assert error is not None and "missing" in error


def test_reports_the_last_error_with_the_last_sql(duckdb_cursor, fake_llm):
    fake_llm("SELECT second_bad FROM orders", "```sql\nSELECT third_bad FROM orders\n```")
    rows, sql, error = run(duckdb_cursor, "SELECT first_bad FROM orders", max_retries=2)
    assert rows == []
    assert sql == "SELECT third_bad FROM orders"
    assert "third_bad" in error


def test_repair_gets_question_schema_and_plan_and_recovers(duckdb_cursor, fake_llm):
    llm = fake_llm(f"```sql\n{GOOD_SQL}\n```")
    context = {"question": "Q", "schema_context": "S", "query_plan": "P"}
    rows, sql, error = run(duckdb_cursor, "SELECT nope FROM orders", max_retries=2, context=context)
    assert error is None and sql == GOOD_SQL and len(rows) == 2
    call = llm.calls[0]
    assert (call["question"], call["schema_context"], call["query_plan"]) == ("Q", "S", "P")
    assert "nope" in call["error_message"]


def test_failed_repair_call_stops_retrying_and_keeps_the_sql_error(duckdb_cursor, fake_llm):
    fake_llm(RuntimeError("model unavailable"))
    rows, sql, error = run(duckdb_cursor, "SELECT nope FROM orders", max_retries=2)
    assert rows == [] and sql == "SELECT nope FROM orders"
    assert "nope" in error and "model unavailable" in error


def _agent_result(agent, rows, error=None):
    usage = {"sql_instruction_token_usage": {}, "sql_gen_token_usage": {}, "sql_error_token_usage": []}
    return {"agent_name": agent, "error": error, "final_sql": "SELECT 1", "result_data": rows,
            "instruction": "plan", "token_usage": usage}


def test_a_column_named_error_is_a_normal_result():
    state = DataAssistantState(user_query="q", conversation_history=[], llm="m")
    rows = [{"metric": "rmse", "error": 0.25}]
    _aggregate_result(state, [_agent_result("commerce", rows)], max_rows=100)

    assert state.sql_results_map["commerce"] == rows
    assert state.sql_errors_map == {}
    assert postprocess_convert_sql_output_to_table([rows])["data"] == rows


def test_failures_go_to_the_errors_map_not_the_rows():
    state = DataAssistantState(user_query="q", conversation_history=[], llm="m")
    _aggregate_result(state, [_agent_result("commerce", [], error="Binder Error")], max_rows=100)

    assert state.sql_results_map["commerce"] == []
    assert state.sql_errors_map == {"commerce": "Binder Error"}
    assert "Error: Binder Error" in state.formatted_context
    assert postprocess_convert_sql_output_to_table([[]]) == {"columns": [], "data": []}


# ----- Row cap -----

def test_fetches_at_most_max_rows_and_flags_truncation(duckdb_cursor, fake_llm):
    fake_llm()
    manager = SQLRepairManager(GOOD_SQL, duckdb_cursor, "commerce", "m", max_retries=0, max_rows=1)
    rows, _, error = manager.execute()
    assert rows == [{"order_id": 1, "price": 10.5}] and error is None
    assert manager.truncated is True


def test_result_that_fits_is_not_truncated(duckdb_cursor, fake_llm):
    fake_llm()
    manager = SQLRepairManager(GOOD_SQL, duckdb_cursor, "commerce", "m", max_retries=0, max_rows=2)
    rows, _, _ = manager.execute()
    assert len(rows) == 2 and manager.truncated is False


def test_truncation_is_reported_to_the_answer_step():
    state = DataAssistantState(user_query="q", conversation_history=[], llm="m")
    result = _agent_result("commerce", [{"x": i} for i in range(3)])
    result["truncated"] = True
    _aggregate_result(state, [result], max_rows=2)
    assert "more than 3 rows; the query was cut off after 3, showing the first 2" in state.formatted_context


def test_decimal_results_become_numbers(duckdb_cursor, fake_llm):
    """DuckDB returns DECIMAL for count(*) * 100.0; it used to reach the response as the string '200.0'."""
    fake_llm()
    rows, _, error = run(duckdb_cursor, "SELECT count(*) * 100.0 AS pct, sum(price) * 1.5 AS amount FROM orders", max_retries=0)
    assert error is None
    assert rows == [{"pct": 200.0, "amount": 45.75}]
    assert all(type(v) is float for v in rows[0].values())


def test_infinite_and_nan_results_become_null(duckdb_cursor, fake_llm):
    """json.dumps writes inf and NaN as Infinity and NaN, which strict JSON parsers reject."""
    fake_llm()
    sql = "SELECT count(*) * 1.0 / 0 AS ratio, 'nan'::DOUBLE AS missing, 1.5 AS fine FROM orders"
    rows, _, error = run(duckdb_cursor, sql, max_retries=0)
    assert error is None
    assert rows == [{"ratio": None, "missing": None, "fine": 1.5}]


def test_repeated_column_names_keep_every_value(duckdb_cursor, fake_llm):
    fake_llm()
    sql = "SELECT 1 AS seller_id, 2 AS seller_id, 3 AS seller_id_2, 4 AS seller_id FROM orders LIMIT 1"
    rows, _, error = run(duckdb_cursor, sql, max_retries=0)
    assert error is None
    assert rows == [{"seller_id": 1, "seller_id_3": 2, "seller_id_2": 3, "seller_id_4": 4}]
