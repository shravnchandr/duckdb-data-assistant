"""History sent to the router: recent messages, with data only on the latest answer."""

from endpoint.data_assistant.utility.history import history_for_prompt

TABLE = {"columns": ["state", "orders"], "data": [{"state": s, "orders": n} for s, n in [("SP", 41746), ("RJ", 12852), ("MG", 11635)]]}
CHART = {"layout": {"title": "Orders by state"}, "data": [{"x": ["SP", "RJ", "MG"], "y": [41746, 12852, 11635], "name": "Orders", "type": "bar"}]}


def turn(question, answer, table=None, chart=None):
    reply = {"role": "assistant", "content": answer}
    if table:
        reply["table"] = table
    if chart:
        reply["chart"] = chart
    return [{"role": "user", "content": question}, reply]


def test_keeps_only_the_last_messages():
    history = turn("q1", "a1") + turn("q2", "a2") + turn("q3", "a3")
    assert [m["content"] for m in history_for_prompt(history, max_messages=4)] == ["q2", "a2", "q3", "a3"]


def test_only_the_latest_answer_keeps_its_table_and_chart():
    history = turn("q1", "a1", TABLE, CHART) + turn("q2", "a2", TABLE, CHART)
    prepared = history_for_prompt(history)
    assert "table" not in prepared[1] and "chart" not in prepared[1]
    assert prepared[3]["table"]["total_rows"] == 3 and prepared[3]["chart"] == CHART


def test_large_tables_are_cut_and_marked_incomplete():
    big = {"columns": ["n"], "data": [{"n": i} for i in range(100)]}
    table = history_for_prompt(turn("q", "a", big), max_table_rows=30)[1]["table"]
    assert len(table["data"]) == 30
    assert (table["total_rows"], table["complete"]) == (100, False)


def test_small_tables_are_complete():
    table = history_for_prompt(turn("q", "a", TABLE))[1]["table"]
    assert table == {**TABLE, "total_rows": 3, "complete": True}


def test_columns_are_inferred_when_missing():
    table = history_for_prompt(turn("q", "a", {"data": [{"a": 1}, {"a": 2, "b": 3}]}))[1]["table"]
    assert table["columns"] == ["a", "b"]


def test_text_only_history_still_works():
    assert history_for_prompt(turn("q", "a")) == turn("q", "a")


def test_malformed_input_is_skipped():
    history = [None, "text", {"role": "system", "content": "x"}, {"content": "no role"}, *turn("q", "a", {"data": []}, {})]
    assert history_for_prompt(history) == turn("q", "a")
    assert history_for_prompt(None) == [] and history_for_prompt("not a list") == []
