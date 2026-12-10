"""Rows reach the answer step as one compact table."""

from endpoint.data_assistant.chains.sql.chain import _format_rows_for_synthesis


def test_rows_are_a_table_with_the_header_once():
    note, table = _format_rows_for_synthesis([{"state": "SP", "orders": 41746}, {"state": "RJ", "orders": 12852}], 100)
    assert note == "2 rows"
    assert table == "| state | orders |\n| --- | --- |\n| SP | 41746 |\n| RJ | 12852 |"


def test_cells_stay_on_one_line_and_keep_separators_intact():
    _, table = _format_rows_for_synthesis([{"review": "Não recebi\no produto | ruim", "title": None}], 100)
    assert table.splitlines()[2] == "| Não recebi o produto \\| ruim | null |"


def test_columns_missing_from_some_rows():
    _, table = _format_rows_for_synthesis([{"a": 1}, {"a": 2, "b": 3}], 100)
    assert table.splitlines()[0] == "| a | b |"
    assert table.splitlines()[2] == "| 1 | null |"


def test_notes_for_shown_and_truncated_rows():
    rows = [{"x": i} for i in range(5)]
    assert _format_rows_for_synthesis(rows, 3)[0] == "5 rows, showing the first 3"
    assert _format_rows_for_synthesis(rows, 10, truncated=True)[0] == "more than 5 rows; the query was cut off after 5"
    assert _format_rows_for_synthesis([], 10) == ("0 rows", "(no rows)")
