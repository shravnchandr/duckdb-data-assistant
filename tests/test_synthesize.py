"""Answer step: parsing model output, null fields, charts and failures (audit #8, #11, #15)."""

import json

import pytest

from endpoint.data_assistant.chains.synthesize.chain import synthesize_step
from endpoint.data_assistant.chains.synthesize.util import post_process_chart
from endpoint.data_assistant.schema import DataAssistantState

ROWS = [{"month": "2017-01", "revenue": 127482.37}]


def data_state(**fields):
    return DataAssistantState(
        user_query="q", conversation_history=[], llm="m", user_language="English",
        sql_results_map={"commerce": ROWS}, formatted_context="=== DATA ===", **fields,
    )


def test_parses_uppercase_fenced_json_and_nulls(fake_llm):
    fake_llm('```JSON\n{"response": "Revenue was R$ 127,482.", "chart": null}\n```')
    result = synthesize_step(data_state())
    assert result["final_response"] == "Revenue was R$ 127,482."
    assert result["final_chart_data"] == {}
    assert result["final_table_data"]["data"] == ROWS


def test_unparseable_answer_is_shown_as_text(fake_llm):
    fake_llm("Revenue was R$ 127,482.")
    result = synthesize_step(data_state())
    assert result["final_response"] == "Revenue was R$ 127,482."


def test_model_failure_says_so_and_still_returns_the_table(fake_llm):
    fake_llm(RuntimeError("401 invalid api key"))
    result = synthesize_step(data_state())
    assert "language model call failed" in result["final_response"]
    assert "long" not in result["final_response"]
    assert result["final_table_data"]["data"] == ROWS


def test_direct_answer_with_null_table_and_chart():
    state = DataAssistantState(user_query="hi", conversation_history=[], llm="m",
                               direct_answer_content={"response": "Hello!", "table": None, "chart": None})
    result = synthesize_step(state)
    assert result["final_response"] == "Hello!"
    assert result["final_table_data"] == {}
    assert result["final_chart_data"] == {}


def test_direct_answer_table_is_not_modified_in_place():
    table = {"columns": ["link"], "data": [{"link": "[site](https://example.com)"}]}
    answer = {"response": "See table", "table": table, "chart": {}}
    state = DataAssistantState(user_query="q", conversation_history=[], llm="m", direct_answer_content=answer)
    result = synthesize_step(state)
    assert result["final_table_data"]["data"][0]["link"].startswith("<a href=")
    assert table["data"][0]["link"] == "[site](https://example.com)"


def series(**overrides):
    return {"x-axis": ["2017-01", "2017-02"], "y-axis": [1, 2], "label": "Revenue (R$)", **overrides}


def test_line_chart_becomes_a_plotly_scatter_with_lines():
    chart = post_process_chart({"type": "line", "title_chart": "T", "data": [series()]})
    assert chart["data"] == [{"x": ["2017-01", "2017-02"], "y": [1, 2], "name": "Revenue (R$)",
                              "type": "scatter", "mode": "lines"}]
    assert chart["layout"]["title"] == "T"


def test_bar_chart_keeps_bar_type():
    assert post_process_chart({"type": "bar", "data": [series()]})["data"][0]["type"] == "bar"


def test_single_series_object_is_accepted():
    chart = post_process_chart({"type": "bar", "data": series()})
    assert len(chart["data"]) == 1


@pytest.mark.parametrize(
    "chart",
    [
        {},
        None,
        {"type": "bar", "data": []},
        {"type": "bar", "data": "oops"},
        {"type": "bar", "data": [{"x-axis": [], "y-axis": []}]},
        {"type": "bar", "data": [series(**{"y-axis": None})]},
    ],
)
def test_nothing_to_plot_returns_an_empty_chart(chart):
    assert post_process_chart(chart) == {}


def test_history_answer_passes_a_plotly_chart_through():
    plotly_chart = {"layout": {"title": "Pedidos por estado"}, "data": [{"x": ["SP"], "y": [1], "name": "Pedidos", "type": "bar"}]}
    answer = {"response": "Traduzido", "table": {}, "chart": plotly_chart}
    state = DataAssistantState(user_query="q", conversation_history=[], llm="m", direct_answer_content=answer)
    assert synthesize_step(state)["final_chart_data"] == plotly_chart
