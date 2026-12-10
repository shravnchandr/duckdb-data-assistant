"""The CLI keeps answers' tables and charts in its history, within a bound."""

from local.run import HISTORY_MESSAGES_KEPT, add_turn


def test_answer_keeps_its_table_and_chart():
    content = {"final_response": "SP leads.", "final_table_data": {"columns": ["s"], "data": [{"s": "SP"}]},
               "final_chart_data": {"layout": {}, "data": [{"x": ["SP"], "y": [1]}]}}
    history = add_turn([], "Orders by state", content)
    assert history[0] == {"role": "user", "content": "Orders by state"}
    assert history[1]["table"] == content["final_table_data"] and history[1]["chart"] == content["final_chart_data"]


def test_empty_table_and_chart_are_left_out():
    history = add_turn([], "Hi", {"final_response": "Hello!", "final_table_data": {}, "final_chart_data": {}})
    assert history[1] == {"role": "assistant", "content": "Hello!"}


def test_history_is_bounded():
    history = []
    for i in range(HISTORY_MESSAGES_KEPT):
        history = add_turn(history, f"q{i}", {"final_response": f"a{i}"})
    assert len(history) == HISTORY_MESSAGES_KEPT
    assert history[-1]["content"] == f"a{HISTORY_MESSAGES_KEPT - 1}"
