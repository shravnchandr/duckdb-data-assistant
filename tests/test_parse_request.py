"""Endpoint request parsing (audit #14)."""

import json

import pytest

from endpoint.data_assistant.llm_chain import DataAssistant


def request(content):
    return {"messages": [{"role": "user", "content": content}]}


def parse(payload):
    return DataAssistant()._parse_request(request(json.dumps(payload)))


def test_parses_a_valid_request():
    state = parse({"user_query": "q", "llm": "m", "conversation_history": [{"role": "user", "content": "x"}]})
    assert state["user_query"] == "q" and len(state["conversation_history"]) == 1


def test_null_history_means_no_history():
    assert parse({"user_query": "q", "llm": "m", "conversation_history": None})["conversation_history"] == []


@pytest.mark.parametrize("payload", [["not", "an", "object"], "just text", 3])
def test_non_object_json_is_a_value_error(payload):
    with pytest.raises(ValueError):
        parse(payload)


def test_history_must_be_a_list():
    with pytest.raises(ValueError):
        parse({"user_query": "q", "llm": "m", "conversation_history": "earlier chat"})


def test_list_content_must_hold_a_text_part():
    with pytest.raises(ValueError):
        DataAssistant()._parse_request(request(["not a dict"]))
