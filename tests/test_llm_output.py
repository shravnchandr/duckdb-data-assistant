"""JSON and SQL extraction from model output (audit #11)."""

import pytest

from endpoint.data_assistant.utility.llm_output import extract_json_object, extract_sql


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        '```JSON\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Here is the result:\n{"a": 1}\nHope this helps.',
        'Sure! ```json\n{"a": 1}\n```',
    ],
)
def test_extracts_object_from_common_wrappings(text):
    assert extract_json_object(text) == {"a": 1}


def test_keeps_fenced_code_inside_a_string_value():
    text = '```json\n{"response": "Run:\\n```sql\\nSELECT 1\\n```"}\n```'
    assert extract_json_object(text) == {"response": "Run:\n```sql\nSELECT 1\n```"}


@pytest.mark.parametrize("text", ["[1, 2]", '"just a string"', "no json here", "", "{broken"])
def test_rejects_anything_but_an_object(text):
    with pytest.raises(ValueError):
        extract_json_object(text)


@pytest.mark.parametrize(
    "text",
    [
        "SELECT 1",
        "```sql\nSELECT 1\n```",
        "```SQL\nSELECT 1\n```",
        "```duckdb\nSELECT 1\n```",
        "Here is the corrected query:\n```sql\nSELECT 1\n```\nThis joins the right table.",
    ],
)
def test_extracts_sql(text):
    assert extract_sql(text) == "SELECT 1"


def test_fenced_object_wins_over_braces_in_a_preamble():
    assert extract_json_object('Using {"hint": 1}:\n```json\n{"response": "ok"}\n```') == {"response": "ok"}


def test_non_json_fence_falls_back_to_the_unfenced_object():
    assert extract_json_object('```sql\nSELECT 1\n```\nAnswer: {"a": 2}') == {"a": 2}
