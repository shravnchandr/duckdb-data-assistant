"""post_process_answer normalizes list markers and bold without corrupting other Markdown (audit #1)."""

import pytest

from endpoint.data_assistant.chains.synthesize.util import post_process_answer


@pytest.mark.parametrize(
    "text",
    [
        "**Total revenue:** R$ 13,591,644",
        "*Note: excludes canceled*",
        "---",
        "-12.5% drop",
        "3.5 stars average",
        "2018.08 data",
        "product__id_name__test",
        "use `__x__` here",
        "AL (-8.7 days)",
        "* already a bullet",
        "- already a bullet",
        "1. already numbered",
    ],
)
def test_leaves_valid_markdown_unchanged(text):
    assert post_process_answer(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("•item", "* item"),
        ("• item", "* item"),
        ("*item", "* item"),
        ("-item", "- item"),
        ("1.Item", "1. Item"),
        ("  -nested", "  - nested"),
        ("__bold__ text", "**bold** text"),
        ("-item with __bold__", "- item with **bold**"),
        ("-avaliação", "- avaliação"),
    ],
)
def test_normalizes_glued_markers_and_underscore_bold(text, expected):
    assert post_process_answer(text) == expected


def test_leaves_fenced_code_untouched():
    text = "Query:\n```sql\n-x\n__y__\n```\n-after"
    assert post_process_answer(text) == "Query:\n```sql\n-x\n__y__\n```\n- after"
