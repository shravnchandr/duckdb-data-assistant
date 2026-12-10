"""Links in answers and tables are escaped, limited to http(s), and keep sentence punctuation outside."""

import pytest

from endpoint.data_assistant.chains.synthesize.util import post_process_answer, post_process_table

ATTRS = 'target="_blank" rel="noopener noreferrer"'


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("See https://example.com.", f'See <a href="https://example.com" {ATTRS}>https://example.com</a>.'),
        ("Is it https://example.com?", f'Is it <a href="https://example.com" {ATTRS}>https://example.com</a>?'),
        ("(https://example.com)", f'(<a href="https://example.com" {ATTRS}>https://example.com</a>)'),
        ("https://en.wikipedia.org/wiki/Foo_(bar)",
         f'<a href="https://en.wikipedia.org/wiki/Foo_(bar)" {ATTRS}>https://en.wikipedia.org/wiki/Foo_(bar)</a>'),
        ("[docs](https://x.com/a?b=1&c=2)", f'<a href="https://x.com/a?b=1&amp;c=2" {ATTRS}>docs</a>'),
    ],
)
def test_answer_links(text, expected):
    assert post_process_answer(text) == expected


def test_table_links_are_escaped_and_http_only():
    table = {"data": [
        {"link": "[<b>site</b>](https://ok.com)"},
        {"link": "[click](javascript:alert(1))"},
        {"link": "[data](data:text/html,hi)"},
    ]}
    rows = post_process_table(table)["data"]
    assert rows[0]["link"] == f'<a href="https://ok.com" {ATTRS}>&lt;b&gt;site&lt;/b&gt;</a>'
    assert rows[1]["link"] == "[click](javascript:alert(1))"
    assert rows[2]["link"] == "[data](data:text/html,hi)"


@pytest.mark.parametrize(
    "text",
    ["```\ncurl https://example.com\n```", "Run `curl https://example.com` first.", "~~~\nsee https://x.com\n~~~"],
)
def test_urls_in_code_stay_as_written(text):
    assert post_process_answer(text) == text


def test_bold_conversion_never_rewrites_a_url():
    assert post_process_answer("See https://x.com/__init__/ and __bold__") == (
        f'See <a href="https://x.com/__init__/" {ATTRS}>https://x.com/__init__/</a> and **bold**'
    )
