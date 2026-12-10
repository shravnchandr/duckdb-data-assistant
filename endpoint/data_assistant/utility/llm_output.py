"""Extract JSON objects and SQL from model responses.

Models wrap output in Markdown fences of any case (```json, ```JSON, ```sql, ```duckdb) and sometimes add a
sentence before or after it. These helpers find the payload without touching fenced code that appears inside a
JSON string value.
"""

import json
import re
from typing import Any

# A whole response wrapped in one fence: optional language tag, body, closing fence.
_WRAPPING_FENCE = re.compile(r"^\s*```[A-Za-z0-9_-]*[ \t]*\n(?P<body>.*?)\n?```\s*$", re.DOTALL)
# The first fenced block anywhere in the text.
_FIRST_FENCE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\n(?P<body>.*?)```", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first JSON object in `text`.

    Raises ValueError when there is no JSON object, including when the JSON is a list or a scalar.
    """
    if not isinstance(text, str):
        raise ValueError(f"Expected model output as text, got {type(text).__name__}")
    candidate = text.strip()
    if match := _WRAPPING_FENCE.match(candidate):
        candidate = match.group("body").strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        parsed = _first_object_in_fence(candidate)
        if parsed is None:
            parsed = _first_object_in_text(candidate)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}")
    return parsed


def _first_object_in_fence(text: str) -> dict[str, Any] | None:
    """The first fenced block that holds a JSON object. A fence marks the payload, so it wins over braces in a
    preamble such as 'Using {"hint": 1}:'."""
    for match in _FIRST_FENCE.finditer(text):
        try:
            parsed = json.loads(match.group("body"))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _first_object_in_text(text: str) -> Any:
    """Decode from the first "{" that starts valid JSON, for an unfenced object with text around it."""
    decoder = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            return decoder.raw_decode(text, start)[0]
        except json.JSONDecodeError:
            continue
    raise ValueError("No JSON object found in model output")


def extract_sql(text: str) -> str:
    """Return the SQL in `text`: the first fenced block if there is one, otherwise the whole text."""
    candidate = (text or "").strip()
    if match := _WRAPPING_FENCE.match(candidate) or _FIRST_FENCE.search(candidate):
        candidate = match.group("body")
    return candidate.strip()
