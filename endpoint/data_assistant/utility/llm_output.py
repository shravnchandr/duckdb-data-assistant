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
        # Preamble or postamble around the object: decode from the first brace that parses.
        decoder = json.JSONDecoder()
        for start in (i for i, ch in enumerate(candidate) if ch == "{"):
            try:
                parsed, _ = decoder.raw_decode(candidate, start)
                break
            except json.JSONDecodeError:
                continue
        else:
            raise ValueError("No JSON object found in model output") from None

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}")
    return parsed


def extract_sql(text: str) -> str:
    """Return the SQL in `text`: the first fenced block if there is one, otherwise the whole text."""
    candidate = (text or "").strip()
    if match := _WRAPPING_FENCE.match(candidate) or _FIRST_FENCE.search(candidate):
        candidate = match.group("body")
    return candidate.strip()
