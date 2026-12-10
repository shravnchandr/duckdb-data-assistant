"""Prepare conversation history for the router prompt.

Clients send the conversation so far. Assistant turns may carry the `table` and `chart` the client received
(`final_table_data` and `final_chart_data`), so follow-ups such as "sort that" or "translate the chart" can work
on them. To keep the prompt small, only recent messages are kept, and only the latest answer keeps its table and
chart, with the table cut to a few rows and marked as complete or not.
"""

from typing import Any


def history_for_prompt(history: Any, max_messages: int = 6, max_table_rows: int = 30) -> list[dict[str, Any]]:
    """Return the last `max_messages` well-formed messages, with data attached only to the latest answer."""
    messages = [m for m in (history if isinstance(history, list) else []) if _is_message(m)][-max_messages:]
    latest_answer = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)

    prepared = []
    for i, message in enumerate(messages):
        entry: dict[str, Any] = {"role": message["role"], "content": message.get("content") or ""}
        if i == latest_answer:
            if table := _trimmed_table(message.get("table"), max_table_rows):
                entry["table"] = table
            if isinstance(message.get("chart"), dict) and message["chart"]:
                entry["chart"] = message["chart"]
        prepared.append(entry)
    return prepared


def _is_message(message: Any) -> bool:
    return isinstance(message, dict) and message.get("role") in ("user", "assistant")


def _trimmed_table(table: Any, max_rows: int) -> dict[str, Any] | None:
    """The first max_rows rows, with the total row count and whether every row is included."""
    if not isinstance(table, dict):
        return None
    rows = [row for row in (table.get("data") or []) if isinstance(row, dict)]
    if not rows:
        return None
    columns = table.get("columns") or list(dict.fromkeys(key for row in rows for key in row))
    return {
        "columns": columns,
        "data": rows[:max_rows],
        "total_rows": len(rows),
        "complete": len(rows) <= max_rows,
    }
