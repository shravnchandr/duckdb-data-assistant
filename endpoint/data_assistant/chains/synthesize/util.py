import json
import re
from decimal import Decimal
from typing import Any, Dict, List, Union

# ===============POSTPROCESS SQL QUERY===============
def to_list_of_str(value: Union[str, List[str]]) -> List[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if v and str(v).strip()]
    elif isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    raise ValueError(f"Expected str or list[str], got: {type(value)}")


# ===============POSTPROCESS ANSWER CHAT===============
def _link_replacer(match):
    """
    This helper function is called for every match found by a regex.
    It converts a specific match object into the appropriate HTML <a> tag.
    """
    # If group 1 matched, it's an existing <a> tag. Return it unchanged.
    if match.group(1):
        return match.group(1)

    # If group 2 matched, it's a markdown link. Convert it to HTML.
    elif match.group(2):
        text = match.group("text")
        url = match.group("md_url")
        return f'<a href="{url}" target="_blank">{text}</a>'

    # If the 'raw_url' group matched, it's a standalone URL. Convert it to HTML.
    elif match.group("raw_url"):
        url = match.group("raw_url")
        return f'<a href="{url}" target="_blank">{url}</a>'

    # Fallback for any other case (should not happen with this regex)
    else:
        return match.group(0)


def post_process_link_in_answer(markdown: str) -> str:
    """
    Converts both markdown-style links and raw URLs in a string to HTML <a> tags,
    ensuring they open in a new tab. It intelligently ignores URLs that are
    already part of an existing <a> tag.

    Args:
        markdown (str): The input string with markdown, raw links, and/or HTML.

    Returns:
        str: The processed string with all links converted to HTML.
    """
    # This pattern finds different link types in order of priority:
    # 1. Existing <a> tags (which we will ignore and leave as is).
    # 2. Markdown links like [text](url).
    # 3. Raw http/https URLs that are not part of the above.
    pattern = re.compile(
        r"(<a\s[^>]*>.*?</a>)"  # Group 1: Existing <a> tags to ignore
        r"|"
        r"(\[(?P<text>.*?)\]\((?P<md_url>https?://[^\s)]+)\))"  # Group 2 & named groups: Markdown links
        r"|"
        r'(?P<raw_url>https?://[^\s<>"]+)',  # Named group: Raw URLs
        re.IGNORECASE,
    )

    return pattern.sub(_link_replacer, markdown)


# A list marker glued to its text: "*item", "-item" or "1.Item". The text must start with a letter, so bold
# (**x**), rules (---), negative numbers (-12.5) and decimals (3.5) are left alone.
_GLUED_STAR_BULLET = re.compile(r"^\*(?=[^\W\d_])")
_GLUED_DASH_BULLET = re.compile(r"^-(?=[^\W\d_])")
_GLUED_NUMBERED_ITEM = re.compile(r"^(\d+\.)(?=[^\W\d_])")
# __bold__ as a whole word; identifiers such as product__id_name__test are not bold.
_UNDERSCORE_BOLD = re.compile(r"(?<![\w`])__(?=\S)(.+?)(?<=\S)__(?![\w`])")
_INLINE_CODE = re.compile(r"(`[^`\n]*`)")
_FENCE_LINE = re.compile(r"^\s*(```|~~~)")


def _normalize_list_marker(line: str) -> str:
    indent = line[: len(line) - len(line.lstrip(" "))]
    stripped = line.strip()

    if stripped.startswith("•"):
        return f"{indent}* {stripped[1:].lstrip()}"
    # A single leading * with no closing * is a bullet; *text* is italics.
    if _GLUED_STAR_BULLET.match(stripped) and stripped.count("*") == 1:
        return f"{indent}* {stripped[1:]}"
    if _GLUED_DASH_BULLET.match(stripped):
        return f"{indent}- {stripped[1:]}"
    if match := _GLUED_NUMBERED_ITEM.match(stripped):
        return f"{indent}{match.group(1)} {stripped[match.end():]}"
    return line


def _normalize_line(line: str) -> str:
    line = _normalize_list_marker(line)
    # Convert __bold__ outside inline code spans.
    parts = _INLINE_CODE.split(line)
    return "".join(
        part if i % 2 else _UNDERSCORE_BOLD.sub(r"**\1**", part) for i, part in enumerate(parts)
    )


def post_process_answer(answer: str) -> str:
    """Normalize list markers and bold in the model's Markdown, leaving code blocks untouched."""
    processed_lines = []
    in_code_block = False
    for line in post_process_link_in_answer(markdown=answer).split("\n"):
        if _FENCE_LINE.match(line):
            in_code_block = not in_code_block
            processed_lines.append(line)
        else:
            processed_lines.append(line if in_code_block else _normalize_line(line))
    return "\n".join(processed_lines)


# ===============POSTPROCESS ANSWER TABLE===============
# Regex definitions remain the same
markdown_link_regex = re.compile(r"^\s*\[(.*?)\]\((.*?)\)\s*$")


def post_process_table(table_object: Dict) -> Dict:
    for row in table_object.get("data", []):
        for key, value in row.items():
            if isinstance(value, str) and (match := markdown_link_regex.fullmatch(value)):
                text, url = match.groups()
                row[key] = f'<a href="{url}" target="_blank">{text}</a>'
    return table_object


def standardize_and_combine_sql_result(all_result_lists: List[List[Dict]]) -> Dict:
    """
    Combines N lists of data, unifying columns and filling missing data with None.
    """
    # 1. Get all unique column names (superset) across ALL lists
    all_columns_set: dict[str, None] = {}
    for data_list in all_result_lists:
        if data_list and len(data_list) > 0:
            # Assume first record has representative keys
            all_columns_set.update(dict.fromkeys(data_list[0].keys()))

    # Keep the order the queries returned, first source first
    all_columns = list(all_columns_set)

    # 2. Define a function to standardize individual records
    def standardize_record(record, target_columns):
        """Creates a new record with all target columns, filling missing with None."""
        return {col: record.get(col) for col in target_columns}

    # 3. Standardize and combine all data
    combined_data = []
    for data_list in all_result_lists:
        # Map every record in this list to the superset of columns
        standardized_subset = [standardize_record(r, all_columns) for r in data_list]
        combined_data.extend(standardized_subset)

    # 4. Return in the desired format
    return {"columns": all_columns, "data": combined_data}


TABLE_DECIMAL_PLACES = 2


def _round_for_display(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, TABLE_DECIMAL_PLACES)
    if isinstance(value, Decimal):
        return round(value, TABLE_DECIMAL_PLACES)
    return value


def postprocess_convert_sql_output_to_table(validation_data_list: List[List[Dict]]) -> Dict:
    """
    Converts a list of result lists (from multiple agents) into a specific
    table dictionary format with 'columns' and 'data' keys.

    Decimal numbers are rounded for display; the query results themselves are left unchanged.
    """
    validation_data_list = [
        [{k: _round_for_display(v) for k, v in row.items()} if isinstance(row, dict) else row for row in result]
        if isinstance(result, list)
        else result
        for result in validation_data_list
    ]
    valid_data_lists = []

    # 1. Skip empty results; failed agents have no rows (their errors are in sql_errors_map)
    for result in validation_data_list:
        if isinstance(result, list) and result:
            valid_data_lists.append(result)

    # 2. Case: No valid data found
    if not valid_data_lists:
        return {"columns": [], "data": []}

    # 3. Case: Exactly one valid data source
    elif len(valid_data_lists) == 1:
        single_list = valid_data_lists[0]
        # Safety check for empty list inside
        if not single_list:
            return {"columns": [], "data": []}

        columns = list(single_list[0].keys())
        return {"columns": columns, "data": single_list}

    # 4. Case: Multiple data sources -> Combine them
    else:
        return standardize_and_combine_sql_result(valid_data_lists)


# ===============VALIDATE REFERENCE RETRIVE TABLES FOR RESPONSE===============
def postprocess_streaming_retrive_information(raw_retrieved_info: dict):
    list_retrieved_info = raw_retrieved_info.get("retrieved_info")
    if not list_retrieved_info:
        return []

    return [
        f"{info['metadata'].get('database_name')}.{info['metadata'].get('table_name')}.{info['metadata'].get('column_name')}"
        for info in list_retrieved_info
        if info.get("metadata")
    ]


# ===============POSTPROCESS ANSWER CHART===============
# Plotly.js has no "line" trace type; a line chart is a scatter trace drawn with lines.
_PLOTLY_TRACE_STYLE = {"line": {"type": "scatter", "mode": "lines"}, "bar": {"type": "bar"}}


def post_process_chart(chart: Dict) -> Dict:
    """Convert the model's chart into Plotly {"layout", "data"}, or {} when there is nothing to plot."""
    if not isinstance(chart, dict):
        return {}
    series_list = chart.get("data")
    if isinstance(series_list, dict):  # a single series returned as an object instead of a list
        series_list = [series_list]
    if not isinstance(series_list, list):
        return {}

    style = _PLOTLY_TRACE_STYLE.get(str(chart.get("type", "")).lower(), {"type": chart.get("type")})
    data_traces: List[Dict[str, Any]] = []
    for series in series_list:
        if not isinstance(series, dict):
            continue
        x, y = series.get("x-axis"), series.get("y-axis")
        if not isinstance(x, list) or not isinstance(y, list) or not x or not y:
            continue
        data_traces.append({"x": x, "y": y, "name": series.get("label"), **style})

    if not data_traces:
        return {}
    layout = {
        "title": chart.get("title_chart", ""),
        "xaxis": {"title": chart.get("xAxisLabel", "")},
        "yaxis": {"title": chart.get("yAxisLabel", "")},
    }
    return {"layout": layout, "data": data_traces}
