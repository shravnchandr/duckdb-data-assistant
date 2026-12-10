import html
import re
from typing import Any, Dict, List

# ===============POSTPROCESS ANSWER CHAT===============
_TRAILING_PUNCTUATION = ".,;:!?"


def html_link(url: str, text: str) -> str:
    """An <a> tag opening in a new tab, with the URL and text escaped and no access to the opener window."""
    return (
        f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
        f"{html.escape(text, quote=False)}</a>"
    )


def _split_trailing_punctuation(url: str) -> tuple[str, str]:
    """Separate sentence punctuation after a raw URL, such as the period in "see https://x.com."
    A closing parenthesis stays when it balances one inside the URL."""
    trailing = ""
    while url:
        last = url[-1]
        if last in _TRAILING_PUNCTUATION or (last == ")" and url.count("(") < url.count(")")):
            trailing = last + trailing
            url = url[:-1]
        else:
            break
    return url, trailing


def _link_replacer(match):
    """Convert one regex match into an <a> tag, leaving existing tags unchanged."""
    if match.group(1):  # an existing <a> tag
        return match.group(1)
    if match.group(2):  # a Markdown link [text](url)
        return html_link(match.group("md_url"), match.group("text"))
    if match.group("raw_url"):
        url, trailing = _split_trailing_punctuation(match.group("raw_url"))
        return html_link(url, url) + trailing
    return match.group(0)


# Link types in order of priority: existing <a> tags (left as they are), Markdown links [text](url), raw URLs.
_LINK_PATTERN = re.compile(
    r"(<a\s[^>]*>.*?</a>)"
    r"|"
    r"(\[(?P<text>.*?)\]\((?P<md_url>https?://[^\s)]+)\))"
    r"|"
    r'(?P<raw_url>https?://[^\s<>"]+)',
    re.IGNORECASE,
)


def post_process_link_in_answer(markdown: str) -> str:
    """Convert Markdown links and raw http(s) URLs to <a> tags, leaving existing <a> tags as they are."""
    return _LINK_PATTERN.sub(_link_replacer, markdown)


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


def _format_text(text: str) -> str:
    """Convert links, and __bold__ in the text between them, so bold never rewrites a URL."""
    out, position = [], 0
    for match in _LINK_PATTERN.finditer(text):
        out.append(_UNDERSCORE_BOLD.sub(r"**\1**", text[position : match.start()]))
        out.append(_link_replacer(match))
        position = match.end()
    out.append(_UNDERSCORE_BOLD.sub(r"**\1**", text[position:]))
    return "".join(out)


def _normalize_line(line: str) -> str:
    line = _normalize_list_marker(line)
    # Inline code spans are left exactly as written; links and bold are converted only outside them.
    parts = _INLINE_CODE.split(line)
    return "".join(part if i % 2 else _format_text(part) for i, part in enumerate(parts))


def post_process_answer(answer: str) -> str:
    """Normalize list markers, bold and links in the model's Markdown, leaving code blocks untouched."""
    processed_lines = []
    in_code_block = False
    for line in answer.split("\n"):
        if _FENCE_LINE.match(line):
            in_code_block = not in_code_block
            processed_lines.append(line)
        else:
            processed_lines.append(line if in_code_block else _normalize_line(line))
    return "\n".join(processed_lines)


# ===============POSTPROCESS ANSWER TABLE===============
# Regex definitions remain the same
# Only http(s) links become <a> tags, so a javascript: or data: URL in the data stays plain text.
markdown_link_regex = re.compile(r"^\s*\[(.*?)\]\((https?://[^\s)]+)\)\s*$", re.IGNORECASE)


def post_process_table(table_object: Dict) -> Dict:
    for row in table_object.get("data", []):
        for key, value in row.items():
            if isinstance(value, str) and (match := markdown_link_regex.fullmatch(value)):
                text, url = match.groups()
                row[key] = html_link(url, text)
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
    # Results hold floats, not DECIMAL values: the SQL agent converts those when fetching.
    if isinstance(value, float):
        return round(value, TABLE_DECIMAL_PLACES)
    return value


def postprocess_convert_sql_output_to_table(validation_data_list: List[List[Dict]]) -> Dict:
    """
    Converts a list of result lists (from multiple agents) into a specific
    table dictionary format with 'columns' and 'data' keys.

    Floats are rounded for display; the query results themselves are left unchanged.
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
