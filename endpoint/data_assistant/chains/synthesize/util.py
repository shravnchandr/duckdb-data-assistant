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


def post_process_answer(answer: str) -> str:
    # Post process link in answer
    processed_link_in_answer = post_process_link_in_answer(markdown=answer)
    underscore_bold_pattern = re.compile(r"__(.*?)__")
    # Post process bold text in answer
    processed_text = underscore_bold_pattern.sub(r"**\1**", processed_link_in_answer)
    # Post process lines and bullet point in answer

    lines = processed_text.split("\n")
    processed_lines = []
    numbered_list_pattern = re.compile(r"(\d+\.)([^\s].*)")
    for line in lines:
        # Use strip() to ignore leading whitespace when checking the pattern
        stripped_line = line.strip()

        if stripped_line.startswith("•"):
            # Find original indentation
            leading_spaces = len(line) - len(line.lstrip(" "))
            # Get content after the bullet, stripping any extra space
            content = stripped_line[1:].lstrip()
            # Reconstruct the line with a standard Markdown bullet
            line = " " * leading_spaces + "* " + content

        elif stripped_line.startswith("*") and not stripped_line.startswith("* "):
            leading_spaces = len(line) - len(line.lstrip(" "))
            line = " " * leading_spaces + "* " + stripped_line[1:]
        elif stripped_line.startswith("-") and not stripped_line.startswith("- "):
            leading_spaces = len(line) - len(line.lstrip(" "))
            line = " " * leading_spaces + "- " + stripped_line[1:]
        else:
            match = numbered_list_pattern.match(stripped_line)
            if match:
                leading_spaces = len(line) - len(line.lstrip(" "))
                # group(1) is the number part (e.g., "1."), group(2) is the text
                number_part = match.group(1)
                content_part = match.group(2)
                line = f"{' ' * leading_spaces}{number_part} {content_part}"

        processed_lines.append(line)

    # Join the lines back into a single string
    processed_text = "\n".join(processed_lines)

    return processed_text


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


def is_sql_error_result(data_list: List[Any]) -> bool:
    """Checks if the list represents a SQL execution error."""
    # Check if the list is non-empty and the first dictionary contains the 'error' key
    # Also handle cases where data_list might be a string (some error handlers return strings)
    if not data_list:
        return False
    if isinstance(data_list, list) and len(data_list) > 0 and isinstance(data_list[0], dict):
        return "error" in data_list[0]
    return False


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

    # 1. Filter out errors and empty results
    for result in validation_data_list:
        # Check if it is a list, not empty, and NOT an error
        if isinstance(result, list) and result and not is_sql_error_result(result):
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
def post_process_chart(chart: Dict) -> Dict:
    if not chart or not chart.get("data"):
        return {}

    layout = {
        "title": chart.get("title_chart", ""),
        "xaxis": {"title": chart.get("xAxisLabel", "")},
        "yaxis": {"title": chart.get("yAxisLabel", "")},
    }
    chart_type = chart.get("type")
    data_traces: List[Dict[str, Any]] = []
    chart_data_series = chart.get("data", {})
    for series_data in chart_data_series:
        if isinstance(series_data, dict):
            trace = {
                "x": series_data.get("x-axis"),
                "y": series_data.get("y-axis"),
                "name": series_data.get("label"),
                "type": chart_type,
            }
            data_traces.append(trace)
    return {"layout": layout, "data": data_traces}
