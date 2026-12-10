from collections import defaultdict
from typing import Any, Callable, Dict, List, Union


def aggregate_token_usage(
    worker_outputs: Union[List[Dict[str, Any]], Dict[str, Any]], initial_usage: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Aggregates token usage details from a list of worker outputs or a single output.

    Args:
        worker_outputs: A single worker output dict or a list of them.
        initial_usage: The usage dictionary to be updated.

    Returns:
        The updated usage dictionary with aggregated totals and details.
    """
    # If a single dict is passed, wrap it in a list to standardize the logic
    outputs_to_process = (
        worker_outputs if isinstance(worker_outputs, list) else [{"usage": worker_outputs}]
    )

    aggregated_usage = initial_usage.copy()
    aggregated_usage["prompt_tokens_details"] = defaultdict(
        int, aggregated_usage.get("prompt_tokens_details", {})
    )
    aggregated_usage["completion_tokens_details"] = defaultdict(
        int, aggregated_usage.get("completion_tokens_details", {})
    )

    for output in outputs_to_process:
        usage = output.get("usage", output)
        aggregated_usage["prompt_tokens"] = aggregated_usage.get("prompt_tokens", 0) + usage.get(
            "prompt_tokens", 0
        )
        aggregated_usage["completion_tokens"] = aggregated_usage.get(
            "completion_tokens", 0
        ) + usage.get("completion_tokens", 0)
        for step, count in usage.get("prompt_tokens_details", {}).items():
            aggregated_usage["prompt_tokens_details"][step] += count
        for step, count in usage.get("completion_tokens_details", {}).items():
            aggregated_usage["completion_tokens_details"][step] += count

    aggregated_usage["total_tokens"] = aggregated_usage.get(
        "prompt_tokens", 0
    ) + aggregated_usage.get("completion_tokens", 0)
    aggregated_usage["prompt_tokens_details"] = dict(aggregated_usage["prompt_tokens_details"])
    aggregated_usage["completion_tokens_details"] = dict(
        aggregated_usage["completion_tokens_details"]
    )
    return aggregated_usage
