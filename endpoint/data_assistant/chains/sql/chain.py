"""
Docstring for projects.endpoint.data_assistant.chains.sql.chain
"""

from typing import Any, cast

from core.parrallel_engine import ParallelRunner
from endpoint.data_assistant.config import (
    schema_retrieval_config,
    sql_application_config,
    sql_catalog,
)
from endpoint.data_assistant.schema import DataAssistantState
from langchain_core.runnables import Runnable, RunnableLambda
from loguru import logger

from .sql_run import COMBINED_AGENT_SEPARATOR, run_sql_agent


def _table_cell(value: Any) -> str:
    if value is None:
        return "null"
    # Keep each row on one line and the column separators intact.
    return str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _rows_as_table(rows: list[dict[str, Any]]) -> str:
    """Rows as a Markdown table: column names once, then one line per row."""
    if not rows:
        return "(no rows)"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    lines += ["| " + " | ".join(_table_cell(row.get(col)) for col in columns) + " |" for row in rows]
    return "\n".join(lines)


def _format_rows_for_synthesis(
    rows: list[Any], max_rows: int, truncated: bool = False
) -> tuple[str, str]:
    """Returns (header note, rows table). Rows beyond max_rows are left out and the note says so."""
    rows = rows or []
    if truncated:
        note = f"more than {len(rows)} rows; the query was cut off after {len(rows)}"
    else:
        note = f"{len(rows)} rows"
    if len(rows) > max_rows:
        note += f", showing the first {max_rows}"
    return note, _rows_as_table(rows[:max_rows])


def _aggregate_result(
    global_state: DataAssistantState, parallel_results: list[dict[str, Any]], max_rows: int
):

    for res in parallel_results:
        agent_name = cast(str, res["agent_name"])

        error = res["error"]
        logger.info(
            f"[SQLAggregate] agent={agent_name} | " f"status={'failure' if error else 'success'}"
        )

        if error is None:
            global_state.sql_queries_map[agent_name] = cast(str, res["final_sql"])
            global_state.sql_results_map[agent_name] = res["result_data"]
            global_state.instructions_map[agent_name] = res["instruction"]

            row_note, rows_text = _format_rows_for_synthesis(
                res["result_data"], max_rows, truncated=bool(res.get("truncated"))
            )
            global_state.formatted_context += (
                f"=== DATA SOURCES: {agent_name.upper()} ({row_note}) === \n"
                f"Query plan that produced these rows:\n{res['instruction']}\n\n"
                f"Rows:\n{rows_text}\n\n"
            )

        else:
            # Errors are kept apart from rows, so a result column named "error" is never mistaken for one.
            global_state.sql_results_map[agent_name] = []
            global_state.sql_errors_map[agent_name] = error
            global_state.formatted_context += (
                f"=== DATA SOURCE: {agent_name.upper()} ===\nError: {error}\n\n"
            )

        # token
        token_usage = res["token_usage"]
        global_state.token_usage.sql_instruction_token_usage[agent_name] = token_usage[
            "sql_instruction_token_usage"
        ]
        global_state.token_usage.sql_gen_token_usage[agent_name] = token_usage[
            "sql_gen_token_usage"
        ]
        global_state.token_usage.sql_error_fix_token_usage[agent_name] = token_usage[
            "sql_error_token_usage"
        ]


def orchestrate_sql_processing(global_state: DataAssistantState) -> DataAssistantState:

    if global_state.direct_answer_content:
        logger.info("[SQLOrchestrator] skipped | reason=direct_answer_available")
        return global_state
    # All agents share one database, so a question that needs several datasets is answered by
    # a single agent that sees all their tables and can join across them.
    agent_groups = (
        [COMBINED_AGENT_SEPARATOR.join(global_state.agents_to_use)]
        if len(global_state.agents_to_use) > 1
        else global_state.agents_to_use
    )
    task_inputs = [
        {
            "agent_name": name,
            "revised_query": global_state.revised_query,
            "llm": global_state.llm,
            "catalog_name": sql_catalog["catalog_name"],
            "schema_name": sql_catalog["schema_name"],
            "max_sql_retries": sql_application_config["max_sql_retries"],
            "max_rows_fetched": sql_application_config.get("max_rows_fetched"),
            "schema_retrieval": schema_retrieval_config,
        }
        for name in agent_groups
    ]

    logger.info(
        f"[SQLOrchestrator] start | agents={global_state.agents_to_use} | "
        f"parallel_tasks={len(task_inputs)}"
    )
    parallel_results: list[dict] = ParallelRunner.run(
        worker_function=run_sql_agent, inputs=task_inputs
    )
    logger.info(f"[SQLOrchestrator] completed | agents={len(parallel_results)}")
    _aggregate_result(
        global_state,
        parallel_results,
        max_rows=sql_application_config.get("max_rows_for_synthesis", 100),
    )
    return global_state


orchestrate_sql_runnable: Runnable = RunnableLambda(func=orchestrate_sql_processing)
