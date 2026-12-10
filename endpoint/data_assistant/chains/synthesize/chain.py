"""
Docstring for projects.endpoint.data_assistant.chains.synthesize.chain
"""

import copy

from endpoint.data_assistant.chains.synthesize.util import (
    post_process_answer,
    post_process_chart,
    post_process_table,
    postprocess_convert_sql_output_to_table,
)
from endpoint.data_assistant.config import llm_service
from endpoint.data_assistant.prompts import (
    SYNTHESIZE_FINAL_ANSWER_PROMPT_TEMPLATE,
)
from endpoint.data_assistant.schema import DataAssistantState
from endpoint.data_assistant.utility.llm_output import extract_json_object
from langchain_core.runnables import Runnable, RunnableLambda
from loguru import logger


def synthesize_step(global_state: DataAssistantState) -> dict:

    logger.info(
        f"[Synthesize] start | "
        f"llm={global_state.llm} | "
        f"direct_answer={bool(global_state.direct_answer_content)} | "
        f"context_len={len(global_state.formatted_context or '')}"
    )

    llm = global_state.llm
    direct_answer = global_state.direct_answer_content
    context = global_state.formatted_context

    raw_response_json = {}
    is_direct_answer = False

    if direct_answer:
        logger.info("[Synthesize] using_direct_answer")
        raw_response_json = direct_answer
        is_direct_answer = True
    elif not context:
        logger.warning("[Synthesize] no_context_available")
        raw_response_json = {
            "response": "I could not retrieve data to answer your question.",
            "chart": {},
            "table": {},
        }
        is_direct_answer = True
    else:
        is_direct_answer = False
        try:

            response_str, usage_dict = llm_service.invoke(
                prompt=SYNTHESIZE_FINAL_ANSWER_PROMPT_TEMPLATE,
                stage_name="Running synthesize...",
                model_name=llm,
                user_query=global_state.user_query,
                revised_query=global_state.revised_query or global_state.user_query,
                # Fall back to inferring it from the question if the router did not name it.
                response_language=global_state.user_language or "the language of the user's question",
                agent_results=context,
            )
        except Exception as e:
            # Any failure lands here (auth, network, rate limit, context length), so don't guess the cause.
            logger.warning(f"[Synthesize] llm_call_failed | error={e!r}")
            response_str = "I couldn't write an answer because the language model call failed. The query results are shown below."
            global_state.token_usage.synthesize_token_usage = {}

            logger.warning(
                f"[Synthesize] llm_response | "
                f"response_len={len(response_str)} | "
                f"token_usage=None"
            )
            all_results_list = list(global_state.sql_results_map.values())
            table_data = {}
            try:
                table_data = postprocess_convert_sql_output_to_table(all_results_list)
            except Exception as e:
                logger.warning(f"[Synthesize] postprocess_convert_sql_output_to_table failed: {e}")

            try:
                final_table = post_process_table(table_data)
            except Exception as e:
                logger.warning(f"[Synthesize] post_process_table failed: {e}")
                final_table = table_data or {}

            global_state.final_response = response_str
            global_state.final_chart_data = {}
            global_state.final_table_data = final_table
            logger.warning(
                f"[Synthesize] completed | "
                f"response_len={len(response_str)} | "
                f"table_rows={len((final_table or {}).get('data') or [])} | "
                f"chart_present=False"
            )

            global_state_dict = global_state.model_dump()
            return global_state_dict

        logger.info(
            f"[Synthesize] llm_response | "
            f"response_len={len(response_str)} | "
            f"token_usage={usage_dict}"
        )

        global_state.token_usage.synthesize_token_usage = usage_dict

        try:
            raw_response_json = extract_json_object(response_str)
            logger.debug("[Synthesize] json_parse_success")
        except ValueError as e:
            logger.warning(f"[Synthesize] json_parse_failure | error={str(e)}")
            raw_response_json = {"response": response_str, "chart": {}}

    # Explicit nulls or wrong types from the model become empty values.
    response_text = raw_response_json.get("response")
    response_text = response_text if isinstance(response_text, str) else ""
    chart_data = raw_response_json.get("chart")
    chart_data = chart_data if isinstance(chart_data, dict) else {}

    all_results_list = list(global_state.sql_results_map.values())
    logger.debug(f"[Synthesize] post_processing | " f"sql_result_sets={len(all_results_list)}")

    table_data = {}
    final_response = ""
    final_table = {}
    final_chart = {}

    if is_direct_answer:
        # Copy, so post-processing doesn't modify the router's direct_answer_content in place.
        table = raw_response_json.get("table")
        table_data = copy.deepcopy(table) if isinstance(table, dict) else {}
        final_chart = chart_data
    else:
        try:
            table_data = postprocess_convert_sql_output_to_table(all_results_list)
        except Exception as e:
            logger.warning(f"[Synthesize] postprocess_convert_sql_output_to_table failed: {e}")
        try:
            final_chart = post_process_chart(chart_data)
        except Exception as e:
            logger.warning(f"[Synthesize] post_process_chart failed: {e}")
            final_chart = chart_data or {}
    try:
        final_response = post_process_answer(response_text)
    except Exception as e:
        logger.warning(f"[Synthesize] post_process_answer failed: {e}")
        final_response = response_text or ""  # fallback to raw text

    try:
        final_table = post_process_table(table_data)
    except Exception as e:
        logger.warning(f"[Synthesize] post_process_table failed: {e}")
        final_table = table_data or {}

    global_state.final_response = final_response
    global_state.final_table_data = final_table
    global_state.final_chart_data = final_chart
    logger.info(
        f"[Synthesize] completed | "
        f"response_len={len(final_response)} | "
        f"table_rows={len((final_table or {}).get('data') or [])} | "
        f"chart_present={bool(final_chart)}"
    )

    global_state_dict = global_state.model_dump()
    return global_state_dict


synthesize_step_runnable: Runnable = RunnableLambda(func=synthesize_step)
