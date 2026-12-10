"""
Docstring for projects.endpoint.data_assistant.chains.router.chain
"""

import json
from typing import Any

from endpoint.data_assistant.config import llm_service
from endpoint.data_assistant.prompts import ROUTER_PROMPT
from endpoint.data_assistant.schema import DataAssistantState
from langchain_core.runnables import Runnable, RunnableLambda
from loguru import logger

from .agent_description import get_agent_descriptions


def router_step(global_state: dict[str, Any]) -> DataAssistantState:
    logger.info(f"[RouterStep] start | keys={list(global_state.keys())}")

    global_state_obj = DataAssistantState.model_validate(global_state)

    logger.info(
        f"[RouterStep] context | "
        f"model={global_state_obj.llm} | "
        f"available_agents={global_state_obj.available_agents} | "
        f"query_len={len(global_state_obj.user_query or '')} | "
        f"history_len={len(global_state_obj.conversation_history or [])}"
    )

    agent_descriptions = get_agent_descriptions(global_state_obj.available_agents)

    history_json_str = json.dumps(
        global_state_obj.conversation_history,
        indent=4,
        ensure_ascii=False,
    )

    # prompt = ROUTER_PROMPT.format(
    #     input=global_state_obj.user_query,
    #     agent_descriptions=agent_descriptions,
    #     chat_history=history_json_str,
    # )

    # logger.debug(
    #     f"[RouterStep] prompt_stats | "
    #     f"prompt_len={len(prompt)} | "
    #     f"agent_desc_len={len(agent_descriptions)}"
    # )

    try:
        response_str, usage = llm_service.invoke(
            prompt=ROUTER_PROMPT,
            stage_name="Router Step",
            model_name=global_state_obj.llm,
            input=global_state_obj.user_query,
            agent_descriptions=agent_descriptions,
            chat_history=history_json_str,
        )

        logger.info(
            f"[RouterStep] llm_response | "
            f"response_len={len(response_str)} | "
            f"token_usage={usage}"
        )

        global_state_obj.token_usage.router_step_token_usage = usage

    except Exception as e:
        logger.exception("[RouterStep] LLM invocation failed")
        global_state_obj.revised_query = global_state_obj.user_query
        global_state_obj.direct_answer_content = None
        global_state_obj.agents_to_use = []
        return global_state_obj

    try:
        # Models often wrap the JSON in ```json fences; strip them as synthesize does.
        clean_response = response_str.replace("```json", "").replace("```", "").strip()
        data = json.loads(clean_response)

        global_state_obj.agents_to_use = data.get("agents_to_use") or []
        global_state_obj.revised_query = data.get("query_for_agents") or global_state_obj.user_query
        global_state_obj.user_language = data.get("user_language") or None
        raw_direct_answer_content = data.get("direct_answer_content", None)
        if isinstance(raw_direct_answer_content, str):
            raw_direct_answer_content = json.loads(raw_direct_answer_content)

        # The LLM sometimes fills direct_answer_content with empty fields
        # ({"response": null, "table": {}, "chart": {}}) on the agent path. A non-empty
        # dict is truthy, which would skip the SQL agents, so data agents take precedence.
        data_agents = [
            agent
            for agent in global_state_obj.agents_to_use
            if agent.lower() in global_state_obj.available_agents
        ]
        if data_agents and raw_direct_answer_content:
            logger.warning(
                f"[RouterStep] ignoring_direct_answer | agents={data_agents} | "
                f"direct_answer_content={raw_direct_answer_content}"
            )
            raw_direct_answer_content = None

        global_state_obj.direct_answer_content = raw_direct_answer_content

        logger.info(
            f"[RouterStep] decision | "
            f"agents_to_use={global_state_obj.agents_to_use} | "
            f"direct_answer={bool(global_state_obj.direct_answer_content)} | "
            f"query_revised={global_state_obj.revised_query != global_state_obj.user_query}"
        )

    except (json.JSONDecodeError, ValueError):
        logger.warning(
            f"[RouterStep] parse_failure | "
            f"fallback_to_user_query=True | "
            f"response_preview={response_str[:300]}"
        )
        global_state_obj.revised_query = global_state_obj.user_query
        global_state_obj.direct_answer_content = None
        global_state_obj.agents_to_use = []

    logger.info(
        f"[RouterStep] end | "
        f"agents={global_state_obj.agents_to_use} | "
        f"direct_answer={bool(global_state_obj.direct_answer_content)}"
    )

    return global_state_obj


router_runnable: Runnable = RunnableLambda(func=router_step)
