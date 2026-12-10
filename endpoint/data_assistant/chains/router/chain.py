"""
Docstring for projects.endpoint.data_assistant.chains.router.chain
"""

import json
from typing import Any

from endpoint.data_assistant.config import conversation_history_config, llm_service
from endpoint.data_assistant.prompts import ROUTER_PROMPT
from endpoint.data_assistant.schema import DataAssistantState
from endpoint.data_assistant.utility.history import history_for_prompt
from endpoint.data_assistant.utility.llm_output import extract_json_object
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
        history_for_prompt(
            global_state_obj.conversation_history,
            max_messages=conversation_history_config.get("max_messages", 6),
            max_table_rows=conversation_history_config.get("max_table_rows", 30),
        ),
        indent=2,
        ensure_ascii=False,
        default=str,
    )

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
        global_state_obj.agents_to_use = []
        # Say what happened instead of "no data": nothing was queried. Provider details stay in the log.
        global_state_obj.direct_answer_content = {
            "response": f"I couldn't answer because the language model call failed ({type(e).__name__}). "
            "Check the model configuration; the log has the details.",
            "table": {},
            "chart": {},
        }
        return global_state_obj

    try:
        data = extract_json_object(response_str)
    except ValueError:
        logger.warning(
            f"[RouterStep] parse_failure | fallback_to_user_query=True | response_preview={response_str[:300]}"
        )
        global_state_obj.revised_query = global_state_obj.user_query
        global_state_obj.direct_answer_content = None
        global_state_obj.agents_to_use = []
    else:
        _apply_router_decision(global_state_obj, data)

    logger.info(
        f"[RouterStep] end | "
        f"agents={global_state_obj.agents_to_use} | "
        f"direct_answer={bool(global_state_obj.direct_answer_content)}"
    )

    return global_state_obj


router_runnable: Runnable = RunnableLambda(func=router_step)


DIRECT_ANSWER_PATHS = ("general_chat", "history_chat")


def _normalize_agents(raw_agents: Any, available_agents: list[str]) -> tuple[list[str], list[str]]:
    """Split the router's agent list into known data agents and direct-answer paths.

    Names match case-insensitively and come back as registered. Drops non-strings, duplicates and names that are
    neither, preserving order.
    """
    registered = {agent.lower(): agent for agent in available_agents}
    data_agents: list[str] = []
    direct_paths: list[str] = []
    for agent in raw_agents if isinstance(raw_agents, list) else []:
        if not isinstance(agent, str):
            continue
        name = agent.strip().lower()
        if name in registered and registered[name] not in data_agents:
            data_agents.append(registered[name])
        elif name in DIRECT_ANSWER_PATHS and name not in direct_paths:
            direct_paths.append(name)
        elif name not in registered and name not in direct_paths:
            logger.warning(f"[RouterStep] unknown_agent_dropped | agent={agent!r} | available={available_agents}")
    return data_agents, direct_paths


def _as_direct_answer(raw: Any) -> dict[str, Any] | None:
    """Coerce the router's direct answer into {"response", "table", "chart"}, or None if it has no content."""
    if isinstance(raw, str):
        try:
            raw = extract_json_object(raw)
        except ValueError:
            raw = {"response": raw}
    if not isinstance(raw, dict) or not raw.get("response"):
        return None
    table = raw.get("table") if isinstance(raw.get("table"), dict) else {}
    if table:
        # Drop history-only fields such as total_rows and complete.
        table = {"columns": table.get("columns") or [], "data": table.get("data") or []}
    return {
        "response": raw["response"],
        "table": table,
        "chart": raw.get("chart") if isinstance(raw.get("chart"), dict) else {},
    }


def _apply_router_decision(state: DataAssistantState, data: dict[str, Any]) -> None:
    data_agents, direct_paths = _normalize_agents(data.get("agents_to_use"), state.available_agents)
    query = data.get("query_for_agents")
    state.revised_query = query if isinstance(query, str) and query.strip() else state.user_query
    language = data.get("user_language")
    state.user_language = language if isinstance(language, str) and language.strip() else None

    if data_agents:
        # Data agents take precedence: the model sometimes also fills direct_answer_content with empty fields.
        state.agents_to_use = data_agents
        state.direct_answer_content = None
    else:
        direct_answer = _as_direct_answer(data.get("direct_answer_content"))
        # Without a usable answer or agent, synthesis reports that no data could be retrieved.
        state.agents_to_use = direct_paths if direct_answer else []
        state.direct_answer_content = direct_answer

    logger.info(
        f"[RouterStep] decision | agents_to_use={state.agents_to_use} | "
        f"direct_answer={bool(state.direct_answer_content)} | "
        f"query_revised={state.revised_query != state.user_query}"
    )
