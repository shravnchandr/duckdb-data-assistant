"""
Docstring for projects.endpoint.data_assistant.chains.core_chain
"""

import json
from typing import Any

from core.base_chain import RAGChain
from endpoint.data_assistant.schema import DataAssistantState
from langchain_core.messages import BaseMessage
from loguru import logger


class DataAssistantChain(RAGChain):
    def _parse_request(self, request: list[BaseMessage] | dict[str, Any]) -> dict:
        logger.info(f"[ParseRequest] start | " f"input_type={type(request).__name__}")

        if isinstance(request, list):
            messages = request
            logger.debug("[ParseRequest] input_format=list")
        elif isinstance(request, dict):
            messages = request.get("messages")
            logger.debug("[ParseRequest] input_format=dict")
        else:
            logger.error(f"[ParseRequest] invalid_input_type | type={type(request)}")
            raise TypeError(f"Input must be a list or a dict, but received {type(request)}")

        if not messages:
            logger.error("[ParseRequest] empty_messages")
            raise ValueError("Input must contain a 'messages' key with a non-empty list.")

        logger.info(f"[ParseRequest] messages_received | count={len(messages)}")

        current_message = messages[-1]
        # history_messages = messages[:-1] if len(messages) > 1 else []

        # logger.debug(
        #     f"[ParseRequest] history_size={len(history_messages)}"
        # )

        # --- Extract content ---
        current_content = (
            current_message.content
            if isinstance(current_message, BaseMessage)
            else current_message.get("content")
        )

        content_type = type(current_content).__name__
        logger.debug(f"[ParseRequest] current_content_type={content_type}")

        schema_json_str = ""

        if isinstance(current_content, str):
            schema_json_str = current_content

        elif isinstance(current_content, list):
            if len(current_content) != 1:
                logger.error(
                    f"[ParseRequest] invalid_content_list_len | len={len(current_content)}"
                )
                raise ValueError(
                    "The content of the message should be 1, and the endpoint only receives a single text message."
                )
            first_part = current_content[0]
            if not isinstance(first_part, dict):
                raise ValueError("A list message content must contain one {'type': 'text', 'text': ...} part.")
            schema_json_str = first_part.get("text", "")

        else:
            logger.error(f"[ParseRequest] unsupported_content_type | type={type(current_content)}")
            raise ValueError(
                f"The content of the message should be list or str, encountered: {current_content}"
            )

        if not schema_json_str:
            logger.error("[ParseRequest] empty_schema_json")
            raise ValueError("Could not find a valid text part in the latest message.")

        # --- Parse JSON ---
        try:
            data_dict = json.loads(schema_json_str)
            logger.debug("[ParseRequest] json_parse_success")
        except json.JSONDecodeError:
            logger.error("[ParseRequest] json_parse_failure")
            raise ValueError("The last message content is not a valid JSON string.")
        if not isinstance(data_dict, dict):
            raise ValueError("The last message content must be a JSON object.")

        # --- Extract required fields ---
        try:
            user_query = data_dict["user_query"]
            llm = data_dict["llm"]
            session_id = data_dict.get("session_id")
            conversation_id = data_dict.get("conversation_id")
            # An explicit null means no history.
            conversation_history = data_dict.get("conversation_history") or []
            if not isinstance(conversation_history, list):
                raise ValueError("conversation_history must be a list of messages.")

            logger.info(
                f"[ParseRequest] parsed_fields | "
                f"llm={llm} | "
                f"session_id_present={bool(session_id)} | "
                f"conversation_id_present={bool(conversation_id)} | "
                f"conversation_history_len={len(conversation_history)}"
            )

        except KeyError as e:
            logger.error(
                f"[ParseRequest] missing_required_field | "
                f"missing={str(e)} | "
                f"available_keys={list(data_dict.keys())}"
            )
            raise ValueError("The content json schema must have user_query and llm.")

        global_state = DataAssistantState(
            user_query=user_query,
            conversation_history=conversation_history,
            llm=llm,
        )

        if session_id:
            global_state.session_id = session_id
        if conversation_id:
            global_state.conversation_id = conversation_id

        logger.info(
            f"[ParseRequest] completed | "
            f"user_query_len={len(user_query)} | "
            f"history_len={len(conversation_history)}"
        )

        return global_state.model_dump()
