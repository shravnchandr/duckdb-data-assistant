"""Base chain module for RAG workflows."""

import abc
import json
from typing import Any, Dict, List, Union

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda


# Renamed from BaseFlow to RAGChain
class RAGChain(abc.ABC):
    """
    The blueprint for all our workflows. It handles the standard
    input and output formatting, so subclasses only need to define
    their unique core logic.
    """

    def __init__(self):
        # The full chain is built using our template methods
        self.full_chain = self._build_full_chain()

    # This input parsing logic is SHARED by all subclasses
    def _parse_request(self, request: Union[List[BaseMessage], Dict[str, Any]]) -> Dict[str, Any]:
        # ... (code is identical to your BaseFlow implementation)
        if isinstance(request, list):
            messages = request
        elif isinstance(request, dict):
            messages = request.get("messages", [])
        else:
            raise TypeError(f"Input must be a list or a dict, but received {type(request)}")
        if not messages:
            raise ValueError("Input must contain a 'messages' key with a non-empty list.")
        last_message = messages[-1]
        content = (
            last_message.content
            if isinstance(last_message, BaseMessage)
            else last_message.get("content", "")
        )

        schema_json_string = ""
        if isinstance(content, str):
            schema_json_string = content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    schema_json_string = part.get("text", "")
                    break

        if not schema_json_string or not isinstance(schema_json_string, str):
            raise ValueError("Could not find a valid text part in the last message.")
        try:
            return json.loads(schema_json_string)
        except json.JSONDecodeError as exc:
            raise ValueError("The last message content is not a valid JSON string.") from exc

    # This output formatting logic is also SHARED
    def _format_final_output(self, state: Dict[str, Any]) -> Dict[str, Any]:
        final_content = self._build_response_content(state)
        usage_dict = self._build_usage_content(state)
        # We'll omit the usage report for this simple example
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": final_content,
                    }
                }
            ],
            "usage": usage_dict,
        }

    # The full chain assembly is also SHARED
    def _build_full_chain(self) -> Runnable:
        return (
            RunnableLambda(self._parse_request)
            | self._build_core_chain()
            | RunnableLambda(self._format_final_output)
        )

    def get_full_chain(self) -> Runnable:
        """Public method to access the full chain."""
        return self.full_chain

    # --- Methods that MUST be implemented by subclasses ---
    @abc.abstractmethod
    def _build_core_chain(self) -> Runnable:
        """The unique logic for this specific workflow."""
        pass

    @abc.abstractmethod
    def _build_response_content(self, state: Dict[str, Any]) -> str:
        """The unique way to format the final content string."""
        pass

    @abc.abstractmethod
    def _build_usage_content(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """The unique way to format the final content string."""
        pass
