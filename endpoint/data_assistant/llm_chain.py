import json
from typing import Any, Dict

from endpoint.data_assistant.chains import (
    DataAssistantChain,
    orchestrate_sql_runnable,
    router_runnable,
    synthesize_step_runnable,
)
from langchain_core.runnables import Runnable


class DataAssistant(DataAssistantChain):
    def _build_core_chain(self) -> Runnable:
        return router_runnable | orchestrate_sql_runnable | synthesize_step_runnable

    def _build_response_content(self, state: Dict[str, Any]) -> str:
        # A shallow filtered copy: deep-copying every result row only to drop one key was wasted work.
        return json.dumps({key: value for key, value in state.items() if key != "token_usage"})

    def _build_usage_content(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return state.get("token_usage", {})
