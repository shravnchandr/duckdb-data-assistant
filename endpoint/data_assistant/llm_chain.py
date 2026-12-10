import json
from copy import deepcopy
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
        new_state = deepcopy(state)
        new_state.pop("token_usage", None)
        return json.dumps(new_state)

    def _build_usage_content(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return state.get("token_usage", {})
