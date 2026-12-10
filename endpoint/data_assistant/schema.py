"""
Docstring for projects.endpoint.data_assistant.schema
Contain the important schema interface for the endpoint, including
1. Chain interface input and output
2. ...
"""

from typing import Any, Literal, Protocol
from uuid import uuid4

from local.warehouse import agent_registry
from pydantic import BaseModel, Field


class TokenUsageStage(BaseModel):
    """
    This class will hold the token usage of each stage
    """

    router_step_token_usage: dict = Field(default_factory=dict)

    sql_instruction_token_usage: dict[str, dict] = Field(default_factory=dict)
    sql_gen_token_usage: dict[str, dict] = Field(default_factory=dict)
    sql_error_fix_token_usage: dict[str, list[dict]] = Field(default_factory=dict)

    synthesize_token_usage: dict = Field(default_factory=dict)


class DataAssistantState(BaseModel):
    ## initual input
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    conversation_id: str = Field(default_factory=lambda: str(uuid4()))

    user_query: str
    conversation_history: list[dict]
    available_agents: list[str] = Field(default_factory=lambda: list(agent_registry()))
    llm: str = Field(...)

    agents_to_use: list[str] = Field(default_factory=list)
    revised_query: str | None = Field(default=None)
    user_language: str | None = Field(default=None, description="Language of the user's question, from the router")
    direct_answer_content: dict[str, Any] | None = Field(default=None)

    sql_queries_map: dict[str, Any] = Field(default_factory=dict)
    sql_results_map: dict[str, Any] = Field(default_factory=dict)
    sql_errors_map: dict[str, str] = Field(default_factory=dict)
    instructions_map: dict[str, Any] = Field(default_factory=dict)
    formatted_context: str = Field(default="")

    final_response: str | None = Field(default=None)
    final_table_data: dict[str, Any] | None = Field(default=None)
    final_chart_data: dict[str, Any] | None = Field(default=None)

    # token count
    token_usage: TokenUsageStage = Field(default=TokenUsageStage())


class SQLAgentOutput(BaseModel):
    agent_name: str | None = Field(
        ...,
        description="Name of the agent that ran, one of the agents registered in the loaded database.",
    )
    instruction: str | None = Field(
        None, description="The instruction of the LLM before it generate the sql command"
    )
    final_sql: str | None = Field(None, description="The final sql command that the llm generat")
    result_data: list[Any] | None = Field(
        None, description="The result after executing the SQl command"
    )
    error: str | None = Field(
        None, description="The error during the LLm generation, or duing the sql execution"
    )
    status: Literal["success", "failure"] = Field("success")
    truncated: bool = Field(False, description="True when the query returned more rows than were fetched")
