"""
Docstring for projects.endpoint.data_assistant.chains.sql.chain
"""

import traceback
from typing import Any, cast

import sqlparse
from endpoint.data_assistant.config import llm_service
from endpoint.data_assistant.prompts import (
    SCHEMA_UNDERSTANDING_PROMPT,
    SQL_FIX_PROMPT_TEMPLATE,
    SQL_GEN_PROMPT,
)
from endpoint.data_assistant.schema import SQLAgentOutput
from endpoint.data_assistant.utility.sql_util import get_db_cursor
from endpoint.data_assistant.utility.vector_util import (
    retrieve_schemas_str,
)
from local.warehouse import agent_registry

COMBINED_AGENT_SEPARATOR = "+"
from loguru import logger
from tenacity import (
    Future,
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
)


def _clean_sql(sql: str) -> str:
    """Standardizes SQL string formatting. This is a hardcoded piece of code btw, change later"""
    cleaned = sql.replace("```sql", "").replace("```", "").strip()
    return cleaned


class SQLRepairManager:
    """
    Manage the lifecycle of SQL execution and self-correction
    """

    def __init__(
        self,
        initial_sql: str,
        cursor: Any,
        agent_name: str,
        llm: str,
        max_retries: int = 3,
        repair_context: dict[str, str] | None = None,
    ):
        self.current_sql = initial_sql
        # Question, schema and plan, so a repair keeps the query's meaning instead of guessing columns.
        self.repair_context = repair_context or {}
        self.cursor = cursor
        self.agent_name = agent_name
        self.max_retries = max_retries
        self.llm = llm
        self.last_error: str | None = None

        self.token_usage: dict = {"sql_error_token_usage": []}

        self.execute = retry(
            stop=stop_after_attempt(max_retries + 1),
            retry=retry_if_exception_type(Exception),
            before_sleep=self._attempt_fix_logic,
            retry_error_callback=self._return_failure_response,
            reraise=True,
        )(self._execute_main)

    def _execute_main(self) -> tuple[list, str]:
        logger.debug(
            f"[SQLExecute] agent={self.agent_name} | " f"sql_preview={self.current_sql[:200]}"
        )
        try:
            self.cursor.execute(operation=self.current_sql)

            if self.cursor.description:
                columns = [desc[0] for desc in self.cursor.description]
                rows = self.cursor.fetchall()
                rows = [dict(zip(columns, row)) for row in rows]

                logger.info(f"[SQLExecute] success | agent={self.agent_name} | rows={len(rows)}")
            else:
                rows = []
        except Exception as e:
            logger.error(f"[SQLExecute] failure | agent={self.agent_name} | error={str(e)}")
            raise e
        return rows, self.current_sql

    def _attempt_fix_logic(self, retry_state: RetryCallState) -> None:
        """This runs AFTER a failure but BEFORE the next attempt. This is where we ask the LLM to fix the sql

        Args:
            retry_state (RetryCallState): retry call state
        """

        exception = cast(Future, retry_state.outcome).exception()
        self.last_error = str(exception)
        attempt_num = retry_state.attempt_number
        logger.warning(
            f"[SQLRepair] agent={self.agent_name} | "
            f"attempt={attempt_num}/{self.max_retries + 1} | "
            f"error={self.last_error}"
        )

        logger.info(f"[SQLRepair] invoking LLM fix | agent={self.agent_name} | llm={self.llm}")

        fix_response_sql_str, usage_fix = llm_service.invoke(
            prompt=SQL_FIX_PROMPT_TEMPLATE,
            stage_name=f"SQL fix prompt for agent {self.agent_name} (Attempt: {attempt_num}/{self.max_retries + 1})",
            model_name=self.llm,
            invalid_sql=self.current_sql,
            error_message=self.last_error,
            question=self.repair_context.get("question", ""),
            schema_context=self.repair_context.get("schema_context", ""),
            query_plan=self.repair_context.get("query_plan", ""),
        )
        if usage_fix is not None:
            self.token_usage.setdefault("sql_error_token_usage", []).append(usage_fix)

        fix_response_sql_str = cast(str, fix_response_sql_str)
        self.current_sql = _clean_sql(fix_response_sql_str)
        pretty_sql = sqlparse.format(self.current_sql, reindent=True, keyword_case="upper")
        logger.debug(
            f"[SQLRepair] new_sql_generated | agent={self.agent_name} | "
            f"sql_preview={pretty_sql}"
        )

    def _return_failure_response(self, retry_state: RetryCallState) -> tuple[list[dict], str]:
        """
        Called when retries are exhausted. Returns the standard error format.
        """
        logger.error(
            f"[SQLRepair] exhausted_retries | agent={self.agent_name} | "
            f"last_error={self.last_error}"
        )
        return [{"error": self.last_error}], self.current_sql


def _execute_sql_with_retry(
    cursor,
    initial_sql: str,
    max_retries: int,
    agent_name: str,
    llm: str,
    repair_context: dict[str, str] | None = None,
) -> tuple[list, str, dict]:
    """
    Wrapper to maintain backward compatibility with your existing function signature.
    Returns rows, final_sql, and token_usage collected during fix attempts.
    """
    manager = SQLRepairManager(initial_sql, cursor, agent_name, llm, max_retries, repair_context)
    rows, final_sql = manager.execute()
    return rows, final_sql, manager.token_usage


def run_sql_agent(inputs: dict[str, Any]) -> dict[str, Any]:

    agent_name: str = inputs["agent_name"]
    revised_query: str = inputs["revised_query"]
    llm: str = inputs["llm"]
    catalog_name: str = inputs["catalog_name"]
    schema_name: str = inputs["schema_name"]
    max_sql_retries: int = inputs["max_sql_retries"]
    schema_retrieval: dict = inputs.get("schema_retrieval") or {}

    total_token_usage: dict = {
        "sql_instruction_token_usage": {},
        "sql_gen_token_usage": {},
        "sql_error_token_usage": [],
    }
    logger.info(
        f"[SQLAgent] start | agent={agent_name} | llm={llm} | " f"max_retries={max_sql_retries}"
    )

    agent_name = agent_name.lower()
    registry = agent_registry()
    # A combined name such as "commerce+marketing" plans one query over every listed agent's tables.
    unknown = [name for name in agent_name.split(COMBINED_AGENT_SEPARATOR) if name not in registry]
    if unknown:
        raise ValueError(
            f"No collection mapping found for agent: {unknown}. Available agent names: {list(registry)}"
        )
    collections = [registry[name][0] for name in agent_name.split(COMBINED_AGENT_SEPARATOR)]

    connection, cursor = get_db_cursor()
    instruction_text: str | None = None
    raw_sql: str | None = None
    final_sql: str | None = None
    result_data: list | None = None

    try:
        logger.debug(
            f"[SQLAgent] schema_retrieval | agent={agent_name} | "
            f"catalog={catalog_name} | schema={schema_name}"
        )
        schema_str = "\n".join(
            retrieve_schemas_str(
                catalog_name=catalog_name,
                schema_name=schema_name,
                collection_name=collection,
                query=revised_query,
                retrieval=schema_retrieval,
            )
            for collection in collections
        )
        instruction_text, usage_instruction = llm_service.invoke(
            prompt=SCHEMA_UNDERSTANDING_PROMPT,
            stage_name=f"Running instruction text: {agent_name=}",
            model_name=llm,
            input=revised_query,
            schema_context=schema_str,
        )
        instruction_text = cast(str, instruction_text)
        total_token_usage["sql_instruction_token_usage"] = usage_instruction or {}

        logger.info(f"[SQLAgent] instruction_generation | agent={agent_name}")

        logger.debug(
            f"[SQLAgent] instruction_preview | agent={agent_name} | "
            f"text={instruction_text[:200]}"
        )

        instruction_text = cast(str, instruction_text)
        logger.debug(f"[{agent_name=}]: Here is the instruction text: {instruction_text[:100]}... ")

        sql_str, usage_sql_gen = llm_service.invoke(
            prompt=SQL_GEN_PROMPT,
            stage_name=f"Running sql agent generation: {agent_name=}",
            model_name=llm,
            query_plan=instruction_text,
        )

        total_token_usage["sql_gen_token_usage"] = usage_sql_gen or {}

        raw_sql = _clean_sql(cast(str, sql_str))

        pretty_sql = sqlparse.format(raw_sql, reindent=True, keyword_case="upper")

        logger.info(f"[SQLAgent] sql_generation | agent={agent_name}")

        logger.debug(f"[SQLAgent] raw_sql_preview | agent={agent_name} | " f"sql=\n{pretty_sql}")

        result_data, final_sql, retry_token_usage = _execute_sql_with_retry(
            cursor=cursor,
            initial_sql=raw_sql,
            max_retries=max_sql_retries,
            llm=llm,
            agent_name=agent_name,
            repair_context={
                "question": revised_query,
                "schema_context": schema_str,
                "query_plan": instruction_text,
            },
        )
        logger.info(
            f"[SQLAgent] execution_complete | agent={agent_name} | "
            f"status={'failure' if result_data and 'error' in result_data[0] else 'success'}"
        )

        error_usages = retry_token_usage.get("sql_error_token_usage", [])
        if isinstance(error_usages, list):
            total_token_usage["sql_error_token_usage"].extend(error_usages)
        else:
            total_token_usage["sql_error_token_usage"].append(error_usages)

        logger.info(
            f"[SQLAgent] token_usage | agent={agent_name} | "
            f"instruction={bool(total_token_usage['sql_instruction_token_usage'])} | "
            f"sql_gen={bool(total_token_usage['sql_gen_token_usage'])} | "
            f"sql_fix_attempts={len(total_token_usage['sql_error_token_usage'])}"
        )

        if result_data and len(result_data) == 1 and "error" in result_data[0]:
            output_model = SQLAgentOutput(
                agent_name=agent_name,
                error=result_data[0]["error"],
                instruction=instruction_text,
                final_sql=final_sql,
                result_data=result_data,
                status="failure",
            )
        else:
            output_model = SQLAgentOutput(
                agent_name=agent_name,
                error=None,
                instruction=instruction_text,
                final_sql=final_sql,
                result_data=result_data,
                status="success",
            )
        out = output_model.model_dump(mode="json")
        out["token_usage"] = total_token_usage
        return out
    except Exception as e:
        logger.error(f"[SQLAgent] failure | agent={agent_name} | error={str(e)}")
        logger.debug(f"[SQLAgent] traceback | agent={agent_name}\n{traceback.format_exc()}")

        output_model = SQLAgentOutput(
            agent_name=agent_name,
            error=str(e),
            status="failure",
            instruction=instruction_text,
            final_sql=final_sql,
            result_data=result_data,
        )
        out = output_model.model_dump(mode="json")
        out["token_usage"] = total_token_usage
        return out
    finally:
        cursor.close()
        connection.close()
