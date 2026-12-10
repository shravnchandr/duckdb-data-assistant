"""Run one SQL agent: plan a query from the schema, generate SQL, execute it and repair it on errors."""

import math
import traceback
from decimal import Decimal
from typing import Any, cast

import sqlparse
from endpoint.data_assistant.config import llm_service
from endpoint.data_assistant.prompts import (
    SCHEMA_UNDERSTANDING_PROMPT,
    SQL_FIX_PROMPT_TEMPLATE,
    SQL_GEN_PROMPT,
)
from endpoint.data_assistant.schema import SQLAgentOutput
from endpoint.data_assistant.utility.llm_output import extract_sql
from endpoint.data_assistant.utility.sql_util import get_db_cursor
from endpoint.data_assistant.utility.vector_util import (
    retrieve_schemas_str,
)
from local.warehouse import agent_registry
from loguru import logger

COMBINED_AGENT_SEPARATOR = "+"


def _plain_number(value: Any) -> Any:
    """Make a result value safe for the JSON response.

    DuckDB returns DECIMAL for expressions such as count(*) * 100.0; left as Decimal they were serialized as strings,
    so they become floats. Division by zero gives inf, and some aggregates give NaN; json.dumps writes these as
    Infinity and NaN, which are not valid JSON, so they become None (null).
    """
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _unique_column_names(names: list[str]) -> list[str]:
    """Suffix repeated names (seller_id, seller_id_2, ...) so building row dicts keeps every column."""
    seen: dict[str, int] = {}
    taken = set(names)
    unique = []
    for name in names:
        if name not in seen:
            seen[name] = 1
            unique.append(name)
            continue
        n = seen[name]
        while True:
            n += 1
            candidate = f"{name}_{n}"
            if candidate not in taken:
                break
        seen[name] = n
        taken.add(candidate)
        unique.append(candidate)
    return unique


class SQLRepairManager:
    """Execute a query, asking the model to repair it after each failure, up to max_retries repairs."""

    def __init__(
        self,
        initial_sql: str,
        cursor: Any,
        agent_name: str,
        llm: str,
        max_retries: int = 3,
        repair_context: dict[str, str] | None = None,
        max_rows: int | None = None,
    ):
        self.current_sql = initial_sql
        # Fetch at most this many rows; truncated records whether the query returned more.
        self.max_rows = max_rows
        self.truncated = False
        # Question, schema and plan, so a repair keeps the query's meaning instead of guessing columns.
        self.repair_context = repair_context or {}
        self.cursor = cursor
        self.agent_name = agent_name
        self.max_retries = max_retries
        self.llm = llm
        self.last_error: str | None = None

        self.token_usage: dict = {"sql_error_token_usage": []}

    def execute(self) -> tuple[list[dict], str, str | None]:
        """Returns (rows, final_sql, error). error is None on success and the latest failure otherwise."""
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                return self._execute_main(), self.current_sql, None
            except Exception as e:
                self.last_error = str(e)
                logger.warning(
                    f"[SQLRepair] agent={self.agent_name} | attempt={attempt}/{attempts} | error={self.last_error}"
                )
            if attempt == attempts or not self._repair(attempt, attempts):
                break

        logger.error(f"[SQLRepair] gave_up | agent={self.agent_name} | last_error={self.last_error}")
        return [], self.current_sql, self.last_error

    def _execute_main(self) -> list[dict]:
        logger.debug(f"[SQLExecute] agent={self.agent_name} | sql_preview={self.current_sql[:200]}")
        self.cursor.execute(operation=self.current_sql)
        if not self.cursor.description:
            return []
        # Repeated names, as in SELECT a.seller_id, b.seller_id, would otherwise overwrite each other in the dict.
        columns = _unique_column_names([desc[0] for desc in self.cursor.description])
        if self.max_rows is None:
            fetched = self.cursor.fetchall()
        else:
            fetched, self.truncated = self.cursor.fetch_limited(self.max_rows)
        rows = [dict(zip(columns, map(_plain_number, row), strict=True)) for row in fetched]
        logger.info(
            f"[SQLExecute] success | agent={self.agent_name} | rows={len(rows)} | truncated={self.truncated}"
        )
        return rows

    def _repair(self, attempt: int, attempts: int) -> bool:
        """Ask the model for a corrected query. Returns False if the repair call itself failed."""
        logger.info(f"[SQLRepair] invoking LLM fix | agent={self.agent_name} | llm={self.llm}")
        try:
            fix_response_sql_str, usage_fix = llm_service.invoke(
                prompt=SQL_FIX_PROMPT_TEMPLATE,
                stage_name=f"SQL fix prompt for agent {self.agent_name} (Attempt: {attempt}/{attempts})",
                model_name=self.llm,
                invalid_sql=self.current_sql,
                error_message=self.last_error,
                question=self.repair_context.get("question", ""),
                schema_context=self.repair_context.get("schema_context", ""),
                query_plan=self.repair_context.get("query_plan", ""),
            )
        except Exception as e:
            logger.error(f"[SQLRepair] fix_call_failed | agent={self.agent_name} | error={e}")
            self.last_error = f"{self.last_error} (SQL repair call failed: {e})"
            return False

        if usage_fix is not None:
            self.token_usage["sql_error_token_usage"].append(usage_fix)
        self.current_sql = extract_sql(cast(str, fix_response_sql_str))
        pretty_sql = sqlparse.format(self.current_sql, reindent=True, keyword_case="upper")
        logger.debug(f"[SQLRepair] new_sql_generated | agent={self.agent_name} | sql_preview={pretty_sql}")
        return True


def _execute_sql_with_retry(
    cursor,
    initial_sql: str,
    max_retries: int,
    agent_name: str,
    llm: str,
    repair_context: dict[str, str] | None = None,
    max_rows: int | None = None,
) -> tuple[list, str, str | None, bool, dict]:
    """Returns rows, final_sql, error (None on success), whether rows were truncated, and repair token usage."""
    manager = SQLRepairManager(initial_sql, cursor, agent_name, llm, max_retries, repair_context, max_rows)
    rows, final_sql, error = manager.execute()
    return rows, final_sql, error, manager.truncated, manager.token_usage


def run_sql_agent(inputs: dict[str, Any]) -> dict[str, Any]:

    agent_name: str = inputs["agent_name"]
    revised_query: str = inputs["revised_query"]
    llm: str = inputs["llm"]
    catalog_name: str = inputs["catalog_name"]
    schema_name: str = inputs["schema_name"]
    max_sql_retries: int = inputs["max_sql_retries"]
    max_rows_fetched: int | None = inputs.get("max_rows_fetched")
    schema_retrieval: dict = inputs.get("schema_retrieval") or {}

    total_token_usage: dict = {
        "sql_instruction_token_usage": {},
        "sql_gen_token_usage": {},
        "sql_error_token_usage": [],
    }
    logger.info(
        f"[SQLAgent] start | agent={agent_name} | llm={llm} | " f"max_retries={max_sql_retries}"
    )

    connection = cursor = None
    instruction_text: str | None = None
    raw_sql: str | None = None
    final_sql: str | None = None
    result_data: list | None = None

    try:
        registry = agent_registry()
        # A combined name such as "commerce+marketing" plans one query over every listed agent's tables.
        # Match names case-insensitively against the registry.
        registered = {name.lower(): name for name in registry}
        names = agent_name.split(COMBINED_AGENT_SEPARATOR)
        unknown = [name for name in names if name.lower() not in registered]
        if unknown:
            raise ValueError(
                f"No collection mapping found for agent: {unknown}. Available agent names: {list(registry)}"
            )
        collections = [registry[registered[name.lower()]][0] for name in names]
        # Report the registered spelling, whatever casing the caller used.
        agent_name = COMBINED_AGENT_SEPARATOR.join(registered[name.lower()] for name in names)
        connection, cursor = get_db_cursor()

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

        raw_sql = extract_sql(cast(str, sql_str))

        pretty_sql = sqlparse.format(raw_sql, reindent=True, keyword_case="upper")

        logger.info(f"[SQLAgent] sql_generation | agent={agent_name}")

        logger.debug(f"[SQLAgent] raw_sql_preview | agent={agent_name} | " f"sql=\n{pretty_sql}")

        result_data, final_sql, sql_error, truncated, retry_token_usage = _execute_sql_with_retry(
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
            max_rows=max_rows_fetched,
        )
        logger.info(
            f"[SQLAgent] execution_complete | agent={agent_name} | "
            f"status={'failure' if sql_error else 'success'}"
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

        if sql_error is not None:
            output_model = SQLAgentOutput(
                agent_name=agent_name,
                error=sql_error,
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
                truncated=truncated,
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
        if cursor is not None:
            cursor.close()
        if connection is not None:
            connection.close()
