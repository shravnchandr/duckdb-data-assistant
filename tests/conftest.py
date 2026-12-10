"""Shared fixtures. Tests never call a model or need the Olist database."""

import duckdb
import pytest

from local.warehouse import LocalCursor

AGENTS = {
    "commerce": ("commerce_schema", "Orders, revenue, reviews and deliveries."),
    "marketing": ("marketing_schema", "Leads and closed deals."),
}


@pytest.fixture(autouse=True)
def fake_agent_registry(monkeypatch):
    """Serve a fixed agent registry instead of reading the local database."""
    import endpoint.data_assistant.chains.router.agent_description as agent_description
    import endpoint.data_assistant.chains.sql.sql_run as sql_run
    import endpoint.data_assistant.schema as schema

    for module in (schema, agent_description, sql_run):
        monkeypatch.setattr(module, "agent_registry", lambda: AGENTS)
    return AGENTS


@pytest.fixture
def duckdb_cursor():
    """A read-only-style cursor over an in-memory DuckDB table, like the one agents use."""
    conn = duckdb.connect()
    conn.execute("CREATE TABLE orders AS SELECT * FROM (VALUES (1, 10.5), (2, 20.0)) t(order_id, price)")
    cursor = LocalCursor(conn.cursor())
    yield cursor
    cursor.close()
    conn.close()


class FakeLLM:
    """Stands in for LLMGateway.invoke: returns queued responses in order, or raises queued exceptions."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, prompt, stage_name="", model_name=None, **kwargs):
        self.calls.append({"stage": stage_name, **kwargs})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response, {"total_tokens": 1}


@pytest.fixture
def fake_llm(monkeypatch):
    """Patch the shared LLM gateway. Call the returned function with the responses to queue."""
    from endpoint.data_assistant.config import llm_service

    def install(*responses):
        fake = FakeLLM(*responses)
        monkeypatch.setattr(llm_service, "invoke", fake)
        return fake

    return install
