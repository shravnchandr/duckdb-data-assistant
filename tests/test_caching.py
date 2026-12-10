"""Things loaded once: the agent registry and the embedding model; key lookup skips similarity scoring."""

import endpoint.data_assistant.utility.vector_util as vector_util
import local.warehouse as warehouse


class CountingCursor:
    def __init__(self, counter):
        self.counter = counter

    def execute(self, *args):
        self.counter.append(args[0])
        return self

    def fetchall(self):
        return [("commerce", "commerce_schema", "Orders")]

    def close(self):
        pass


def test_agent_registry_is_read_once_and_returned_as_a_copy(monkeypatch):
    queries = []
    monkeypatch.setattr(warehouse, "_database", lambda: type("DB", (), {"cursor": lambda self: CountingCursor(queries)})())
    warehouse._read_agent_registry.cache_clear()
    try:
        first = warehouse.agent_registry()
        first["changed"] = ("x", "y")
        assert warehouse.agent_registry() == {"commerce": ("commerce_schema", "Orders")}
        assert len(queries) == 1
    finally:
        warehouse._read_agent_registry.cache_clear()


def test_embedding_model_is_loaded_once_per_name(monkeypatch):
    loaded = []
    monkeypatch.setattr(vector_util, "LocalEmbeddings", lambda: loaded.append(1) or object())
    vector_util._embeddings.cache_clear()
    try:
        assert vector_util._embeddings("model-a") is vector_util._embeddings("model-a")
        vector_util._embeddings("model-b")
        assert len(loaded) == 2
    finally:
        vector_util._embeddings.cache_clear()
