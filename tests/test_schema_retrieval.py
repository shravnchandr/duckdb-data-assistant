"""Vector schema retrieval: ranking, bridges, lookups, and the path from the database to the prompt."""

import pytest

import endpoint.data_assistant.utility.vector_util as vector_util
from endpoint.data_assistant.utility.schema_retrieval import (
    TableCandidate, bridge_tables, cosine_similarity, hop_distances, join_graph, lookup_tables, rank_tables,
    select_tables,
)
from local.catalog import Column, TableDoc, table_document

# A small Olist-like join graph: (child, parent) foreign keys.
FKS = [
    ("order_items", "orders"), ("order_items", "products"), ("order_items", "sellers"),
    ("orders", "customers"), ("customers", "states"), ("sellers", "states"), ("states", "regions"),
    ("products", "category_translation"),
]


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == 1.0
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_rank_tables_orders_by_similarity():
    candidates = [TableCandidate("a", 1, [1, 0]), TableCandidate("b", 1, [0.6, 0.8]), TableCandidate("c", 1, [0, 1])]
    assert [name for name, _ in rank_tables([1, 0], candidates)] == ["a", "b", "c"]


def test_hop_distances():
    assert hop_distances("regions", join_graph(FKS))["order_items"] == 3  # regions-states-sellers-order_items


def test_shortest_bridge_takes_the_seller_path():
    assert set(bridge_tables(["regions", "order_items"], FKS, slack=0)) == {"states", "sellers"}


def test_slack_adds_the_customer_path_too():
    """Revenue by customer region needs orders and customers, one join longer than the seller path."""
    assert set(bridge_tables(["regions", "order_items"], FKS, slack=1)) == {"states", "sellers", "orders", "customers"}


def test_larger_slack_does_not_pull_in_dead_ends():
    """A detour to a dead-end table and back is not a path; only tables on simple paths are bridges."""
    with_leaves = FKS + [("orders", "leaf_a"), ("states", "leaf_b")]
    assert set(bridge_tables(["regions", "order_items"], with_leaves, slack=2)) == {"states", "sellers", "orders", "customers"}


def test_no_bridge_between_unconnected_tables():
    assert bridge_tables(["regions", "island"], FKS) == {}


def test_lookups_add_small_tables_and_parents_of_matches():
    rows = {"category_translation": 71, "regions": 5, "orders": 99_441, "customers": 99_441, "states": 27}
    small_only = lookup_tables(["order_items"], ["order_items", "products"], FKS, rows, 100, include_parents=False)
    assert set(small_only) == {"category_translation"}
    with_parents = lookup_tables(["order_items"], ["order_items", "products"], FKS, rows, 100, include_parents=True)
    assert set(with_parents) == {"category_translation", "orders", "sellers"}


def test_select_tables_runs_the_three_steps():
    vectors = {"regions": [1, 0, 0], "order_items": [0.9, 0.1, 0], "inflation": [0, 0, 1]}
    candidates = [TableCandidate(t, 10 if t in ("regions", "category_translation", "states") else 10_000,
                                 vectors.get(t, [0, 1, 0]))
                  for t in {name for fk in FKS for name in fk} | {"inflation"}]
    selected = select_tables([1, 0, 0], candidates, FKS + [("orders", "elsewhere")], top_k=2, bridge_slack=1)
    by_reason = {}
    for t in selected:
        by_reason.setdefault(t.reason, set()).add(t.name)
    assert by_reason["matched"] == {"regions", "order_items"}
    assert by_reason["bridge"] == {"states", "sellers", "orders", "customers"}
    assert by_reason["lookup"] == {"products"}  # parent of matched order_items; the unknown "elsewhere" is ignored
    assert "inflation" not in {t.name for t in selected}


def test_table_document_lists_columns_with_their_first_sentence():
    doc = TableDoc("states", "Brazil's states.", 27, [
        Column("state_code", "VARCHAR", "Two-letter code. Joins to customers."),
        Column("population_2018", "INTEGER", "IBGE estimate."),
    ])
    assert table_document(doc) == (
        "Table states: Brazil's states.\nColumns: state_code: Two-letter code; population_2018: IBGE estimate"
    )


def _doc(table, column, related=None):
    return ["Table: T\nColumn: d", "db", f"db.s.{table}", column, "VARCHAR", False, False, [], related is not None,
            f"db.s.{related}" if related else None, "id" if related else None]


@pytest.fixture
def fake_index(monkeypatch):
    """Column docs and table embeddings for a three-table schema, without a database or embedding model."""
    docs = [_doc("order_items", "order_id", "orders"), _doc("orders", "customer_id", "customers"),
            _doc("customers", "customer_state"), _doc("inflation", "ipca_pct")]
    monkeypatch.setattr(vector_util, "_column_docs", lambda catalog, schema, agents: docs)
    monkeypatch.setattr(vector_util, "read_table_index", lambda agent: [
        ("db.s.order_items", 112_650, [1.0, 0.0]), ("db.s.orders", 99_441, [0.2, 0.8]),
        ("db.s.customers", 99_441, [0.9, 0.1]), ("db.s.inflation", 28, [0.0, 1.0]),
    ])
    monkeypatch.setattr(vector_util, "_embeddings", lambda name: type("E", (), {"embed_query": lambda self, q: [1.0, 0.0]})())


def test_full_mode_sends_every_table(fake_index):
    text = vector_util.retrieve_schema_context("db", "s", {"commerce": "commerce_schema"}, "q", {"mode": "full"})
    assert text.count("TABLE:") == 4


def test_vector_mode_sends_matches_and_the_bridge_between_them(fake_index):
    text = vector_util.retrieve_schema_context(
        "db", "s", {"commerce": "commerce_schema"}, "q", {"mode": "vector", "top_k": 2, "include_parents": False}
    )
    tables = sorted(line.split(".")[-1] for line in text.splitlines() if line.startswith("TABLE:"))
    assert tables == ["customers", "order_items", "orders"]


def test_vector_mode_explains_missing_embeddings(monkeypatch, fake_index):
    monkeypatch.setattr(vector_util, "read_table_index", lambda agent: [("db.s.orders", 1, None)])
    with pytest.raises(RuntimeError, match="--with-embeddings"):
        vector_util.retrieve_schema_context("db", "s", {"commerce": "x"}, "q", {"mode": "vector"})


def test_vector_mode_explains_an_embedding_model_mismatch(monkeypatch, fake_index):
    monkeypatch.setattr(vector_util, "_embeddings", lambda name: type("E", (), {"embed_query": lambda self, q: [1.0, 0.0, 0.0]})())
    with pytest.raises(RuntimeError, match="dimensions"):
        vector_util.retrieve_schema_context("db", "s", {"commerce": "x"}, "q", {"mode": "vector"})
