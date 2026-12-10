"""Choose which tables a query planner should see: retrieval-augmented schema selection.

In "full" mode the planner sees every table. In "vector" mode this module picks a subset in three steps:

1. Rank   Each table has one embedding, built at seed time from its name, description and column names. The
          question is embedded with the same model, and the `top_k` tables with the highest cosine similarity are
          kept. These are the "matched" tables.

2. Bridge Matched tables may not join directly: "revenue by customer state" can match order_items and states,
          which connect only through orders and customers. The foreign keys form a graph with tables as nodes.
          Breadth-first search gives the shortest join distance, and a depth-first search adds every table on a
          simple path between two matched tables up to `bridge_slack` joins longer than that, as a "bridge".

3. Lookup Tables that selected tables point to by foreign key are added as "lookup" tables: small ones such as
          category_translation or regions for every selected table, since they are cheap and often needed for
          readable names or totals; and, with include_parents, every parent of a matched table, whatever its
          size, since a matched table's meaning often depends on them.

Everything here is pure (vectors and table names in, a selection out), so it can be read and tested on its own.
`vector_util.retrieve_schema_context` connects it to the database, the embedding model and the prompt.
"""

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TableCandidate:
    """One table as stored in the table index."""

    name: str
    row_count: int
    vector: list[float]


@dataclass(frozen=True)
class SelectedTable:
    name: str
    reason: str  # "matched", "bridge" or "lookup"
    score: float | None = None  # similarity to the question, for every table
    detail: str = ""  # why a bridge or lookup table was added


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms else 0.0


def rank_tables(question_vector: list[float], candidates: list[TableCandidate]) -> list[tuple[str, float]]:
    """Step 1: every table with its similarity to the question, most similar first."""
    scored = [(c.name, cosine_similarity(question_vector, c.vector)) for c in candidates]
    return sorted(scored, key=lambda pair: pair[1], reverse=True)


def join_graph(foreign_keys: list[tuple[str, str]]) -> dict[str, set[str]]:
    """Tables as nodes, foreign keys as edges. Joins work in both directions, so the graph is undirected."""
    neighbours: dict[str, set[str]] = {}
    for child, parent in foreign_keys:
        neighbours.setdefault(child, set()).add(parent)
        neighbours.setdefault(parent, set()).add(child)
    return neighbours


def hop_distances(start: str, neighbours: dict[str, set[str]]) -> dict[str, int]:
    """Breadth-first search: the number of joins from start to every reachable table."""
    distance = {start: 0}
    queue = deque([start])
    while queue:
        table = queue.popleft()
        for nxt in neighbours.get(table, ()):
            if nxt not in distance:
                distance[nxt] = distance[table] + 1
                queue.append(nxt)
    return distance


def tables_on_paths(start: str, goal: str, neighbours: dict[str, set[str]], max_joins: int) -> set[str]:
    """Every table on a simple path (no table twice) from start to goal with at most max_joins joins.

    Depth-first search, pruned with the distance to the goal: a branch that can no longer arrive within max_joins
    is not explored, so this stays fast on large schemas.
    """
    to_goal = hop_distances(goal, neighbours)
    on_path: set[str] = set()

    def walk(table: str, path: list[str]) -> None:
        if table == goal:
            on_path.update(path)
            return
        for nxt in neighbours.get(table, ()):
            if nxt not in path and len(path) + to_goal.get(nxt, max_joins + 1) <= max_joins:
                walk(nxt, [*path, nxt])

    if start in to_goal and to_goal[start] <= max_joins:
        walk(start, [start])
    return on_path


def bridge_tables(matched: list[str], foreign_keys: list[tuple[str, str]], slack: int = 1) -> dict[str, str]:
    """Step 2: tables needed to join the matched tables, mapped to the pair of matches they connect.

    The shortest path is not always the one the question means: order_items reaches states through sellers in two
    joins, but "revenue by customer state" needs the three-join path through orders and customers. So every table
    on a simple path at most `slack` joins longer than the shortest is included.
    """
    neighbours = join_graph(foreign_keys)
    bridges: dict[str, str] = {}
    for i, start in enumerate(matched):
        from_start = hop_distances(start, neighbours)
        for goal in matched[i + 1 :]:
            if goal not in from_start:
                continue  # no join path at all
            for table in sorted(tables_on_paths(start, goal, neighbours, from_start[goal] + slack)):
                if table not in matched and table not in bridges:
                    bridges[table] = f"joins {start.rsplit('.', 1)[-1]} to {goal.rsplit('.', 1)[-1]}"
    return bridges


def lookup_tables(
    matched: list[str],
    selected: list[str],
    foreign_keys: list[tuple[str, str]],
    row_counts: dict[str, int],
    max_rows: int,
    include_parents: bool,
) -> dict[str, str]:
    """Step 3: tables that selected tables reference, mapped to the table that references them.

    Small tables (at most max_rows) are added for every selected table. With include_parents, every table a
    matched table references is added whatever its size: a matched table's meaning often depends on its parents,
    as closed_deals does on the leads that hold the acquisition channel.
    """
    lookups: dict[str, str] = {}
    for child, parent in foreign_keys:
        if child not in selected or parent in selected or parent in lookups:
            continue
        if row_counts.get(parent, max_rows + 1) <= max_rows:
            lookups[parent] = f"small table referenced by {child.rsplit('.', 1)[-1]}"
        elif include_parents and child in matched:
            lookups[parent] = f"parent of matched {child.rsplit('.', 1)[-1]}"
    return lookups


def select_tables(
    question_vector: list[float],
    candidates: list[TableCandidate],
    foreign_keys: list[tuple[str, str]],
    top_k: int = 4,
    lookup_max_rows: int = 100,
    bridge_slack: int = 1,
    include_parents: bool = True,
) -> list[SelectedTable]:
    """Run the three steps and return the selected tables, in the order they were chosen."""
    known = {c.name for c in candidates}
    # Ignore keys that point outside the candidates, such as another agent's tables in single-agent mode.
    foreign_keys = [(child, parent) for child, parent in foreign_keys if child in known and parent in known]
    ranking = rank_tables(question_vector, candidates)
    scores = dict(ranking)

    matched = [name for name, _ in ranking[:top_k]]
    bridges = bridge_tables(matched, foreign_keys, bridge_slack)
    lookups = lookup_tables(
        matched,
        [*matched, *bridges],
        foreign_keys,
        {c.name: c.row_count for c in candidates},
        lookup_max_rows,
        include_parents,
    )
    return (
        [SelectedTable(name, "matched", scores[name]) for name in matched]
        + [SelectedTable(name, "bridge", scores[name], why) for name, why in bridges.items()]
        + [SelectedTable(name, "lookup", scores[name], why) for name, why in lookups.items()]
    )
