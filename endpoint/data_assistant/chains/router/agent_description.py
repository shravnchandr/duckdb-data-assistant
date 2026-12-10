"""Describe the datasets available to the query router.

The loaded database registers its agents and their descriptions (see `local/catalog.py`).
"""

from local.warehouse import agent_registry


def get_agent_descriptions(agents_list: list[str]) -> str:
    registry = agent_registry()
    return "\n".join(
        f" - **{agent}**: {registry[agent][1]}" for agent in agents_list if agent in registry
    )
