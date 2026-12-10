"""Prompt structure: fixed instructions in the system message, per-request input last.

Providers reuse a cached prompt only up to its first difference, so anything that changes per request must come
after the instructions and schema, which stay the same for every question.
"""

import pytest
from langchain_core.prompts import HumanMessagePromptTemplate, SystemMessagePromptTemplate

from endpoint.data_assistant import prompts

# Variables that are the same for every request to a deployment (or to an agent).
STATIC_VARIABLES = {"agent_descriptions", "schema_context"}


@pytest.mark.parametrize("name", prompts.__all__)
def test_system_message_first_with_only_static_variables(name):
    system, *rest = getattr(prompts, name).messages
    assert isinstance(system, SystemMessagePromptTemplate)
    assert set(system.input_variables) <= STATIC_VARIABLES
    assert rest and all(isinstance(m, HumanMessagePromptTemplate) for m in rest)


@pytest.mark.parametrize("name", prompts.__all__)
def test_static_variables_never_appear_after_the_system_message(name):
    _, *rest = getattr(prompts, name).messages
    assert not {v for m in rest for v in m.input_variables} & STATIC_VARIABLES


def test_answer_prompt_gets_the_resolved_question():
    assert "revised_query" in prompts.SYNTHESIZE_FINAL_ANSWER_PROMPT_TEMPLATE.input_variables
