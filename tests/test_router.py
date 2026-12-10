"""Router output is validated before it drives the SQL step (audit #6 and #11)."""

import json

import pytest

import endpoint.data_assistant.chains.router.chain as router_chain


@pytest.fixture
def route(fake_llm, monkeypatch):
    monkeypatch.setattr(router_chain, "get_agent_descriptions", lambda agents: "")

    def run(model_output):
        fake_llm(model_output)
        state = {"user_query": "the question", "conversation_history": [], "llm": "m",
                 "available_agents": ["commerce", "marketing"]}
        return router_chain.router_step(state)

    return run


def decision(**fields):
    return json.dumps({"user_language": "English", "query_for_agents": "rewritten", **fields})


def test_keeps_known_agents_in_order(route):
    state = route(decision(agents_to_use=["marketing", "commerce"], direct_answer_content=None))
    assert state.agents_to_use == ["marketing", "commerce"]
    assert state.revised_query == "rewritten"
    assert state.user_language == "English"


def test_drops_unknown_and_duplicate_agents_and_normalizes_case(route):
    state = route(decision(agents_to_use=["Commerce", "sales", "commerce", 7, None]))
    assert state.agents_to_use == ["commerce"]


def test_data_agents_win_over_an_empty_direct_answer(route):
    empty = {"response": None, "table": {}, "chart": {}}
    state = route(decision(agents_to_use=["commerce"], direct_answer_content=empty))
    assert state.agents_to_use == ["commerce"]
    assert state.direct_answer_content is None


def test_general_chat_with_an_answer(route):
    answer = {"response": "Hello!", "table": None, "chart": {}}
    state = route(decision(agents_to_use=["general_chat"], direct_answer_content=answer))
    assert state.agents_to_use == ["general_chat"]
    assert state.direct_answer_content == {"response": "Hello!", "table": {}, "chart": {}}


def test_plain_text_direct_answer_is_kept(route):
    state = route(decision(agents_to_use=["general_chat"], direct_answer_content="Hello there"))
    assert state.direct_answer_content == {"response": "Hello there", "table": {}, "chart": {}}


@pytest.mark.parametrize(
    "agents",
    [["general_chat"], ["sales"], []],
    ids=["chat-without-answer", "only-unknown-agent", "no-agents"],
)
def test_no_usable_agent_or_answer_runs_nothing(route, agents):
    state = route(decision(agents_to_use=agents, direct_answer_content=None))
    assert state.agents_to_use == []
    assert state.direct_answer_content is None


@pytest.mark.parametrize("output", ["not json", '["commerce"]', "```JSON\n[1]\n```"])
def test_unparseable_output_falls_back_to_the_user_query(route, output):
    state = route(output)
    assert state.agents_to_use == []
    assert state.revised_query == "the question"


def test_fenced_uppercase_json_with_preamble(route):
    state = route("Decision:\n```JSON\n" + decision(agents_to_use=["commerce"]) + "\n```")
    assert state.agents_to_use == ["commerce"]


def test_router_sees_trimmed_history(fake_llm, monkeypatch):
    monkeypatch.setattr(router_chain, "get_agent_descriptions", lambda agents: "")
    llm = fake_llm(decision(agents_to_use=["commerce"]))
    big_table = {"columns": ["n"], "data": [{"n": i} for i in range(100)]}
    history = [{"role": "user", "content": f"q{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"a{i}", "table": big_table}
               for i in range(10)]
    router_chain.router_step({"user_query": "sort that", "conversation_history": history, "llm": "m",
                              "available_agents": ["commerce", "marketing"]})
    sent = json.loads(llm.calls[0]["chat_history"])
    assert [m["content"] for m in sent] == ["q4", "a5", "q6", "a7", "q8", "a9"]
    assert [("table" in m) for m in sent] == [False, False, False, False, False, True]
    assert sent[-1]["table"]["complete"] is False and len(sent[-1]["table"]["data"]) == 30


def test_history_answer_table_drops_history_only_fields(route):
    table = {"columns": ["state"], "data": [{"state": "SP"}], "total_rows": 1, "complete": True}
    state = route(decision(agents_to_use=["history_chat"], direct_answer_content={"response": "Sorted", "table": table, "chart": {}}))
    assert state.agents_to_use == ["history_chat"]
    assert state.direct_answer_content["table"] == {"columns": ["state"], "data": [{"state": "SP"}]}


def test_model_failure_is_reported_instead_of_no_data(fake_llm, monkeypatch):
    monkeypatch.setattr(router_chain, "get_agent_descriptions", lambda agents: "")
    fake_llm(RuntimeError("401 invalid key"))
    state = router_chain.router_step({"user_query": "q", "conversation_history": [], "llm": "m",
                                      "available_agents": ["commerce"]})
    assert state.agents_to_use == []
    assert "language model call failed (RuntimeError)" in state.direct_answer_content["response"]
    assert "401" not in state.direct_answer_content["response"]


def test_agent_names_match_case_insensitively_and_keep_their_registered_name(fake_llm, monkeypatch):
    monkeypatch.setattr(router_chain, "get_agent_descriptions", lambda agents: "")
    fake_llm(decision(agents_to_use=["commerce", "MARKETING"]))
    state = router_chain.router_step({"user_query": "q", "conversation_history": [], "llm": "m",
                                      "available_agents": ["Commerce", "Marketing"]})
    assert state.agents_to_use == ["Commerce", "Marketing"]
