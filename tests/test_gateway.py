"""LLMGateway: parameter merging, shared chat models and per-call token tracking."""

import threading

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from core.llm_gateway import LLMGateway


def reply(text, tokens_in=5, tokens_out=2):
    usage = {"input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": tokens_in + tokens_out}
    return AIMessage(content=text, usage_metadata=usage)


class ModelFactory:
    """Stands in for local_chat_model: records the parameters of each model it builds."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.built: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self, extra_params=None, callbacks=None):
        with self.lock:
            self.built.append(dict(extra_params or {}))
        assert callbacks is None, "callbacks must be passed per call, not bound to the shared model"
        return GenericFakeChatModel(messages=iter(self.replies))


def gateway(factory, model_params=None):
    config = {"llm_service": {
        "models": {"model-a": {"parameters": model_params or {}}, "model-b": {}},
        "parameters": {"temperature": 0.0, "max_retries": 3, "timeout": 120},
    }}
    gw = LLMGateway(config)
    gw.llm_class = factory
    return gw


def test_call_parameters_add_to_the_defaults_instead_of_replacing_them():
    factory = ModelFactory(reply("ok"))
    gateway(factory, model_params={"temperature": 0.2}).invoke(
        "Say {x}", model_name="model-a", extra_param={"top_p": 0.9}, x="hi"
    )
    assert factory.built == [{"temperature": 0.2, "max_retries": 3, "timeout": 120, "top_p": 0.9}]


def test_reuses_one_model_per_parameter_set():
    factory = ModelFactory(*[reply(str(i)) for i in range(4)])
    gw = gateway(factory)
    for _ in range(3):
        gw.invoke("Say {x}", model_name="model-b", x="hi")
    assert len(factory.built) == 1
    gw.invoke("Say {x}", model_name="model-b", extra_param={"temperature": 0.5}, x="hi")
    assert len(factory.built) == 2


def test_returns_the_result_and_this_calls_token_usage():
    factory = ModelFactory(reply("first", 10, 3), reply("second", 4, 1))
    gw = gateway(factory)
    result, usage = gw.invoke("Say {x}", stage_name="s1", model_name="model-b", x="hi")
    assert result == "first" and usage["total_tokens"] == 13 and usage["prompt_tokens_details"] == {"s1": 10}
    result, usage = gw.invoke("Say {x}", stage_name="s2", model_name="model-b", x="hi")
    assert result == "second" and usage["total_tokens"] == 5


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError):
        gateway(ModelFactory()).invoke("Say hi", model_name="nope")
