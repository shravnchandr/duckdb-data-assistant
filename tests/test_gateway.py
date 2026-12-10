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


def unsupported(param="temperature", code="unsupported_value", status=400):
    import httpx
    import openai

    body = {"message": f"Unsupported value: '{param}'", "type": "invalid_request_error", "param": param, "code": code}
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
                              json={"error": body})
    error_class = openai.BadRequestError if status == 400 else openai.InternalServerError
    return error_class(f"Error code: {status}", response=response, body=body)


class PickyFactory(ModelFactory):
    """Builds models that fail with the given error whenever a rejected parameter is set."""

    def __init__(self, error, rejects="temperature"):
        super().__init__()
        self.error, self.rejects = error, rejects

    def __call__(self, extra_params=None, callbacks=None):
        params = dict(extra_params or {})
        self.built.append(params)
        if self.rejects in params:
            from langchain_core.runnables import RunnableLambda

            def fail(_):
                raise self.error
            return RunnableLambda(fail)
        return GenericFakeChatModel(messages=iter([reply("ok"), reply("again")]))


def test_rejected_parameter_is_dropped_remembered_and_retried():
    factory = PickyFactory(unsupported())
    gw = gateway(factory)
    result, usage = gw.invoke("Say {x}", model_name="model-b", x="hi")
    assert result == "ok" and usage["total_tokens"] == 7
    assert [("temperature" in p) for p in factory.built] == [True, False]
    result, _ = gw.invoke("Say {x}", model_name="model-b", x="hi")
    assert result == "again" and len(factory.built) == 2  # later calls reuse the model built without it


def test_other_bad_requests_are_raised():
    import openai

    gw = gateway(PickyFactory(unsupported(code="context_length_exceeded")))
    with pytest.raises(openai.BadRequestError):
        gw.invoke("Say {x}", model_name="model-b", x="hi")


def test_a_rejected_parameter_that_was_not_sent_is_raised():
    import openai

    gw = gateway(PickyFactory(unsupported(param="top_p"), rejects="temperature"))
    with pytest.raises(openai.BadRequestError):
        gw.invoke("Say {x}", model_name="model-b", x="hi")


def test_server_errors_are_not_treated_as_rejected_parameters():
    from core.llm_gateway import rejected_parameter

    assert rejected_parameter(unsupported(status=500)) is None
    assert rejected_parameter(ValueError("unsupported_value")) is None
    assert rejected_parameter(unsupported()) == "temperature"
