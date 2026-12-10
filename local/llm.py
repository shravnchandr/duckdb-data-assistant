"""Chat models, embeddings and token tracking for the local runner."""

import os
from typing import Any

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

MODEL_ENV_VAR = "LOCAL_LLM_MODEL"
EMBEDDING_ENV_VAR = "LOCAL_EMBEDDING_MODEL"
# Runs on CPU via fastembed: no API key, ~67 MB download on first use, 384 dimensions.
# Any `<provider>:<model>` accepted by LangChain's init_embeddings also works, e.g.
# `openai:text-embedding-3-large`.
DEFAULT_EMBEDDING_MODEL = "fastembed:BAAI/bge-small-en-v1.5"


def local_chat_model(extra_params: dict | None = None, callbacks=None):
    """Create the model selected in the local environment."""
    model = os.environ.get(MODEL_ENV_VAR)
    if not model:
        raise RuntimeError(
            f"{MODEL_ENV_VAR} is not set. Put e.g. `{MODEL_ENV_VAR}=openai:gpt-4.1-mini` "
            "and the matching API key in local/.env (see local/.env.example)."
        )
    params = dict(extra_params or {})
    return init_chat_model(model, callbacks=callbacks, **params)


def embedding_model_name() -> str:
    return os.environ.get(EMBEDDING_ENV_VAR) or DEFAULT_EMBEDDING_MODEL


class LocalEmbeddings:
    """Use the same configured embedding model for indexing and search."""

    def __init__(self) -> None:
        provider, _, model = embedding_model_name().partition(":")
        if provider == "fastembed":
            from fastembed import TextEmbedding

            self._fastembed = TextEmbedding(model_name=model)
            self._model = None
        else:
            self._fastembed = None
            self._model = init_embeddings(embedding_model_name())

    def embed_query(self, text: str) -> list[float]:
        if self._fastembed:
            return next(iter(self._fastembed.query_embed([text]))).tolist()
        return self._model.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._fastembed:
            return [vector.tolist() for vector in self._fastembed.passage_embed(texts)]
        return self._model.embed_documents(texts)


class TokenUsageCallbackHandler(BaseCallbackHandler):
    """Collects token counts for a single gateway call.

    The report has prompt, completion and total token counts, plus per-step details.
    """

    def __init__(self) -> None:
        self._usages: list[dict[str, Any]] = []
        self._report: dict[str, Any] = {}

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if usage:
                    self._usages.append(dict(usage))

    def record_usage(self, step_name: str, mode: str = "single") -> None:
        prompt_tokens = sum(u.get("input_tokens", 0) for u in self._usages)
        completion_tokens = sum(u.get("output_tokens", 0) for u in self._usages)
        # Prompt tokens served from the provider's prompt cache (LangChain's input_token_details.cache_read).
        cached_tokens = sum((u.get("input_token_details") or {}).get("cache_read", 0) or 0 for u in self._usages)
        self._report = {
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {step_name: prompt_tokens},
            "completion_tokens_details": {step_name: completion_tokens},
        }

    def get_full_usage_report(self) -> dict[str, Any]:
        return self._report
