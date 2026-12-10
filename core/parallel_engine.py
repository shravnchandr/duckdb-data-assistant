"""Run a function over several inputs in parallel."""

from typing import Any, Callable, Dict, List

from langchain_core.runnables import RunnableLambda
from loguru import logger

MAX_CONCURRENCY = 10


class ParallelRunner:
    """A stateless utility for running functions in parallel using LangChain.

    Workers are expected to handle their own errors and return a result describing them. Model calls are
    retried by the provider SDK (see LLMGateway), so the runner does not retry. An exception that still
    escapes a worker is logged and that input's result is left out.
    """

    @staticmethod
    def run(
        worker_function: Callable[[Dict[str, Any]], Dict[str, Any]],
        inputs: List[Any],
    ) -> List[Any]:
        """Execute worker_function for each input, at most MAX_CONCURRENCY at a time.

        Returns the results of the inputs that did not raise, in input order.
        """
        if not inputs:
            return []
        if len(inputs) == 1:
            # No parallelism to gain; skip the thread pool.
            outputs = [ParallelRunner._call(worker_function, inputs[0])]
        else:
            outputs = RunnableLambda(lambda item: ParallelRunner._call(worker_function, item)).batch(
                inputs, config={"max_concurrency": MAX_CONCURRENCY}
            )
        return [output for output in outputs if not isinstance(output, Exception)]

    @staticmethod
    def _call(worker_function: Callable, item: Any) -> Any:
        try:
            return worker_function(item)
        except Exception as e:
            logger.exception(f"[ParallelRunner] worker_failed | worker={worker_function.__name__} | error={e}")
            return e
