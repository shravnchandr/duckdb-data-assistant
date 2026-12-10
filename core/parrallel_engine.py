"""Parallel execution engine for running functions with retry logic."""

import functools
from typing import Any, Callable, Dict, List

from langchain_core.runnables import Runnable, RunnableLambda
from requests.exceptions import HTTPError
from tenacity import RetryCallState, retry, stop_after_attempt, wait_exponential
from urllib3.exceptions import ResponseError

# Try to import OpenAI exceptions, but don't fail if not installed
try:
    from openai import RateLimitError as OpenAIRateLimitError
except ImportError:
    OpenAIRateLimitError = None

class ParallelRunner:
    """A stateless utility for running functions in parallel using LangChain."""

    @staticmethod
    def _error_capturing_wrapper(func: Callable) -> Callable:
        """
        Wraps a function to catch any exception it might raise
        and return the exception object instead of raising it.
        """

        # This uses functools.wraps to preserve the original function's metadata
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            try:
                # Attempt to run the function (which already has retry logic)
                return func(*args, **kwargs)
            except Exception as e:
                # If it fails after all retries, return the exception itself.
                print(f"A job failed permanently and its error was captured: {e}")
                return e

        return wrapper

    @staticmethod
    def _is_rate_limit_error(retry_state: RetryCallState) -> bool:
        """Return True for various rate limit errors (429)."""
        exc = retry_state.outcome.exception()  # type:ignore

        # Check for standard HTTP 429 errors (requests library)
        if isinstance(exc, HTTPError) and exc.response is not None:
            if exc.response.status_code == 429:
                print("HTTP 429 rate limit error detected. Retrying job...")
                return True

        # Check for OpenAI RateLimitError
        if OpenAIRateLimitError is not None and isinstance(exc, OpenAIRateLimitError):
            print("OpenAI rate limit error detected. Retrying job...")
            return True

        # Check for urllib3 ResponseError with 429 message
        if isinstance(exc, ResponseError):
            error_msg = str(exc).lower()
            if "429" in error_msg or "rate limit" in error_msg:
                print("urllib3 rate limit error detected. Retrying job...")
                return True

        # Fallback: Check if any exception message contains rate limit indicators
        error_str = str(exc).lower()
        if "rate limit" in error_str or "too many requests" in error_str or "429" in error_str:
            print(f"Generic rate limit error detected: {type(exc).__name__}. Retrying job...")
            return True

        return False

    @staticmethod
    def _create_retryable_worker(
        worker_func: Callable, max_attempts: int, wait_min: int, wait_max: int
    ) -> Callable:
        """Applies tenacity retry logic to a function."""
        retry_decorator = retry(
            retry=ParallelRunner._is_rate_limit_error,
            wait=wait_exponential(multiplier=1, min=wait_min, max=wait_max),
            stop=stop_after_attempt(max_attempts),
            reraise=True,
        )
        return retry_decorator(worker_func)

    @staticmethod
    def run(
        worker_function: Callable[[Dict[str, Any]], Dict[str, Any]],
        inputs: List[Any],
    ) -> List[Any]:
        """
        Executes a worker function over a list of inputs in parallel.

        Args:
            worker_function: The function to execute for each input.
            inputs: A list of dictionary inputs for the worker function.
            max_concurrency: The maximum number of parallel executions.

        Returns:
            A list of the outputs from the worker function.
        """
        if not inputs:
            return []

        try:

            retryable_worker = ParallelRunner._create_retryable_worker(
                worker_func=worker_function, max_attempts=3, wait_min=10, wait_max=45
            )

            safe_retryable_worker = ParallelRunner._error_capturing_wrapper(retryable_worker)

            worker_runnable = safe_retryable_worker

            if not isinstance(safe_retryable_worker, Runnable):
                worker_runnable = RunnableLambda(safe_retryable_worker)

            worker_outputs = worker_runnable.batch(
                inputs, config={"max_concurrency": 10}
            )  # type:ignore

            # --- Process results to handle potential exceptions ---
            successful_results = []

            for result in worker_outputs:
                if not isinstance(result, Exception):
                    successful_results.append(result)

            return successful_results
        except Exception:
            # You can add more detailed error logging here
            raise  # Re-raise the exception after logging
