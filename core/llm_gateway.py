import os
from typing import Any, Dict, Optional, Tuple, Union

import yaml
from local.llm import TokenUsageCallbackHandler, local_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable


class LLMGateway:
    """
    Centralized gateway for all LLM calls.
    Loads configuration from YAML files or dict.
    Each model can have its own specific parameters and configuration.
    """

    def __init__(self, config: Union[str, Dict[str, Any]]):
        """
        Initialize the LLM gateway with configuration from YAML file or dict.

        Args:
            config: Either a path to YAML configuration file or a config dictionary
        """
        if isinstance(config, str):
            self.config = self._load_config_from_file(config)
        elif isinstance(config, dict):
            self.config = config
        else:
            raise TypeError("Config must be either a string (file path) or dictionary")

        self.llm_config = self.config["llm_service"]

        # Extract model configurations
        self.models = self.llm_config["models"]
        self.parameter = self.llm_config.get("parameters", {})
        if not self.models:
            raise ValueError("No models configured.")

        # Get the first model as default (auto-select as requested)
        self.default_model_name = list(self.models.keys())[0]

        self.llm_class = local_chat_model
        self.callback_class = TokenUsageCallbackHandler

    def _load_config_from_file(self, config_path: str) -> Dict[str, Any]:
        """Load and parse YAML configuration file."""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _get_model_config(self, model_name: str) -> Dict[str, Any]:
        """Get configuration for a specific model."""
        if model_name not in self.models:
            raise ValueError(
                f"Model '{model_name}' not found in configuration. Available models: {list(self.models.keys())}"
            )

        return self.models[model_name]

    def invoke(
        self,
        prompt: Union[str, ChatPromptTemplate],
        stage_name: str = "unknown_step",
        model_name: Optional[str] = None,
        output_parser: Runnable = StrOutputParser,  # type:ignore
        extra_param: dict = {},
        **kwargs: Any,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Builds and invokes a temporary LLM chain for a single, isolated call.

        Args:
            prompt: The prompt template (string or LangChain object).
            stage_name: A name for this execution step for token tracking.
            model_name: The name of the model to use. If None, uses the first model in config.
            output_parser: A LangChain parser class (defaults to StrOutputParser).
            **kwargs: The inputs to be passed to the prompt template.

        Returns:
            A tuple containing:
            (the result from the chain, the usage report for this specific call).
        """
        # Use default model if none specified
        selected_model_name = model_name or self.default_model_name
        self._get_model_config(selected_model_name)

        model_params = extra_param if extra_param else self.parameter

        # Create a fresh LLM instance and callback for thread safety
        token_callback = self.callback_class()
        llm = self.llm_class(
            extra_params=model_params, callbacks=[token_callback]
        )

        # Build the chain
        if isinstance(prompt, str):
            prompt_template = ChatPromptTemplate.from_template(template=prompt)
        elif isinstance(prompt, ChatPromptTemplate):
            prompt_template = prompt
        else:
            raise TypeError(
                f"Prompt must be either a string or ChatPromptTemplate, got {type(prompt).__name__}"
            )

        chain: Runnable = prompt_template | llm | output_parser()  # type:ignore

        # Invoke the chain and record usage
        result = chain.invoke(kwargs)
        token_callback.record_usage(step_name=stage_name, mode="single")

        # Return the result and the usage report
        return result, token_callback.get_full_usage_report()

    def get_available_models(self) -> list[str]:
        """Get list of available model names."""
        return list(self.models.keys())

    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get detailed information about a specific model."""
        return self._get_model_config(model_name)
