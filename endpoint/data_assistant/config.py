"""Configuration for the local query workflow."""

from pathlib import Path

from core.llm_gateway import LLMGateway
from utility.config_loading import merge_yaml_files

config_dir = Path(__file__).resolve().parent
root = config_dir.parents[1]
config = merge_yaml_files(root / "base_config.yaml", config_dir / "config.yaml")

llm_service = LLMGateway(config)
sql_catalog = config["sql_catalog"]
sql_application_config = config["sql_application_config"]
schema_retrieval_config = config["schema_retrieval"]
conversation_history_config = config.get("conversation_history") or {}
