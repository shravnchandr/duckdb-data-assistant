import os
from collections.abc import Mapping
from typing import Dict

import yaml


def deep_merge(base_dict: dict, custom_dict: dict) -> dict:
    """
    Recursively merges two dictionaries. Keys from custom_dict
    overwrite keys in base_dict. If a key in both is a dictionary,
    it recursively merges them.
    """
    # Start with a copy of the base dictionary
    merged = base_dict.copy()

    for key, value in custom_dict.items():
        # If the key exists in the merged dict and both values are dictionaries,
        # then recursively merge them.
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)  # type:ignore
        # Otherwise, just overwrite or add the key/value from the custom dict.
        else:
            merged[key] = value

    return merged


def merge_yaml_files(base_path=None, custom_path=None):
    """
    Load two YAML files and deeply merge them (custom overrides base).
    Returns the merged dictionary.

    Args:
        base_path: Path to the base YAML file. Can be None.
        custom_path: Path to the custom YAML file. Can be None.

    Returns:
        Merged dictionary. If both are None, returns empty dict.
        If one is None, returns the loaded content from the other.
    """
    base = {}
    custom = {}

    if base_path is not None:
        with open(base_path) as f1:
            base = yaml.safe_load(f1) or {}

    if custom_path is not None:
        with open(custom_path) as f2:
            custom = yaml.safe_load(f2) or {}

    return deep_merge(base, custom)


def load_files_to_dict(path_config: Dict[str, str], base_path: str | None = None) -> Dict[str, str]:
    """Loads content from multiple files specified in a configuration dictionary.

    This function iterates through a dictionary where keys are identifiers
    (e.g., 'hyde_prompt') and values are the paths to the corresponding files.
    It reads each file and returns a dictionary mapping the identifier to its content.

    Args:
        path_config: A dictionary where keys are the desired names and
                     values are the paths to the text files.
        base_path: The base directory to resolve relative paths from.
                   If None, it defaults to the directory of the script
                   where this function is called.

    Returns:
        A dictionary mapping the keys from path_config to the string
        content of the corresponding files.

    Raises:
        FileNotFoundError: If a file specified in the path_config cannot be found.
        IOError: If there is an issue reading a file.
    """
    if base_path is None:
        # Get the directory of the file that *calls* this function
        import inspect

        base_path = os.path.dirname(os.path.abspath(inspect.stack()[1].filename))

    loaded_content = {}
    for name, file_path in path_config.items():
        # os.path.join correctly handles if file_path is already an absolute path
        full_path = os.path.join(base_path, file_path)
        with open(full_path, "r", encoding="utf-8") as file:
            loaded_content[name] = file.read()

    return loaded_content
