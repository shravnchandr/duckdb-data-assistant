import copy
from collections.abc import Mapping

import yaml


def deep_merge(base_dict: dict, custom_dict: dict) -> dict:
    """
    Recursively merges two dictionaries. Keys from custom_dict
    overwrite keys in base_dict. If a key in both is a dictionary,
    it recursively merges them.
    """
    # Deep copies, so changing the merged config never changes either input.
    merged = copy.deepcopy(dict(base_dict))

    for key, value in custom_dict.items():
        # If the key exists in the merged dict and both values are dictionaries,
        # then recursively merge them.
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)  # type:ignore
        # Otherwise, just overwrite or add the key/value from the custom dict.
        else:
            merged[key] = copy.deepcopy(value)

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
