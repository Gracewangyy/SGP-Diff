"""Load the SGP-Diff configuration and resolve paths within the repository."""

from pathlib import Path

import yaml


CODE = Path(__file__).resolve().parent
PACKAGE = CODE
CONFIG_DIR = CODE / "configs"
DATASETS = ("DRIVE", "FIVES", "H", "R")


def confined(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PACKAGE / path
    path = path.resolve()
    if not path.is_relative_to(PACKAGE):
        raise ValueError(f"Path must be inside {PACKAGE}: {path}")
    return path


def read_config(path):
    location = confined(path)
    if not location.is_relative_to(CONFIG_DIR):
        raise ValueError(f"Configuration must be in {CONFIG_DIR}: {location}")
    if not location.is_file():
        raise ValueError(f"Configuration file is missing: {location}")
    content = yaml.safe_load(location.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"Configuration must be a mapping: {location}")
    return location, content


def merge_config(defaults, overrides):
    merged = dict(defaults)
    for key, value in overrides.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def load(dataset, path=None):
    """Return the dataset config path and its settings overlaid on common defaults."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    location, overrides = read_config(path if path is not None else CONFIG_DIR / f"{dataset.lower()}.yaml")
    if overrides.get("dataset") != dataset:
        raise ValueError(f"Configuration for {dataset} must declare 'dataset: {dataset}': {location}")
    _, defaults = read_config(CONFIG_DIR / "common.yaml")
    return location, merge_config(defaults, overrides)
