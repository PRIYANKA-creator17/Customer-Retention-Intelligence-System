"""Configuration loader with environment variable override support.

Override any setting via environment variables using the pattern:
    CRIS__<SECTION>__<KEY>=value

Examples:
    CRIS__DATA__TEST_SIZE=0.3
    CRIS__CHURN_MODEL__CV_FOLDS=10
    CRIS__API__PORT=9000
    CRIS__MLFLOW__ENABLED=true
"""

import os
import yaml
from pathlib import Path
from copy import deepcopy

CONFIG_DIR = Path(__file__).parent
PROJECT_ROOT = CONFIG_DIR.parent


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base dict."""
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _coerce_type(value: str, existing):
    """Coerce string env value to match the type of the existing config value."""
    if isinstance(existing, bool):
        return value.lower() in ("true", "1", "yes")
    elif isinstance(existing, int):
        return int(value)
    elif isinstance(existing, float):
        return float(value)
    elif isinstance(existing, list):
        return [v.strip() for v in value.split(",")]
    return value


def _apply_env_overrides(config: dict, prefix: str = "CRIS") -> dict:
    """Override config values from environment variables.

    Pattern: CRIS__SECTION__KEY=value (double underscore as separator).
    Supports arbitrary nesting depth.
    """
    env_prefix = f"{prefix}__"
    for key, value in os.environ.items():
        if not key.startswith(env_prefix):
            continue

        parts = key[len(env_prefix):].lower().split("__")
        if len(parts) < 2:
            continue

        # Navigate to the target nested dict
        target = config
        for part in parts[:-1]:
            if part in target and isinstance(target[part], dict):
                target = target[part]
            else:
                target = None
                break

        if target is None:
            continue

        final_key = parts[-1]
        if final_key in target:
            target[final_key] = _coerce_type(value, target[final_key])

    return config


def load_config(config_path: str = None) -> dict:
    """Load YAML configuration with environment variable overrides."""
    if config_path is None:
        config_path = CONFIG_DIR / "settings.yaml"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    config = _apply_env_overrides(config)
    return config


settings = load_config()
