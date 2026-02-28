"""Tests for configuration loading and environment overrides."""

import os
from config import load_config, _apply_env_overrides


def test_config_loads_successfully():
    """Config must load without errors and contain required top-level keys."""
    config = load_config()
    assert "project" in config
    assert "data" in config
    assert "churn_model" in config
    assert "recommendations" in config
    assert "api" in config


def test_config_project_version():
    config = load_config()
    assert config["project"]["version"] == "2.0.0"


def test_env_override_numeric():
    """Environment variable should override a numeric config value."""
    config = {"data": {"test_size": 0.2}}
    os.environ["CRIS__DATA__TEST_SIZE"] = "0.3"
    try:
        result = _apply_env_overrides(config, prefix="CRIS")
        assert result["data"]["test_size"] == 0.3
    finally:
        del os.environ["CRIS__DATA__TEST_SIZE"]


def test_env_override_boolean():
    """Environment variable should override a boolean config value."""
    config = {"mlflow": {"enabled": False}}
    os.environ["CRIS__MLFLOW__ENABLED"] = "true"
    try:
        result = _apply_env_overrides(config, prefix="CRIS")
        assert result["mlflow"]["enabled"] is True
    finally:
        del os.environ["CRIS__MLFLOW__ENABLED"]


def test_risk_tiers_present():
    """Risk tier thresholds must be present and correctly ordered."""
    config = load_config()
    tiers = config["recommendations"]["risk_tiers"]
    assert tiers["critical"] > tiers["high"] > tiers["medium"] > tiers["low"]
