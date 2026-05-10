"""Tests for configuration environment loading and model settings."""
import os

from src.config import SettingsLoader


def test_settings_loader_reads_dotenv_and_legacy_llm_variable_names(monkeypatch):
    """LLM settings should support the .env names used by the local project."""
    monkeypatch.setenv("LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("LLM_MODEL_NAME", "local-civil-model")
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    settings = SettingsLoader(config_name="default").load()

    assert settings.llm.provider == "openai-compatible"
    assert settings.llm.base_url == "http://localhost:8000/v1"
    assert settings.llm.model_name == "local-civil-model"
    assert settings.llm.api_key_env == "LLM_API_KEY"
