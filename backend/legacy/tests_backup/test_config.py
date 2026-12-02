"""Unit tests for Evidentara configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from config.settings import Settings, get_settings


def test_default_settings():
    """Verify default configuration values match Phase 1 requirements."""
    settings = Settings()
    assert settings.APP_NAME == "Evidentara"
    assert settings.APP_ENV in ["development", "testing", "production"]
    assert settings.OLLAMA_BASE_URL.startswith("http://")
    assert not settings.OLLAMA_BASE_URL.endswith("/")
    assert settings.OLLAMA_MODEL == "qwen3:4b"
    assert settings.OLLAMA_TIMEOUT == 180
    assert settings.OLLAMA_ENABLE_THINKING is False
    assert settings.DEFAULT_TOP_K == 5
    assert settings.ENABLE_MEDICAL_DISCLAIMER is True


def test_custom_environment_settings(monkeypatch):
    """Verify settings correctly load and prioritize environment overrides."""
    monkeypatch.setenv("APP_NAME", "Evidentara-Test")
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-custom")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "60")
    monkeypatch.setenv("OLLAMA_ENABLE_THINKING", "true")
    monkeypatch.setenv("DEFAULT_TOP_K", "10")
    monkeypatch.setenv("ENABLE_MEDICAL_DISCLAIMER", "false")

    settings = Settings()
    assert settings.APP_NAME == "Evidentara-Test"
    assert settings.APP_ENV == "testing"
    # Strips trailing slash
    assert settings.OLLAMA_BASE_URL == "http://127.0.0.1:11434"
    assert settings.OLLAMA_MODEL == "qwen3:4b-custom"
    assert settings.OLLAMA_TIMEOUT == 60
    assert settings.OLLAMA_ENABLE_THINKING is True
    assert settings.DEFAULT_TOP_K == 10
    assert settings.ENABLE_MEDICAL_DISCLAIMER is False


def test_path_resolution():
    """Verify data, index, and log paths resolve correctly to Path objects."""
    settings = Settings()
    assert isinstance(settings.DATA_DIR, Path)
    assert isinstance(settings.INDEX_DIR, Path)
    assert isinstance(settings.LOG_DIR, Path)
    assert settings.DATA_DIR.is_absolute()
    assert settings.INDEX_DIR.is_absolute()


def test_validation_error_on_invalid_timeout():
    """Verify validation fails when timeout is not a positive integer."""
    with pytest.raises(ValidationError):
        Settings(OLLAMA_TIMEOUT=0)

    with pytest.raises(ValidationError):
        Settings(OLLAMA_TIMEOUT=-10)


def test_validation_error_on_invalid_top_k():
    """Verify validation fails when DEFAULT_TOP_K is outside valid bounds."""
    with pytest.raises(ValidationError):
        Settings(DEFAULT_TOP_K=0)

    with pytest.raises(ValidationError):
        Settings(DEFAULT_TOP_K=100)


def test_get_settings_caching():
    """Verify get_settings returns the cached singleton."""
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
