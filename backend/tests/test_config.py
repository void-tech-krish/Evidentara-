"""Unit tests for Evidentara configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings


def test_default_settings():
    """Verify default configuration values match requirements."""
    settings = Settings()
    assert settings.APP_NAME == "Evidentara"
    assert settings.APP_ENV in ["development", "testing", "production"]
    assert settings.LLM_PRIMARY_PROVIDER in {
        "gemini",
        "groq",
        "openrouter",
        "zai",
        "cohere",
        "cloudflare",
        "nvidia",
    }
    assert not hasattr(settings, "OLLAMA_ENABLED")
    assert not hasattr(settings, "OLLAMA_BASE_URL")
    assert not hasattr(settings, "OLLAMA_MODEL")
    assert settings.LLM_FALLBACK_ENABLED is True
    assert settings.LLM_REQUEST_TIMEOUT_SECONDS > 0
    assert settings.DEFAULT_TOP_K == 5
    assert settings.ENABLE_MEDICAL_DISCLAIMER is True
    assert "http://localhost:5173" in settings.cors_origins_list


def test_custom_environment_settings(monkeypatch):
    """Verify settings correctly load and prioritize environment overrides."""
    monkeypatch.setenv("APP_NAME", "Evidentara-Test")
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("LLM_PRIMARY_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("DEFAULT_TOP_K", "10")
    monkeypatch.setenv("ENABLE_MEDICAL_DISCLAIMER", "false")
    monkeypatch.setenv("CORS_ORIGINS", "http://example.com, https://evidentara.org")

    settings = Settings()
    assert settings.APP_NAME == "Evidentara-Test"
    assert settings.APP_ENV == "testing"
    assert settings.LLM_PRIMARY_PROVIDER == "groq"
    assert settings.GROQ_MODEL == "llama-3.1-8b-instant"
    assert settings.LLM_REQUEST_TIMEOUT_SECONDS == 45
    assert settings.DEFAULT_TOP_K == 10
    assert settings.ENABLE_MEDICAL_DISCLAIMER is False
    assert "https://evidentara.org" in settings.cors_origins_list


def test_path_resolution():
    """Verify data, storage, index, and log paths resolve correctly to Path objects inside backend."""
    settings = Settings()
    assert isinstance(settings.DATA_DIR, Path)
    assert isinstance(settings.STORAGE_DIR, Path)
    assert isinstance(settings.INDEX_DIR, Path)
    assert isinstance(settings.LOG_DIR, Path)
    assert isinstance(settings.RESEARCH_DIR, Path)
    assert settings.DATA_DIR.is_absolute()
    assert settings.INDEX_DIR.is_absolute()
    assert "backend" in str(settings.DATA_DIR)


def test_validation_error_on_invalid_timeout():
    """Verify validation fails when timeout is not a positive value."""
    with pytest.raises(ValidationError):
        Settings(LLM_REQUEST_TIMEOUT_SECONDS=0)

    with pytest.raises(ValidationError):
        Settings(LLM_REQUEST_TIMEOUT_SECONDS=-10)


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
