"""Application configuration management for Evidentara.

Loads environment variables from .env using Pydantic Settings,
provides strict validation, sensible defaults, and guarantees safety
by preventing exposure of internal configuration secrets.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base project root directory (Evidentara root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Evidentara application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core Application Settings
    APP_NAME: str = Field(
        default="Evidentara",
        description="Application display name",
    )
    APP_ENV: Literal["development", "testing", "production"] = Field(
        default="development",
        description="Current runtime environment",
    )
    LOG_LEVEL: Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging level for console and file handlers",
    )

    # Ollama LLM Configuration
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="Endpoint URL of the local Ollama daemon",
    )
    OLLAMA_MODEL: str = Field(
        default="qwen3:4b",
        description="Name of the shared LLM model loaded in Ollama",
    )
    OLLAMA_TIMEOUT: int = Field(
        default=180,
        ge=1,
        le=1200,
        description="Request timeout in seconds for Ollama API communications",
    )
    OLLAMA_ENABLE_THINKING: bool = Field(
        default=False,
        description="Enable or disable Qwen3 reasoning/thinking output",
    )

    # Storage and Directory Paths
    DATA_DIR: Path = Field(
        default=PROJECT_ROOT / "data",
        description="Root directory for dataset storage",
    )
    INDEX_DIR: Path = Field(
        default=PROJECT_ROOT / "indexes",
        description="Root directory for retrieval indexes",
    )
    LOG_DIR: Path = Field(
        default=PROJECT_ROOT / "logs",
        description="Root directory for system log files",
    )

    # Retrieval Configuration (Planned for Phase 2)
    DEFAULT_TOP_K: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Default number of passages retrieved during RAG inference",
    )

    # Safety and Medical Disclaimers
    ENABLE_MEDICAL_DISCLAIMER: bool = Field(
        default=True,
        description="Whether to mandate scientific and medical disclaimer notices",
    )

    @field_validator("OLLAMA_BASE_URL")
    @classmethod
    def normalize_base_url(cls, v: str) -> str:
        """Strip trailing slash from base URL to ensure clean endpoint paths."""
        return v.rstrip("/")

    @field_validator("DATA_DIR", "INDEX_DIR", "LOG_DIR", mode="before")
    @classmethod
    def resolve_directory_path(cls, v: str | Path) -> Path:
        """Resolve path relative to project root if a relative string or path is supplied."""
        path = Path(v)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        return path.resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton instance of application settings."""
    return Settings()
