"""Application configuration settings for Evidentara Backend.

Loads environment variables with Pydantic Settings.
Paths are resolved relative to the backend project directory, ensuring
true portability across local development and containerized deployment.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Backend project root (e.g. Evidentara/backend/)
BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    """Evidentara FastAPI backend configuration."""

    model_config = SettingsConfigDict(
        env_file=(str(BACKEND_ROOT / ".env"), str(REPO_ROOT / ".env")),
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
        description="Logging level for console and file sinks",
    )

    # Backend Host & Port Configuration
    BACKEND_HOST: str = Field(
        default="127.0.0.1",
        description="Host interface for FastAPI Uvicorn server (use 0.0.0.0 in deployment)",
    )
    BACKEND_PORT: int = Field(
        default=8000,
        ge=1024,
        le=65535,
        description="Port for FastAPI server",
    )

    # CORS Configuration
    CORS_ORIGINS: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
        description="Comma-separated allowed origins for CORS",
    )

    # Multi-Provider External LLM Generation Configuration
    LLM_PRIMARY_PROVIDER: str = Field(
        default="gemini",
        description="Primary LLM provider identifier (gemini, groq, openrouter, zai, cohere, cloudflare, nvidia)",
    )
    LLM_EXTERNAL_GENERATION_ENABLED: bool = Field(
        default=True,
        description="Master switch to enable/disable external third-party LLM API calls (set false for sensitive-data isolation)",
    )
    LLM_FALLBACK_ENABLED: bool = Field(
        default=True,
        description="Whether ordered sequential fallback across configured providers is enabled",
    )
    LLM_FALLBACK_ORDER: str = Field(
        default="groq,openrouter,zai,cohere,cloudflare,nvidia",
        description="Comma-separated fallback order of provider identifiers",
    )
    LLM_FALLBACK_ON_AUTH_ERROR: bool = Field(
        default=False,
        description="Whether authentication/permission errors trigger fallback (false by default to surface misconfiguration)",
    )
    LLM_REQUEST_TIMEOUT_SECONDS: float = Field(
        default=60.0,
        ge=1.0,
        le=600.0,
        description="Default per-request timeout in seconds for external LLM provider calls",
    )
    LLM_TOTAL_DEADLINE_SECONDS: float = Field(
        default=120.0,
        ge=1.0,
        le=900.0,
        description="Overall generation deadline across all retries and fallback attempts",
    )
    LLM_MAX_RETRIES_PER_PROVIDER: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Maximum transient/rate-limit retries per provider within request budget",
    )
    LLM_MAX_TOTAL_ATTEMPTS: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Maximum total generation attempts across primary and fallback providers",
    )
    LLM_MAX_GENERATION_TOKENS: int = Field(
        default=2048,
        ge=64,
        le=32768,
        description="Maximum output tokens requested from generation providers",
    )
    LLM_TEMPERATURE: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for grounded answer generation",
    )
    LLM_MAX_CONCURRENT_PER_PROVIDER: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Maximum concurrent in-flight requests allowed per provider",
    )
    LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = Field(
        default=3,
        ge=1,
        le=50,
        description="Consecutive eligible failures before opening a provider circuit breaker",
    )
    LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = Field(
        default=60.0,
        ge=1.0,
        le=3600.0,
        description="Cooldown seconds before an OPEN provider circuit transitions to HALF_OPEN",
    )
    LLM_LOG_PROMPTS: bool = Field(
        default=False,
        description="Whether to include prompt content in logs (strictly false by default for medical privacy)",
    )

    # Provider 1: Google Gemini API
    GEMINI_ENABLED: bool = Field(default=True, description="Enable Google Gemini provider")
    GEMINI_API_KEY: SecretStr | None = Field(default=None, description="Google Gemini API key (backend-only)")
    GEMINI_MODEL: str = Field(default="gemini-2.5-flash", description="Configured Gemini model identifier")
    GEMINI_BASE_URL: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        description="Google Gemini API base URL",
    )
    GEMINI_TIMEOUT_SECONDS: float | None = Field(default=None, ge=1.0, le=600.0)
    GEMINI_MAX_RETRIES: int | None = Field(default=None, ge=0, le=5)
    GEMINI_CONTEXT_LIMIT_TOKENS: int = Field(default=1048576, ge=1024)

    # Provider 2: GroqCloud
    GROQ_ENABLED: bool = Field(default=True, description="Enable GroqCloud provider")
    GROQ_API_KEY: SecretStr | None = Field(default=None, description="GroqCloud API key (backend-only)")
    GROQ_MODEL: str = Field(default="llama-3.3-70b-versatile", description="Configured Groq model identifier")
    GROQ_BASE_URL: str = Field(
        default="https://api.groq.com/openai/v1",
        description="GroqCloud OpenAI-compatible API base URL",
    )
    GROQ_TIMEOUT_SECONDS: float | None = Field(default=None, ge=1.0, le=600.0)
    GROQ_MAX_RETRIES: int | None = Field(default=None, ge=0, le=5)
    GROQ_CONTEXT_LIMIT_TOKENS: int = Field(default=131072, ge=1024)

    # Provider 3: OpenRouter
    OPENROUTER_ENABLED: bool = Field(default=True, description="Enable OpenRouter provider")
    OPENROUTER_API_KEY: SecretStr | None = Field(default=None, description="OpenRouter API key (backend-only)")
    OPENROUTER_MODEL: str = Field(
        default="meta-llama/llama-3.3-70b-instruct",
        description="Configured OpenRouter model identifier",
    )
    OPENROUTER_BASE_URL: str = Field(
        default="https://openrouter.ai/api/v1",
        description="OpenRouter API base URL",
    )
    OPENROUTER_SITE_URL: str = Field(default="", description="Optional HTTP-Referer header for OpenRouter")
    OPENROUTER_APP_NAME: str = Field(default="Evidentara", description="Optional X-Title header for OpenRouter")
    OPENROUTER_TIMEOUT_SECONDS: float | None = Field(default=None, ge=1.0, le=600.0)
    OPENROUTER_MAX_RETRIES: int | None = Field(default=None, ge=0, le=5)
    OPENROUTER_CONTEXT_LIMIT_TOKENS: int = Field(default=131072, ge=1024)

    # Provider 4: Z.ai GLM API
    ZAI_ENABLED: bool = Field(default=True, description="Enable Z.ai GLM provider")
    ZAI_API_KEY: SecretStr | None = Field(default=None, description="Z.ai API key (backend-only)")
    ZAI_MODEL: str = Field(default="glm-4.7", description="Configured Z.ai GLM model identifier")
    ZAI_BASE_URL: str = Field(
        default="https://api.z.ai/api/paas/v4",
        description="Z.ai GLM API base URL",
    )
    ZAI_TIMEOUT_SECONDS: float | None = Field(default=None, ge=1.0, le=600.0)
    ZAI_MAX_RETRIES: int | None = Field(default=None, ge=0, le=5)
    ZAI_CONTEXT_LIMIT_TOKENS: int = Field(default=128000, ge=1024)

    # Provider 5: Cohere API
    COHERE_ENABLED: bool = Field(default=True, description="Enable Cohere provider")
    COHERE_API_KEY: SecretStr | None = Field(default=None, description="Cohere API key (backend-only)")
    COHERE_MODEL: str = Field(default="command-a-03-2025", description="Configured Cohere model identifier")
    COHERE_BASE_URL: str = Field(
        default="https://api.cohere.com/v2",
        description="Cohere v2 API base URL",
    )
    COHERE_TIMEOUT_SECONDS: float | None = Field(default=None, ge=1.0, le=600.0)
    COHERE_MAX_RETRIES: int | None = Field(default=None, ge=0, le=5)
    COHERE_CONTEXT_LIMIT_TOKENS: int = Field(default=256000, ge=1024)

    # Provider 6: Cloudflare Workers AI
    CLOUDFLARE_ENABLED: bool = Field(default=True, description="Enable Cloudflare Workers AI provider")
    CLOUDFLARE_ACCOUNT_ID: SecretStr | None = Field(
        default=None, description="Cloudflare Account ID (backend-only)"
    )
    CLOUDFLARE_API_TOKEN: SecretStr | None = Field(
        default=None, description="Cloudflare Workers AI API token (backend-only)"
    )
    CLOUDFLARE_MODEL: str = Field(
        default="@cf/meta/llama-3.1-8b-instruct",
        description="Configured Cloudflare Workers AI model identifier",
    )
    CLOUDFLARE_BASE_URL: str = Field(
        default="https://api.cloudflare.com/client/v4",
        description="Cloudflare REST API v4 base URL",
    )
    CLOUDFLARE_TIMEOUT_SECONDS: float | None = Field(default=None, ge=1.0, le=600.0)
    CLOUDFLARE_MAX_RETRIES: int | None = Field(default=None, ge=0, le=5)
    CLOUDFLARE_CONTEXT_LIMIT_TOKENS: int = Field(default=128000, ge=1024)

    # Provider 7: NVIDIA NIM
    NVIDIA_NIM_ENABLED: bool = Field(default=True, description="Enable NVIDIA NIM provider")
    NVIDIA_NIM_API_KEY: SecretStr | None = Field(default=None, description="NVIDIA NIM API key (backend-only)")
    NVIDIA_NIM_MODEL: str = Field(
        default="meta/llama-3.3-70b-instruct",
        description="Configured NVIDIA NIM model identifier",
    )
    NVIDIA_NIM_BASE_URL: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="NVIDIA NIM API base URL",
    )
    NVIDIA_NIM_TIMEOUT_SECONDS: float | None = Field(default=None, ge=1.0, le=600.0)
    NVIDIA_NIM_MAX_RETRIES: int | None = Field(default=None, ge=0, le=5)
    NVIDIA_NIM_CONTEXT_LIMIT_TOKENS: int = Field(default=131072, ge=1024)

    # Storage and Research Directories (Relative to backend/)
    DATA_DIR: Path = Field(
        default=BACKEND_ROOT / "data",
        description="Directory for raw and processed datasets",
    )
    STORAGE_DIR: Path = Field(
        default=BACKEND_ROOT / "storage",
        description="Directory for persistent vector and search indexes",
    )
    INDEX_DIR: Path = Field(
        default=BACKEND_ROOT / "storage" / "indexes",
        description="Directory for retrieval indexes",
    )
    LOG_DIR: Path = Field(
        default=BACKEND_ROOT / "logs",
        description="Directory for runtime log files",
    )
    RESEARCH_DIR: Path = Field(
        default=BACKEND_ROOT / "research",
        description="Directory for research experiments and evaluation",
    )

    # RAG & Verification Parameters (Planned for Phase 2)
    DEFAULT_TOP_K: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Default number of passages retrieved during RAG",
    )

    # Safety and Medical Disclaimers
    ENABLE_MEDICAL_DISCLAIMER: bool = Field(
        default=True,
        description="Enforce medical safety disclaimers",
    )

    # Model Storage & Verification Models (Phase 5.1)
    MODELS_DIR: Path = Field(
        default=BACKEND_ROOT / "storage" / "models",
        description="Directory for local transformer models and checkpoints",
    )
    MEDICAL_NLI_MODEL_ID: str = Field(
        default="ygivenx/modernbert-base-mednli",
        description="Hugging Face model identifier for Medical NLI",
    )
    MEDICAL_NLI_MODEL_PATH: Path = Field(
        default=BACKEND_ROOT / "storage" / "models" / "medical" / "modernbert-base-mednli",
        description="Local directory for ModernBERT MedNLI model files",
    )
    MEDICAL_NLI_BACKEND: Literal["heuristic", "modernbert_mednli"] = Field(
        default="modernbert_mednli",
        description="Default verification backend for medical domain ('heuristic' or 'modernbert_mednli')",
    )
    MEDICAL_NLI_DEVICE: Literal["cpu", "cuda"] = Field(
        default="cpu",
        description="Device to run Medical NLI model on ('cpu' by default to avoid GPU VRAM contention)",
    )
    MEDICAL_NLI_BATCH_SIZE: int = Field(
        default=16,
        ge=1,
        le=128,
        description="Batch size for Medical NLI inference",
    )
    MEDICAL_NLI_MAX_LENGTH: int = Field(
        default=512,
        ge=64,
        le=8192,
        description="Maximum sequence length (tokens) for Medical NLI model",
    )
    MEDICAL_NLI_REQUIRE_CALIBRATION: bool = Field(
        default=True,
        description="Whether confidence calibration is required before marking claims as verified",
    )

    # Biomedical NLI Verification Model (Phase 5.2E)
    BIOMEDICAL_NLI_MODEL_ID: str = Field(
        default="BioNLI-BiomedBERT",
        description="Display model identifier for trained BioNLI-BiomedBERT classifier",
    )
    BIOMEDICAL_NLI_BASE_MODEL_ID: str = Field(
        default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        description="Base Hugging Face model identifier used for fine-tuning",
    )
    BIOMEDICAL_NLI_MODEL_PATH: Path = Field(
        default=BACKEND_ROOT / "storage" / "models" / "biomedical" / "bionli" / "biomedbert-bionli",
        description="Local directory containing fine-tuned BioNLI-BiomedBERT checkpoint files",
    )
    BIOMEDICAL_NLI_BACKEND: Literal["heuristic", "bionli_biomedbert"] = Field(
        default="heuristic",
        description="Default verification backend for biomedical domain ('heuristic' or 'bionli_biomedbert')",
    )
    BIOMEDICAL_NLI_DEVICE: Literal["cpu", "cuda"] = Field(
        default="cpu",
        description="Device to run Biomedical NLI model on (defaults to 'cpu' to avoid GPU VRAM contention)",
    )
    BIOMEDICAL_NLI_BATCH_SIZE: int = Field(
        default=16,
        ge=1,
        le=128,
        description="Batch size for Biomedical NLI inference",
    )
    BIOMEDICAL_NLI_MAX_LENGTH: int = Field(
        default=512,
        ge=64,
        le=512,
        description="Maximum sequence length (tokens) for Biomedical NLI model",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a list of strings."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @field_validator(
        "GEMINI_BASE_URL",
        "GROQ_BASE_URL",
        "OPENROUTER_BASE_URL",
        "ZAI_BASE_URL",
        "COHERE_BASE_URL",
        "CLOUDFLARE_BASE_URL",
        "NVIDIA_NIM_BASE_URL",
    )
    @classmethod
    def normalize_base_url(cls, v: str) -> str:
        """Strip trailing slash from base URL."""
        return v.rstrip("/")

    @field_validator(
        "DATA_DIR",
        "STORAGE_DIR",
        "INDEX_DIR",
        "LOG_DIR",
        "RESEARCH_DIR",
        "MODELS_DIR",
        "MEDICAL_NLI_MODEL_PATH",
        "BIOMEDICAL_NLI_MODEL_PATH",
        mode="before",
    )
    @classmethod
    def resolve_directory_path(cls, v: str | Path) -> Path:
        """Resolve path relative to backend root."""
        path = Path(v)
        if not path.is_absolute():
            return (BACKEND_ROOT / path).resolve()
        return path.resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton instance of application settings."""
    return Settings()
