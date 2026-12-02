"""Security, secret-sanitization, sensitive-mode isolation, and frontend integration tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.logger import app_logger
from app.main import app
from app.services.llm.provider_errors import sanitize_error_text
from app.services.llm.provider_manager import ProviderManager
from app.services.llm.provider_registry import ProviderRegistry
from app.services.llm.providers.base import StandardGenerationRequest

REPO_ROOT = Path(__file__).resolve().parents[2]
client = TestClient(app)

FAKE_SECRETS = {
    "GEMINI_API_KEY": "AIzaSecretLeakGuardTest998877",
    "GROQ_API_KEY": "gsk_SecretLeakGuardTest998877",
    "OPENROUTER_API_KEY": "sk-or-v1-SecretLeakGuardTest998877",
    "ZAI_API_KEY": "zai_SecretLeakGuardTest998877",
    "COHERE_API_KEY": "coh_SecretLeakGuardTest998877",
    "CLOUDFLARE_ACCOUNT_ID": "cf_acct_SecretLeakGuardTest998877",
    "CLOUDFLARE_API_TOKEN": "cf_tok_SecretLeakGuardTest998877",
    "NVIDIA_NIM_API_KEY": "nvapi-SecretLeakGuardTest998877",
}


def test_secrets_never_exposed_in_status_or_provider_endpoints() -> None:
    """/api/v1/status and /api/v1/llm/providers never leak any configured credentials or partial keys."""
    settings = Settings(**FAKE_SECRETS)
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings))

    with (
        patch("app.api.routes.status.get_settings", return_value=settings),
        patch("app.api.routes.status.get_provider_manager", return_value=mgr),
    ):
        r_status = client.get("/api/v1/status")
        r_prov = client.get("/api/v1/llm/providers")

    assert r_status.status_code == 200
    assert r_prov.status_code == 200

    combined_dump = json.dumps(r_status.json()) + json.dumps(r_prov.json())
    for val in FAKE_SECRETS.values():
        assert val not in combined_dump
        assert val[:8] not in combined_dump

    prov_data = r_prov.json()
    assert len(prov_data["providers"]) == 7
    assert "ollama" not in {p["provider"] for p in prov_data["providers"]}
    assert set(prov_data["configured_providers"]) == {
        "gemini",
        "groq",
        "openrouter",
        "zai",
        "cohere",
        "cloudflare",
        "nvidia",
    }


@pytest.mark.anyio
async def test_secrets_never_appear_in_logs_or_sanitized_errors() -> None:
    """Error sanitizer and ProviderManager strip keys/tokens/paths from exceptions and log output."""
    settings = Settings(**FAKE_SECRETS, LLM_FALLBACK_ENABLED=False, LLM_MAX_RETRIES_PER_PROVIDER=0)
    raw_err = (
        f"Authorization: Bearer {FAKE_SECRETS['GROQ_API_KEY']} "
        f"x-goog-api-key: {FAKE_SECRETS['GEMINI_API_KEY']} "
        f"file E:\\Evidentara\\backend\\.env"
    )
    sanitized = sanitize_error_text(raw_err, FAKE_SECRETS.values())
    assert FAKE_SECRETS["GROQ_API_KEY"] not in sanitized
    assert FAKE_SECRETS["GEMINI_API_KEY"] not in sanitized
    assert "E:\\Evidentara" not in sanitized

    captured_logs: list[str] = []
    sink_id = app_logger.add(lambda msg: captured_logs.append(str(msg)), level="DEBUG")
    try:
        def leak_echo_handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                500,
                json={"error": {"message": f"Failed using key {FAKE_SECRETS['GEMINI_API_KEY']}"}},
            )

        clients = {"gemini": httpx.AsyncClient(transport=httpx.MockTransport(leak_echo_handler))}
        mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings, http_clients=clients))
        with pytest.raises(Exception) as exc_info:
            await mgr.generate(
                StandardGenerationRequest(
                    question="Test?",
                    domain="medical",
                    user_prompt="Test?",
                )
            )
        assert FAKE_SECRETS["GEMINI_API_KEY"] not in str(exc_info.value)
    finally:
        app_logger.remove(sink_id)

    all_logs = "\n".join(captured_logs)
    for secret in FAKE_SECRETS.values():
        assert secret not in all_logs


def test_sensitive_mode_switch_disables_all_external_providers() -> None:
    """LLM_EXTERNAL_GENERATION_ENABLED=false isolates sensitive environments from third-party APIs."""
    settings = Settings(**FAKE_SECRETS, LLM_EXTERNAL_GENERATION_ENABLED=False)
    mgr = ProviderManager(settings=settings, registry=ProviderRegistry(settings))
    summary = mgr.get_llm_generation_summary()
    assert summary["external_generation_enabled"] is False
    assert summary["configured_providers"] == []
    for p in summary["providers"]:
        if p["is_external"]:
            assert p["enabled"] is False
            assert p["status"] == "disabled"


def test_env_security_gitignore_and_frontend_no_secrets() -> None:
    """Verify .gitignore protects .env files, .env.example has empty secret placeholders, and frontend has no VITE_* keys."""
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert "backend/.env" in gitignore

    env_example = (REPO_ROOT / "backend" / ".env.example").read_text(encoding="utf-8")
    for key in FAKE_SECRETS:
        assert f"{key}=" in env_example
        # Value after '=' must be blank in .env.example
        line = next(ln for ln in env_example.splitlines() if ln.startswith(f"{key}="))
        assert line.split("=", 1)[1].strip() == ""

    frontend_src = REPO_ROOT / "frontend" / "src"
    forbidden_tokens = [
        "VITE_GEMINI_API_KEY",
        "VITE_GROQ_API_KEY",
        "VITE_OPENROUTER_API_KEY",
        "VITE_ZAI_API_KEY",
        "VITE_COHERE_API_KEY",
        "VITE_CLOUDFLARE_API_TOKEN",
        "VITE_NVIDIA_NIM_API_KEY",
        "x-goog-api-key",
    ]
    for ts_file in frontend_src.rglob("*.ts*"):
        txt = ts_file.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in txt, f"Forbidden secret token {tok} found in {ts_file}"

    frontend_dist = REPO_ROOT / "frontend" / "dist"
    if frontend_dist.is_dir():
        for js_file in frontend_dist.rglob("*.js"):
            bundle_txt = js_file.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden_tokens:
                assert tok not in bundle_txt, f"Forbidden token {tok} found in bundle {js_file}"
            for secret_val in FAKE_SECRETS.values():
                assert secret_val not in bundle_txt


def test_frontend_generation_provenance_and_provider_status_ui() -> None:
    """Frontend displays generation provenance separately from local NLI and shows read-only provider status."""
    bubble_src = (REPO_ROOT / "frontend" / "src" / "components" / "chat" / "MessageBubble.tsx").read_text(
        encoding="utf-8"
    )
    status_src = (REPO_ROOT / "frontend" / "src" / "pages" / "SystemStatus.tsx").read_text(encoding="utf-8")
    aichat_src = (REPO_ROOT / "frontend" / "src" / "pages" / "AIChat.tsx").read_text(encoding="utf-8")

    assert "Generated by:" in bubble_src
    assert "Verified by:" in bubble_src
    assert "generation_metadata" in bubble_src
    assert "Local Medical NLI" in bubble_src
    assert "Local Biomedical NLI" in bubble_src

    assert "Multi-Provider LLM Generation Pool" in status_src
    assert "llm_generation" in status_src
    assert "circuit_state" in status_src
    assert "ollama" not in status_src.lower()

    assert "isGenerationReady" in aichat_src
    assert "primaryProvider" in aichat_src
    assert "ollama" not in aichat_src.lower()


def test_ollama_completely_removed_from_registry_and_config() -> None:
    """Verify Ollama is completely absent from registry, config, and active provider list."""
    from app.services.llm.provider_config import ALL_PROVIDER_IDS

    assert len(ALL_PROVIDER_IDS) == 7
    assert "ollama" not in ALL_PROVIDER_IDS
    reg = ProviderRegistry(Settings(**FAKE_SECRETS))
    assert reg.get("ollama") is None
    assert sorted(reg.all_providers().keys()) == sorted(ALL_PROVIDER_IDS)
    assert not hasattr(Settings(), "OLLAMA_ENABLED")
    assert not hasattr(Settings(), "OLLAMA_BASE_URL")
    assert not hasattr(Settings(), "OLLAMA_MODEL")
