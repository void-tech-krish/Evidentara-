"""Provider registry mapping canonical provider IDs to adapter implementations."""

from __future__ import annotations

import httpx

from app.core.config import Settings
from app.services.llm.provider_config import ALL_PROVIDER_IDS
from app.services.llm.providers.base import BaseLLMProvider
from app.services.llm.providers.cloudflare_provider import CloudflareProvider
from app.services.llm.providers.cohere_provider import CohereProvider
from app.services.llm.providers.gemini_provider import GeminiProvider
from app.services.llm.providers.groq_provider import GroqProvider
from app.services.llm.providers.nvidia_provider import NvidiaProvider
from app.services.llm.providers.openrouter_provider import OpenRouterProvider
from app.services.llm.providers.zai_provider import ZaiProvider

PROVIDER_CLASSES: dict[str, type[BaseLLMProvider]] = {
    "gemini": GeminiProvider,
    "groq": GroqProvider,
    "openrouter": OpenRouterProvider,
    "zai": ZaiProvider,
    "cohere": CohereProvider,
    "cloudflare": CloudflareProvider,
    "nvidia": NvidiaProvider,
}


class ProviderRegistry:
    """Builds and manages configured provider adapter instances."""

    def __init__(
        self,
        settings: Settings,
        http_clients: dict[str, httpx.AsyncClient] | None = None,
    ) -> None:
        self.settings = settings
        clients = http_clients or {}
        self._providers: dict[str, BaseLLMProvider] = {}
        for pid in ALL_PROVIDER_IDS:
            cls = PROVIDER_CLASSES[pid]
            self._providers[pid] = cls(settings=settings, http_client=clients.get(pid))

    def get(self, provider_id: str) -> BaseLLMProvider | None:
        """Return adapter instance by provider_id."""
        return self._providers.get(provider_id.strip().lower())

    def all_providers(self) -> dict[str, BaseLLMProvider]:
        """Return dictionary of all registered provider adapters."""
        return dict(self._providers)

    async def aclose(self) -> None:
        """Close underlying HTTP client pools across all providers."""
        for provider in self._providers.values():
            await provider.aclose()
