"""Local Ollama LLM HTTP client for Evidentara.

Communicates with the local Ollama daemon via REST endpoints (/api/tags and /api/chat).
Provides connection verification, model availability checks, and robust response generation
with Qwen3 thinking control and strict error handling.
"""

from __future__ import annotations

import re
import time
from typing import Any

import requests
from requests.exceptions import ConnectionError as ReqConnectionError
from requests.exceptions import HTTPError, RequestException, Timeout

from config.settings import Settings, get_settings
from src.evidentara.utils.logger import app_logger


class OllamaClientError(Exception):
    """Base exception for Ollama client operations."""


class OllamaConnectionError(OllamaClientError):
    """Raised when the Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when an Ollama API request exceeds the configured timeout."""


class OllamaModelNotFoundError(OllamaClientError):
    """Raised when the requested model is not installed in the local Ollama runtime."""


class OllamaResponseError(OllamaClientError):
    """Raised when Ollama returns an unexpected status code or malformed payload."""


class OllamaClient:
    """Robust HTTP client for interacting with a local Ollama instance."""

    def __init__(
        self,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout: int | None = None,
        enable_thinking: bool | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize the Ollama client with configuration parameters.

        Args:
            base_url: URL of the Ollama server (e.g. http://localhost:11434).
            default_model: Name of the default model (e.g. qwen3:4b).
            timeout: HTTP request timeout in seconds.
            enable_thinking: Whether Qwen3 thinking reasoning output is enabled.
            settings: Optional explicit Settings instance.
        """
        cfg = settings or get_settings()
        self.base_url = (base_url or cfg.OLLAMA_BASE_URL).rstrip("/")
        self.default_model = default_model or cfg.OLLAMA_MODEL
        self.timeout = timeout or cfg.OLLAMA_TIMEOUT
        self.enable_thinking = enable_thinking if enable_thinking is not None else cfg.OLLAMA_ENABLE_THINKING
        self._session = requests.Session()

    def check_connection(self) -> bool:
        """Check whether the local Ollama server is reachable and responding.

        Returns:
            True if Ollama is accessible, False otherwise.
        """
        endpoint = f"{self.base_url}/api/tags"
        try:
            response = self._session.get(endpoint, timeout=min(5, self.timeout))
            if response.status_code == 200:
                app_logger.debug("Ollama daemon is reachable at {url}", url=self.base_url)
                return True
            app_logger.warning(
                "Ollama responded with non-200 status code: {status}",
                status=response.status_code,
            )
            return False
        except (ReqConnectionError, Timeout) as e:
            app_logger.warning(
                "Ollama connection check failed at {url}: {err}",
                url=self.base_url,
                err=str(e),
            )
            return False
        except RequestException as e:
            app_logger.warning("Unexpected error during Ollama connection check: {err}", err=str(e))
            return False

    def list_models(self) -> list[str]:
        """Fetch the list of model names currently installed in Ollama.

        Returns:
            List of model names as reported by /api/tags.

        Raises:
            OllamaConnectionError: If the server is unreachable.
            OllamaTimeoutError: If the request times out.
            OllamaResponseError: If the response cannot be parsed or status is abnormal.
        """
        endpoint = f"{self.base_url}/api/tags"
        try:
            response = self._session.get(endpoint, timeout=min(10, self.timeout))
            response.raise_for_status()
            data = response.json()
            models_data = data.get("models", [])
            model_names: list[str] = [m.get("name", "") for m in models_data if isinstance(m, dict) and m.get("name")]
            app_logger.debug("Retrieved {count} installed models from Ollama", count=len(model_names))
            return model_names
        except ReqConnectionError as e:
            msg = f"Cannot connect to Ollama at {self.base_url}. Ensure the Ollama service is running."
            app_logger.error(msg)
            raise OllamaConnectionError(msg) from e
        except Timeout as e:
            msg = f"Timed out waiting for model list from Ollama after {self.timeout}s."
            app_logger.error(msg)
            raise OllamaTimeoutError(msg) from e
        except HTTPError as e:
            msg = f"Ollama HTTP error during model listing: {e.response.status_code} - {e.response.text}"
            app_logger.error(msg)
            raise OllamaResponseError(msg) from e
        except Exception as e:
            msg = f"Failed to parse Ollama model listing: {e}"
            app_logger.error(msg)
            raise OllamaResponseError(msg) from e

    def check_model_available(self, model_name: str | None = None) -> bool:
        """Check whether a specific model is installed in Ollama.

        Supports matching both full tags (e.g. 'qwen3:4b') and tagged variations
        (e.g. 'qwen3:4b:latest' or 'qwen3:4b').

        Args:
            model_name: Name of the model to check. Defaults to configured model.

        Returns:
            True if the model is installed, False otherwise.
        """
        target = (model_name or self.default_model).strip()
        try:
            installed = self.list_models()
        except OllamaClientError as e:
            app_logger.warning(
                "Unable to check model availability for '{model}': {err}",
                model=target,
                err=str(e),
            )
            return False

        # Match exact name, or name without default ':latest' tag
        target_base = target.split(":")[0] if ":" in target else target
        for m in installed:
            if m == target or m == f"{target}:latest" or m.startswith(f"{target}:"):
                app_logger.info("Configured model '{model}' verified in Ollama.", model=target)
                return True
            # Also check if installed model matches target without tag
            if ":" in m and m.split(":")[0] == target_base and target == m.split(":")[0]:
                return True

        app_logger.warning(
            "Configured model '{model}' is not installed in Ollama. Available: {installed}",
            model=target,
            installed=installed,
        )
        return False

    @staticmethod
    def _strip_thinking_tags(text: str) -> str:
        """Strip embedded reasoning/thinking tags to return only the final assistant answer.

        Handles:
        1. Explicit tags: `<think>...</think>`
        2. Implicit start (where model starts in thought mode and closes with `</think>`): everything up to `</think>`
        3. Unclosed `<think>` tag truncated mid-stream
        """
        if not text:
            return ""
        cleaned = text
        if "</think>" in cleaned:
            cleaned = cleaned.split("</think>", 1)[1]
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL)
        return cleaned.strip()

    def generate_response(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
        stream: bool = False,
        enable_thinking: bool | None = None,
        timeout: int | None = None,
    ) -> str:
        """Generate an answer using Ollama /api/chat endpoint.

        Args:
            prompt: User question or instruction text.
            system_prompt: Optional system prompt to guide response behavior.
            model: Model identifier. Defaults to self.default_model.
            stream: Whether to stream response (strictly False for Phase 1).
            enable_thinking: Whether to permit Qwen3 thinking output.
            timeout: Request timeout in seconds.

        Returns:
            The final assistant answer string (with reasoning tags stripped).

        Raises:
            ValueError: If prompt is empty.
            OllamaConnectionError: If connection fails.
            OllamaTimeoutError: If the request times out.
            OllamaModelNotFoundError: If the model is not found on the server.
            OllamaResponseError: For bad responses or unexpected errors.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        target_model = model or self.default_model
        req_timeout = timeout or self.timeout
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking

        # Build message history
        messages: list[dict[str, str]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        # Payload for Ollama /api/chat
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": stream,
        }

        # Control thinking for Qwen3 if supported
        if not thinking:
            payload["think"] = False

        endpoint = f"{self.base_url}/api/chat"
        app_logger.info(
            "Initiating inference | Model: {model} | Prompt length: {chars} chars | Thinking: {think}",
            model=target_model,
            chars=len(prompt),
            think=thinking,
        )

        start_time = time.perf_counter()
        try:
            response = self._session.post(endpoint, json=payload, timeout=req_timeout)
        except ReqConnectionError as e:
            msg = (
                f"Connection to Ollama failed at {endpoint}. Ensure the Ollama service is running on the host machine."
            )
            app_logger.error(msg)
            raise OllamaConnectionError(msg) from e
        except Timeout as e:
            msg = f"Ollama generation timed out after {req_timeout} seconds."
            app_logger.error(msg)
            raise OllamaTimeoutError(msg) from e
        except RequestException as e:
            msg = f"Network error during Ollama chat request: {e}"
            app_logger.error(msg)
            raise OllamaResponseError(msg) from e

        duration = time.perf_counter() - start_time

        # Check HTTP status
        if response.status_code == 404:
            msg = (
                f"Model '{target_model}' was not found in Ollama (HTTP 404). "
                f"Please ensure '{target_model}' is pulled locally."
            )
            app_logger.error(msg)
            raise OllamaModelNotFoundError(msg)

        if response.status_code != 200:
            msg = f"Ollama request failed with HTTP {response.status_code}: {response.text}"
            app_logger.error(msg)
            raise OllamaResponseError(msg)

        try:
            data = response.json()
        except Exception as e:
            msg = f"Failed to decode Ollama JSON response: {e}"
            app_logger.error(msg)
            raise OllamaResponseError(msg) from e

        # Extract message content
        message_data = data.get("message", {})
        if not isinstance(message_data, dict):
            msg = "Malformed response from Ollama: 'message' field is not an object."
            app_logger.error(msg)
            raise OllamaResponseError(msg)

        raw_content = message_data.get("content", "")
        # Return only the final assistant answer without thinking tags
        final_answer = self._strip_thinking_tags(raw_content)

        app_logger.info(
            "Inference completed | Model: {model} | Duration: {duration:.2f}s | Output length: {out_len} chars",
            model=target_model,
            duration=duration,
            out_len=len(final_answer),
        )
        return final_answer
