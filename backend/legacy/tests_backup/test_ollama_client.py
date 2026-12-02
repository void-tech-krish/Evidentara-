"""Unit tests for the local Ollama HTTP client with mocked responses."""

from unittest.mock import MagicMock, patch

import pytest
from requests.exceptions import ConnectionError as ReqConnectionError
from requests.exceptions import Timeout

from src.evidentara.llm.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
)


@pytest.fixture
def client():
    """Provide a test OllamaClient instance."""
    return OllamaClient(
        base_url="http://localhost:11434",
        default_model="qwen3:4b",
        timeout=10,
        enable_thinking=False,
    )


# -----------------------------------------------------------------------------
# Connection Check Tests
# -----------------------------------------------------------------------------


def test_check_connection_success(client):
    """Verify check_connection returns True when server responds with HTTP 200."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200

    with patch.object(client._session, "get", return_value=mock_resp) as mock_get:
        assert client.check_connection() is True
        mock_get.assert_called_once_with("http://localhost:11434/api/tags", timeout=5)


def test_check_connection_failure_non_200(client):
    """Verify check_connection returns False when server returns an HTTP error code."""
    mock_resp = MagicMock()
    mock_resp.status_code = 503

    with patch.object(client._session, "get", return_value=mock_resp):
        assert client.check_connection() is False


def test_check_connection_failure_network_error(client):
    """Verify check_connection returns False when network connection fails."""
    with patch.object(
        client._session,
        "get",
        side_effect=ReqConnectionError("Connection refused"),
    ):
        assert client.check_connection() is False


def test_check_connection_failure_timeout(client):
    """Verify check_connection returns False when connection times out."""
    with patch.object(client._session, "get", side_effect=Timeout("Timed out")):
        assert client.check_connection() is False


# -----------------------------------------------------------------------------
# Model Listing Tests
# -----------------------------------------------------------------------------


def test_list_models_success(client):
    """Verify list_models extracts model names accurately from JSON response."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "models": [
            {"name": "qwen3:4b", "size": 2497293931},
            {"name": "llama3:8b", "size": 4920739840},
        ]
    }

    with patch.object(client._session, "get", return_value=mock_resp):
        models = client.list_models()
        assert models == ["qwen3:4b", "llama3:8b"]


def test_list_models_empty(client):
    """Verify list_models returns an empty list when no models are present."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"models": []}

    with patch.object(client._session, "get", return_value=mock_resp):
        models = client.list_models()
        assert models == []


def test_list_models_connection_error(client):
    """Verify list_models raises OllamaConnectionError when server is unreachable."""
    with patch.object(
        client._session,
        "get",
        side_effect=ReqConnectionError("Refused"),
    ):
        with pytest.raises(OllamaConnectionError):
            client.list_models()


def test_list_models_timeout_error(client):
    """Verify list_models raises OllamaTimeoutError when request times out."""
    with patch.object(client._session, "get", side_effect=Timeout("Timed out")):
        with pytest.raises(OllamaTimeoutError):
            client.list_models()


# -----------------------------------------------------------------------------
# Model Availability Tests
# -----------------------------------------------------------------------------


def test_check_model_available_found_exact(client):
    """Verify check_model_available returns True for exact model match."""
    with patch.object(client, "list_models", return_value=["qwen3:4b", "llama3:8b"]):
        assert client.check_model_available("qwen3:4b") is True


def test_check_model_available_found_tagged(client):
    """Verify check_model_available matches model with :latest tag."""
    with patch.object(client, "list_models", return_value=["qwen3:4b:latest"]):
        assert client.check_model_available("qwen3:4b") is True


def test_check_model_available_missing(client):
    """Verify check_model_available returns False when model is not installed."""
    with patch.object(client, "list_models", return_value=["mistral:7b"]):
        assert client.check_model_available("qwen3:4b") is False


def test_check_model_available_when_offline(client):
    """Verify check_model_available returns False gracefully if list_models fails."""
    with patch.object(client, "list_models", side_effect=OllamaConnectionError("offline")):
        assert client.check_model_available("qwen3:4b") is False


# -----------------------------------------------------------------------------
# Response Generation Tests
# -----------------------------------------------------------------------------


def test_generate_response_success(client):
    """Verify generate_response parses and returns assistant message content."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3:4b",
        "message": {
            "role": "assistant",
            "content": "Acute myocardial infarction manifests with retrosternal chest pain.",
        },
        "done": True,
    }

    with patch.object(client._session, "post", return_value=mock_resp) as mock_post:
        ans = client.generate_response(
            prompt="What are symptoms of MI?",
            system_prompt="Medical AI Assistant",
        )
        assert ans == "Acute myocardial infarction manifests with retrosternal chest pain."

        # Verify POST payload sent to Ollama
        call_kwargs = mock_post.call_args[1]
        payload = call_kwargs["json"]
        assert payload["model"] == "qwen3:4b"
        assert payload["stream"] is False
        assert payload["think"] is False  # thinking disabled per client configuration
        assert len(payload["messages"]) == 2
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][1]["role"] == "user"


def test_generate_response_strip_thinking_tags(client):
    """Verify generate_response strips embedded <think>...</think> reasoning tags."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3:4b",
        "message": {
            "role": "assistant",
            "content": (
                "<think>\nNeed to consider cardiac necrosis biomarkers.\n"
                "Troponin I is key.\n</think>\n"
                "Troponin is the preferred biomarker for myocardial infarction."
            ),
        },
        "done": True,
    }

    with patch.object(client._session, "post", return_value=mock_resp):
        ans = client.generate_response(prompt="What biomarker detects MI?")
        assert ans == "Troponin is the preferred biomarker for myocardial infarction."
        assert "<think>" not in ans


def test_generate_response_strip_implicit_thinking_start(client):
    """Verify generate_response strips implicit thinking where text begins directly before </think>."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3:4b",
        "message": {
            "role": "assistant",
            "content": (
                "The user is asking about asthma definition...\n"
                "Let's formulate a concise sentence.\n"
                "</think>\n\n"
                "Asthma is a chronic inflammatory condition of the airways."
            ),
        },
        "done": True,
    }

    with patch.object(client._session, "post", return_value=mock_resp):
        ans = client.generate_response(prompt="Define asthma")
        assert ans == "Asthma is a chronic inflammatory condition of the airways."
        assert "</think>" not in ans


def test_generate_response_empty_prompt_raises_value_error(client):
    """Verify generate_response raises ValueError when prompt is empty or whitespace."""
    with pytest.raises(ValueError, match="Prompt must not be empty"):
        client.generate_response(prompt="   ")


def test_generate_response_connection_error(client):
    """Verify generate_response raises OllamaConnectionError when server is offline."""
    with patch.object(
        client._session,
        "post",
        side_effect=ReqConnectionError("Connection refused"),
    ):
        with pytest.raises(OllamaConnectionError):
            client.generate_response(prompt="Valid query")


def test_generate_response_timeout_error(client):
    """Verify generate_response raises OllamaTimeoutError when request times out."""
    with patch.object(client._session, "post", side_effect=Timeout("Timed out")):
        with pytest.raises(OllamaTimeoutError):
            client.generate_response(prompt="Valid query")


def test_generate_response_model_not_found_404(client):
    """Verify generate_response raises OllamaModelNotFoundError on HTTP 404."""
    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.text = "model 'qwen3:4b' not found"

    with patch.object(client._session, "post", return_value=mock_resp):
        with pytest.raises(OllamaModelNotFoundError):
            client.generate_response(prompt="Valid query")


def test_generate_response_server_error_500(client):
    """Verify generate_response raises OllamaResponseError on HTTP 500 error."""
    mock_resp = MagicMock()
    mock_resp.status_code = 500
    mock_resp.text = "Internal server error"

    with patch.object(client._session, "post", return_value=mock_resp):
        with pytest.raises(OllamaResponseError):
            client.generate_response(prompt="Valid query")


def test_generate_response_malformed_json(client):
    """Verify generate_response raises OllamaResponseError when JSON is malformed."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.side_effect = ValueError("Invalid JSON")

    with patch.object(client._session, "post", return_value=mock_resp):
        with pytest.raises(OllamaResponseError):
            client.generate_response(prompt="Valid query")
