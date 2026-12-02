"""Unit tests for the domain answer generator."""

from unittest.mock import MagicMock

import pytest

from app.services.domain.domain_classifier import Domain
from app.services.llm.answer_generator import (
    BIOMEDICAL_SYSTEM_PROMPT,
    MEDICAL_SYSTEM_PROMPT,
    MIXED_SYSTEM_PROMPT,
    PHASE_1_DISCLAIMER,
    AnswerGenerator,
    GenerationResult,
)
from app.utils.exceptions import InvalidDomainError


@pytest.fixture
def mock_client():
    """Provide a mock LLM client for unit tests."""
    client = MagicMock()
    client.default_model = "gemini-2.5-flash"
    client.generate_response.return_value = "Mocked domain response."
    return client


def test_get_system_prompt_medical(mock_client):
    """Verify medical domain retrieves the medical system prompt."""
    generator = AnswerGenerator(client=mock_client)
    prompt = generator.get_system_prompt(Domain.MEDICAL)
    assert prompt == MEDICAL_SYSTEM_PROMPT
    assert "Evidentara Medical AI Assistant" in prompt
    assert "No Invented Citations" in prompt


def test_get_system_prompt_biomedical(mock_client):
    """Verify biomedical domain retrieves the biomedical system prompt."""
    generator = AnswerGenerator(client=mock_client)
    prompt = generator.get_system_prompt(Domain.BIOMEDICAL)
    assert prompt == BIOMEDICAL_SYSTEM_PROMPT
    assert "Evidentara Biomedical AI Assistant" in prompt
    assert "biochemical mechanisms" in prompt


def test_get_system_prompt_mixed(mock_client):
    """Verify mixed domain retrieves the mixed system prompt."""
    generator = AnswerGenerator(client=mock_client)
    prompt = generator.get_system_prompt(Domain.MIXED)
    assert prompt == MIXED_SYSTEM_PROMPT
    assert "Clinical Medicine and Biomedical Sciences" in prompt


def test_get_system_prompt_invalid(mock_client):
    """Verify invalid domain raises InvalidDomainError."""
    generator = AnswerGenerator(client=mock_client)
    with pytest.raises(InvalidDomainError):
        generator.get_system_prompt("astronomy")


def test_generate_answer_medical_success(mock_client):
    """Verify medical answer generation builds valid GenerationResult."""
    generator = AnswerGenerator(client=mock_client)
    result = generator.generate_answer(
        query="What are symptoms of hypertension?",
        domain=Domain.MEDICAL,
    )

    assert isinstance(result, GenerationResult)
    assert result.query == "What are symptoms of hypertension?"
    assert result.domain == Domain.MEDICAL
    assert result.answer == "Mocked domain response."
    assert result.model == "gemini-2.5-flash"
    assert result.is_verified is False
    assert result.disclaimer == PHASE_1_DISCLAIMER
    assert result.duration_seconds >= 0.0

    mock_client.generate_response.assert_called_once_with(
        prompt="What are symptoms of hypertension?",
        system_prompt=MEDICAL_SYSTEM_PROMPT,
        model="gemini-2.5-flash",
        stream=False,
    )


def test_generate_answer_biomedical_success(mock_client):
    """Verify biomedical answer generation builds valid GenerationResult."""
    generator = AnswerGenerator(client=mock_client)
    result = generator.generate_answer(
        query="Explain p53 apoptotic pathway.",
        domain=Domain.BIOMEDICAL,
    )

    assert isinstance(result, GenerationResult)
    assert result.domain == Domain.BIOMEDICAL


def test_generate_answer_empty_query_raises_value_error(mock_client):
    """Verify empty query raises ValueError before calling LLM."""
    generator = AnswerGenerator(client=mock_client)
    with pytest.raises(ValueError, match="Query cannot be empty"):
        generator.generate_answer(query="   ", domain=Domain.MEDICAL)
