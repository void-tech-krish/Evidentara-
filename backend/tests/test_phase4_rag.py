"""Comprehensive Unit & Integration Test Suite for Evidentara Phase 4.

Validates:
- Cross-Encoder reranking, score assignment, and provenance preservation.
- Context token budgeting, Jaccard near-duplicate filtering, and domain partitioning.
- Bracketed citation formatting ([S1], [S2]), invalid tag purging, and <think> stripping.
- Insufficient evidence abstention and domain-specific grounded generation prompts.
- Answer quality and citation metrics (Precision, Hallucination Rate, Token F1).
- FastAPI POST /api/v1/chat endpoint with grounded RAG metadata.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from app.evaluation.answer_metrics import (
    calculate_citation_metrics,
    calculate_token_f1,
)
from app.main import app
from app.pipelines.evidence_selector import (
    estimate_token_count,
    is_near_duplicate,
    select_medical_evidence,
    select_mixed_evidence,
)
from app.retrieval.reranker import rerank_biomedical, rerank_documents, rerank_medical
from app.services.domain.domain_classifier import Domain
from app.services.llm.answer_generator import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    AnswerGenerator,
    GroundedGenerationResult,
)
from app.services.llm.citation_formatter import (
    build_structured_sources,
    prepare_evidence_context,
    strip_model_thinking,
    validate_and_sanitize_citations,
)

test_client = TestClient(app)


# ==============================================================================
# 1. Reranker Tests
# ==============================================================================


def test_rerank_documents_scoring_and_sort():
    """Verify rerank_documents scores and orders candidates descending."""
    candidates = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "text": "Unrelated passage about dermatology.",
            "sparse_score": 5.0,
            "dense_score": 0.8,
            "rrf_score": 0.03,
        },
        {
            "chunk_id": "c2",
            "document_id": "d2",
            "text": "High relevance clinical passage about hypertension treatment.",
            "sparse_score": 4.0,
            "dense_score": 0.7,
            "rrf_score": 0.02,
        },
    ]

    # Mock CrossEncoder predict to return scores: c1 -> -2.5, c2 -> 4.8
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([-2.5, 4.8])

    with patch("app.retrieval.reranker.load_reranker", return_value=mock_model):
        reranked = rerank_documents(
            query="Hypertension treatment guidelines",
            candidates=candidates,
            top_k=2,
        )

        assert len(reranked) == 2
        # c2 should now be first because 4.8 > -2.5
        assert reranked[0]["chunk_id"] == "c2"
        assert reranked[0]["reranker_score"] == 4.8
        assert reranked[0]["rerank_rank"] == 1
        assert reranked[0]["sparse_score"] == 4.0
        assert reranked[0]["dense_score"] == 0.7
        assert reranked[0]["rrf_score"] == 0.02

        assert reranked[1]["chunk_id"] == "c1"
        assert reranked[1]["reranker_score"] == -2.5
        assert reranked[1]["rerank_rank"] == 2


def test_rerank_empty_candidates():
    """Verify reranker gracefully handles empty candidate input."""
    assert rerank_medical(query="Test", candidates=[]) == []
    assert rerank_biomedical(query="Test", candidates=[]) == []


# ==============================================================================
# 2. Evidence Selector Tests
# ==============================================================================


def test_estimate_token_count():
    """Verify token count heuristic."""
    assert estimate_token_count("") == 0
    assert estimate_token_count("one two three four ten") > 0


def test_near_duplicate_detection():
    """Verify Jaccard near-duplicate filter."""
    text1 = "Patients presenting with essential hypertension should be monitored for blood pressure spikes."
    text2 = "Patients presenting with essential hypertension should be monitored for blood pressure spikes frequently."
    text3 = "Genomic sequencing of BRCA1 mutations reveals hereditary breast cancer predispositions."

    assert is_near_duplicate(text2, [text1], threshold=0.80) is True
    assert is_near_duplicate(text3, [text1], threshold=0.80) is False


def test_select_medical_evidence_deduplication():
    """Verify medical evidence selection deduplicates identical or near-identical chunks."""
    candidates = [
        {"chunk_id": "c1", "text": "Beta blockers reduce myocardial oxygen demand in heart failure patients."},
        {"chunk_id": "c1", "text": "Beta blockers reduce myocardial oxygen demand in heart failure patients."},  # duplicate ID
        {"chunk_id": "c2", "text": "Beta blockers reduce myocardial oxygen demand in heart failure patients."},  # duplicate text
        {"chunk_id": "c3", "text": "ACE inhibitors reduce afterload and improve survival in heart failure."},
    ]

    selected = select_medical_evidence(candidates, max_evidence=5)
    assert len(selected) == 2
    assert selected[0]["chunk_id"] == "c1"
    assert selected[1]["chunk_id"] == "c3"


def test_select_mixed_evidence_partitioning():
    """Verify select_mixed_evidence balances domains and preserves provenance."""
    med_candidates = [
        {"chunk_id": "m1", "text": "Clinical guideline on hypertension diagnosis and stage classification.", "domain": "medical"},
        {"chunk_id": "m2", "text": "Clinical trial results for metformin glycemic control in diabetes mellitus.", "domain": "medical"},
        {"chunk_id": "m3", "text": "Emergency triage protocol for acute ischemic stroke and thrombolysis.", "domain": "medical"},
    ]
    bio_candidates = [
        {"chunk_id": "b1", "text": "CRISPR Cas9 genomic editing mechanisms in human stem cell models.", "domain": "biomedical"},
        {"chunk_id": "b2", "text": "Apoptosis induction via p53 phosphorylation and BAX transcription activation.", "domain": "biomedical"},
        {"chunk_id": "b3", "text": "Structural crystallography of G-protein coupled receptors during ligand binding.", "domain": "biomedical"},
    ]

    selected = select_mixed_evidence(
        medical_candidates=med_candidates,
        biomedical_candidates=bio_candidates,
        max_per_domain=2,
        max_total_tokens=2000,
    )

    # Should take at most 2 from medical and 2 from biomedical
    med_count = sum(1 for s in selected if s["domain"] == "medical")
    bio_count = sum(1 for s in selected if s["domain"] == "biomedical")
    assert med_count == 2
    assert bio_count == 2
    assert len(selected) == 4


# ==============================================================================
# 3. Citation Formatter Tests
# ==============================================================================


def test_prepare_evidence_context():
    """Verify evidence context formatting assigns sequential tags."""
    passages = [
        {"chunk_id": "c1", "title": "Hypertension Study", "text": "First passage content."},
        {"chunk_id": "c2", "title": "Diabetes Overview", "text": "Second passage content."},
    ]

    context, source_map = prepare_evidence_context(passages)
    assert "[S1]" in context
    assert "Title: Hypertension Study" in context
    assert "[S2]" in context
    assert "Title: Diabetes Overview" in context
    assert "S1" in source_map
    assert "S2" in source_map
    assert source_map["S1"]["chunk_id"] == "c1"
    assert source_map["S2"]["chunk_id"] == "c2"


def test_strip_model_thinking():
    """Verify stripping of model internal chain-of-thought tags."""
    raw = "<think>\nThinking about clinical implications...\nLet's check [S1].\n</think>\nHypertension is elevated blood pressure [S1]."
    cleaned = strip_model_thinking(raw)
    assert "<think>" not in cleaned
    assert "Thinking about" not in cleaned
    assert cleaned.strip() == "Hypertension is elevated blood pressure [S1]."


def test_validate_and_sanitize_citations():
    """Verify hallucinated citations are purged while valid citations are preserved."""
    source_map = {
        "S1": {"chunk_id": "c1"},
        "S2": {"chunk_id": "c2"},
    }

    # Model cited valid [S1] and hallucinated [S9] and [S42]
    raw_answer = "Hypertension requires lifestyle modification [S1] and drug therapy [S9]. Monitoring is key [S42]."
    sanitized, valid, invalid = validate_and_sanitize_citations(raw_answer, source_map)

    assert "[S1]" in sanitized
    assert "[S9]" not in sanitized
    assert "[S42]" not in sanitized
    assert valid == ["S1"]
    assert invalid == ["S9", "S42"]


def test_build_structured_sources():
    """Verify building of structured source items with cited flag."""
    source_map = {
        "S1": {
            "source_id": "S1",
            "domain": "medical",
            "title": "Clinical Trial A",
            "source_name": "NIH",
            "source_url": "https://example.com/trial",
            "pmid": None,
            "chunk_id": "c1",
            "snippet": "Trial snippet.",
        },
        "S2": {
            "source_id": "S2",
            "domain": "biomedical",
            "title": "Genomic Paper B",
            "source_name": "PubMed",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/12345678/",
            "pmid": "12345678",
            "chunk_id": "c2",
            "snippet": "Paper snippet.",
        },
    }

    # Only S1 was cited
    sources = build_structured_sources(cited_ids=["S1"], source_map=source_map)
    assert len(sources) == 1
    assert sources[0]["source_id"] == "S1"
    assert sources[0]["chunk_id"] == "c1"


# ==============================================================================
# 4. Answer Generator & Grounded Prompts Tests
# ==============================================================================


def test_insufficient_evidence_abstention():
    """Verify answer generator abstains with standard message when zero evidence is passed."""
    generator = AnswerGenerator()
    result = generator.generate_grounded_answer(
        query="What is the cure for stage 4 glioblastoma?",
        domain=Domain.MEDICAL,
        evidence=[],
    )

    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.retrieval_status == "insufficient_evidence"
    assert result.pipeline_status == "abstained"
    assert result.sources == []
    assert result.is_verified is False
    assert result.verification_status == "not_implemented"


def test_generate_grounded_answer_with_mocked_llm():
    """Verify complete grounded generation workflow with citation sanitization."""
    mock_client = MagicMock()
    mock_client.default_model = "gemini-2.5-flash"
    mock_client.generate_response.return_value = (
        "<think>Processing evidence</think>\n"
        "Patients with hypertension benefit from lifestyle changes [S1]. "
        "Unproven claims should not be cited [S99]."
    )

    generator = AnswerGenerator(client=mock_client)
    evidence = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "title": "Hypertension Guidelines",
            "domain": "medical",
            "text": "Lifestyle changes including diet and exercise lower blood pressure.",
            "source_url": "https://nih.gov/hyp",
        }
    ]

    result = generator.generate_grounded_answer(
        query="How to manage high blood pressure?",
        domain=Domain.MEDICAL,
        evidence=evidence,
    )

    assert isinstance(result, GroundedGenerationResult)
    assert "<think>" not in result.answer
    assert "[S1]" in result.answer
    assert "[S99]" not in result.answer
    assert result.cited_source_ids == ["S1"]
    assert result.invalid_cited_ids == ["S99"]
    assert result.retrieval_status == "success"
    assert result.is_verified is False
    assert result.verification_status == "not_implemented"


# ==============================================================================
# 5. Answer Metrics Tests
# ==============================================================================


def test_calculate_token_f1():
    """Verify precision, recall, and F1 token overlap calculation."""
    pred = "Metformin is the primary drug for diabetes."
    gold = "Metformin is used as primary treatment for type 2 diabetes mellitus."

    scores = calculate_token_f1(pred, gold)
    assert 0.0 < scores["precision"] <= 1.0
    assert 0.0 < scores["recall"] <= 1.0
    assert 0.0 < scores["f1"] <= 1.0


def test_calculate_citation_metrics():
    """Verify calculation of citation precision and hallucination rate."""
    answer = "Claim A [S1], Claim B [S2], and false claim C [S9]."
    available = ["[S1]", "[S2]"]

    metrics = calculate_citation_metrics(answer, available)
    assert metrics["has_citations"] is True
    assert metrics["total_citations"] == 3
    assert metrics["valid_citations_count"] == 2
    assert metrics["invalid_citations_count"] == 1
    assert metrics["citation_precision"] == round(2 / 3, 4)
    assert metrics["citation_hallucination_rate"] == round(1 / 3, 4)
    assert metrics["evidence_coverage"] == 1.0


# ==============================================================================
# 6. FastAPI POST /api/v1/chat Route Tests
# ==============================================================================


def test_chat_route_grounded_rag_success():
    """Verify POST /api/v1/chat endpoint returns structured sources and unverified notice."""
    mock_result = GroundedGenerationResult(
        query="What is the function of p53?",
        domain=Domain.BIOMEDICAL,
        answer="p53 acts as a tumor suppressor protein [S1].",
        model="gemini-2.5-flash",
        sources=[
            {
                "source_id": "[S1]",
                "domain": "biomedical",
                "title": "TP53 Overview",
                "source_url": "https://pubmed.ncbi.nlm.nih.gov/98765432/",
                "pmid": "98765432",
                "chunk_id": "bio_chunk_1",
                "document_id": "bio_doc_1",
                "reranker_score": 0.942,
                "snippet": "TP53 encodes a tumor suppressor...",
                "cited": True,
            }
        ],
        cited_source_ids=["[S1]"],
        invalid_cited_ids=[],
        duration_seconds=1.25,
        is_verified=False,
        verification_status="not_implemented",
        retrieval_status="grounded",
        pipeline_status="rag_grounded",
    )

    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_grounded_answer",
        return_value=mock_result,
    ):
        response = test_client.post(
            "/api/v1/chat",
            json={
                "question": "What is the function of p53?",
                "domain": "biomedical",
                "enable_rag": True,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["question"] == "What is the function of p53?"
        assert data["domain"] == "biomedical"
        assert "[S1]" in data["answer"]
        assert data["evidence_verified"] is False
        assert data["verification_status"] == "not_implemented"
        assert data["retrieval_status"] == "grounded"
        assert len(data["sources"]) == 1
        assert data["sources"][0]["source_id"] == "[S1]"
        assert data["sources"][0]["pmid"] == "98765432"
        assert data["sources"][0]["reranker_score"] == 0.942
        assert data["sources"][0]["cited"] is True


def test_chat_route_abstention():
    """Verify POST /api/v1/chat returns abstention status when evidence is insufficient."""
    mock_result = GroundedGenerationResult(
        query="Random nonexistent medicine XYZ?",
        domain=Domain.MEDICAL,
        answer=INSUFFICIENT_EVIDENCE_MESSAGE,
        model="gemini-2.5-flash",
        sources=[],
        cited_source_ids=[],
        invalid_cited_ids=[],
        duration_seconds=0.45,
        is_verified=False,
        verification_status="not_implemented",
        retrieval_status="insufficient_evidence",
        pipeline_status="abstained",
    )

    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_grounded_answer",
        return_value=mock_result,
    ):
        response = test_client.post(
            "/api/v1/chat",
            json={
                "question": "Random nonexistent medicine XYZ?",
                "domain": "medical",
                "enable_rag": True,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
        assert data["retrieval_status"] == "insufficient_evidence"
        assert data["pipeline_status"] == "abstained"
        assert data["sources"] == []
