"""Tests for multi-format citation parsing, source binding, API preservation, and score integrity.

Includes Phase 5 regression tests for the dangling post-sentence citation back-assignment fix:
  "AIDS is caused by HIV. [S1, S2, S3, S4]"  →  C1.source_ids == ['[S1]', '[S2]', '[S3]', '[S4]']
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.domain.domain_classifier import Domain
from app.services.llm.answer_generator import AnswerGenerator
from app.services.llm.citation_formatter import (
    build_structured_sources,
    extract_cited_source_ids,
    prepare_evidence_context,
    validate_and_sanitize_citations,
)
from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.claim_extractor import (
    ClaimExtractor,
    extract_citation_tags,
    strip_citation_tags,
)
from app.verification.medical_verifier import MedicalVerifier
from app.verification.schemas import ClaimVerificationStatus
from app.verification.verification_engine import VerificationEngine

client = TestClient(app)


def test_citation_tag_parsing_all_formats_and_non_citation_brackets() -> None:
    """Supports single, adjacent, comma-separated, and multi-space citations while ignoring prose brackets."""
    assert extract_citation_tags("Claim one [S1].") == ["[S1]"]
    assert extract_citation_tags("Claim two [S1][S2].") == ["[S1]", "[S2]"]
    assert extract_citation_tags("It is caused by HIV, which attacks and weakens the body's immune system [S1, S2].") == [
        "[S1]",
        "[S2]",
    ]
    assert extract_citation_tags("Supported by multiple studies [S1, S2, S3].") == ["[S1]", "[S2]", "[S3]"]
    assert extract_citation_tags("Spaced format [S1,   S2,  S4].") == ["[S1]", "[S2]", "[S4]"]

    # Documented syntax excludes internal spaces like [S 2] and arbitrary bracketed biomedical text
    assert extract_citation_tags("Malformed spacing [S1, S 2] and text [Stage 2] [SARS-CoV-2].") == []
    assert strip_citation_tags("Immune attack [S1, S2] in [Stage 2] patients.") == "Immune attack in [Stage 2] patients."


def test_duplicate_citation_markers_deduplicated_preserving_order() -> None:
    """Duplicate markers within a sentence or bracket block collapse without losing order."""
    assert extract_citation_tags("Drug X lowers BP [S2, S1, S2] in adults [S1].") == ["[S2]", "[S1]"]
    assert extract_cited_source_ids("Drug X lowers BP [S2, S1, S2] in adults [S1].") == ["S2", "S1"]


def test_clean_hypothesis_strips_multi_citations_for_nli() -> None:
    """HIV multi-citation claim strips [S1, S2] from hypothesis while binding both sources."""
    extractor = ClaimExtractor()
    claims = extractor.extract_claims(
        "It is caused by HIV, which attacks and weakens the body's immune system [S1, S2].",
        domain="medical",
    )
    assert len(claims) == 1
    assert claims[0].source_ids == ["[S1]", "[S2]"]
    assert "[S1" not in claims[0].claim_text
    assert claims[0].claim_text == "It is caused by HIV, which attacks and weakens the body's immune system."


def test_compound_claim_decomposition_inherits_comma_separated_citations() -> None:
    """Atomic child claims decomposed from a compound sentence inherit [S1, S2] cleanly."""
    extractor = ClaimExtractor()
    text = "Insulin lowers blood glucose levels and promotes glycogen synthesis [S1, S2, S3]."
    claims = extractor.extract_claims(text, domain="biomedical")
    assert len(claims) == 2
    for c in claims:
        assert c.source_ids == ["[S1]", "[S2]", "[S3]"]
        assert "[S1" not in c.claim_text


def test_citation_formatter_sanitization_and_full_snippet_preservation() -> None:
    """Sanitizer removes unknown IDs inside comma lists and preserves full snippets in structured sources."""
    passages = [
        {"chunk_id": "c1", "document_id": "d1", "title": "HIV Overview", "text": "A" * 350, "reranker_score": 0.91},
        {"chunk_id": "c2", "document_id": "d2", "title": "Immune Function", "text": "B" * 320, "reranker_score": 0.84},
    ]
    _, source_map = prepare_evidence_context(passages)
    assert len(source_map["S1"]["snippet"]) == 350

    raw = "It is caused by HIV [S1, S9] and weakens immunity [S2]."
    sanitized, valid, invalid = validate_and_sanitize_citations(raw, source_map)
    assert valid == ["S1", "S2"]
    assert invalid == ["S9"]
    assert "[S1]" in sanitized
    assert "[S9]" not in sanitized
    assert "[S2]" in sanitized

    structured = build_structured_sources(valid, source_map)
    assert len(structured) == 2
    assert structured[0]["snippet"] == "A" * 350
    assert structured[0]["cited"] is True
    assert structured[0]["reranker_score"] == 0.91

    # Unbound fallback retains passages marked cited=False
    unbound = build_structured_sources([], source_map, fallback_to_all=True)
    assert len(unbound) == 2
    assert all(src["cited"] is False for src in unbound)


def test_missing_and_invalid_citations_rejected_without_fake_scores() -> None:
    """Uncited and unknown-source claims fail safely with raw_score=None rather than fabricated 0.0."""
    med_v = MedicalVerifier(backend="heuristic")
    bio_v = BiomedicalVerifier(backend="heuristic")
    engine = VerificationEngine(medical_verifier=med_v, biomedical_verifier=bio_v)

    sources = [
        {"source_id": "[S1]", "domain": "medical", "title": "AIDS", "snippet": "AIDS is caused by HIV."},
    ]
    res = engine.verify_answer_claims(
        answer=(
            "It is caused by HIV [S1, S99]. "
            "No citations exist for this assertion."
        ),
        domain="medical",
        sources=sources,
    )
    assert res.evidence_verified is False
    c1, c2 = res.claims[0], res.claims[1]
    assert c1.source_ids == ["[S1]", "[S99]"]
    assert c1.invalid_source_ids == ["[S99]"]
    assert len(c1.evidence_sources) == 1

    assert c2.source_ids == []
    assert c2.status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
    assert c2.raw_score is None
    assert c2.raw_logits is None

    empty_med = med_v.verify_medical_claim("", "Some passage", "[S1]")
    assert empty_med.raw_score is None
    assert empty_med.raw_logits is None

    empty_bio = bio_v.verify_biomedical_claim("Claim", "", "[S1]")
    assert empty_bio.raw_score is None
    assert empty_bio.raw_logits is None


def test_verify_and_chat_api_preserve_comma_citations_and_uncalibrated_flags() -> None:
    """POST /api/v1/verify and AnswerGenerator bind [S1, S2], pass full snippets, and keep safety flags."""
    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_med_model = MagicMock()
    mock_med_model.predict_pair.return_value = {
        "label": "entailment",
        "raw_score": 2.6917,
        "raw_logits": {"entailment": 2.6917, "neutral": -1.0792, "contradiction": -1.9881},
        "uncalibrated_probabilities": {"entailment": 0.9687, "neutral": 0.0223, "contradiction": 0.009},
        "confidence": None,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "model_name": "ygivenx/modernbert-base-mednli",
        "latency_ms": 14.5,
    }
    med_v._nli_model = mock_med_model

    with patch("app.api.routes.verification.load_medical_verifier", return_value=med_v):
        resp = client.post(
            "/api/v1/verify",
            json={
                "answer": "It is caused by HIV, which attacks and weakens the body's immune system [S1, S2].",
                "domain": "medical",
                "sources": [
                    {
                        "source_id": "S1",
                        "domain": "medical",
                        "title": "AIDS Overview",
                        "snippet": "AIDS is caused by the human immunodeficiency virus (HIV), which attacks and weakens the body's immune system.",
                    },
                    {
                        "source_id": "S2",
                        "domain": "medical",
                        "title": "HIV Mechanism",
                        "snippet": "HIV weakens the immune system by destroying CD4+ T cells.",
                    },
                ],
            },
        )
    assert resp.status_code == 200
    v_data = resp.json()
    assert v_data["total_claims"] == 1
    assert v_data["evidence_verified"] is False
    assert v_data["claims"][0]["status"] == "supported"
    assert v_data["claims"][0]["source_ids"] == ["[S1]", "[S2]"]
    assert len(v_data["claims"][0]["evidence_sources"]) == 2
    assert v_data["claims"][0]["evidence_sources"][0]["raw_score"] == 2.6917
    assert v_data["claims"][0]["evidence_sources"][0]["calibrated"] is False
    assert v_data["claims"][0]["evidence_sources"][0]["confidence"] is None

    mock_client = MagicMock()
    mock_client.default_model = "gemini-2.5-flash"
    mock_client.generate_response.return_value = (
        "It is caused by HIV, which attacks and weakens the body's immune system [S1, S2]."
    )
    gen = AnswerGenerator(client=mock_client)
    res = gen.generate_grounded_answer(
        query="What causes AIDS?",
        domain=Domain.MEDICAL,
        evidence=[
            {
                "chunk_id": "med_1",
                "document_id": "doc_1",
                "domain": "medical",
                "title": "AIDS",
                "text": "X " * 150 + "AIDS is caused by HIV, which attacks and weakens the body's immune system.",
                "reranker_score": 0.99,
            },
            {
                "chunk_id": "med_2",
                "document_id": "doc_2",
                "domain": "medical",
                "title": "HIV Immunology",
                "text": "HIV attacks and weakens the immune system over time.",
                "reranker_score": 0.95,
            },
        ],
    )
    assert res.cited_source_ids == ["S1", "S2"]
    assert len(res.sources) == 2
    assert res.sources[0]["cited"] is True
    assert "AIDS is caused by HIV" in res.sources[0]["snippet"]


# ---------------------------------------------------------------------------
# Phase 5 Regression — Dangling post-sentence citation back-assignment
# ---------------------------------------------------------------------------


def test_dangling_post_sentence_citation_backassigned_to_preceding_claim() -> None:
    """AIDS example: 'claim. [S1, S2, S3, S4]' — citations must bind to C1, not be discarded."""
    extractor = ClaimExtractor()
    claims = extractor.extract_claims(
        "AIDS is caused by the human immunodeficiency virus (HIV). [S1, S2, S3, S4]",
        domain="medical",
    )
    assert len(claims) == 1, "Should produce exactly 1 claim"
    assert claims[0].source_ids == ["[S1]", "[S2]", "[S3]", "[S4]"], (
        "Back-assigned citations must bind to the preceding claim"
    )
    assert "[S1" not in claims[0].claim_text, "Citation tags must be stripped from claim text"


def test_dangling_citation_not_lost_when_preceding_claim_has_inline_citations() -> None:
    """'claim [S1, S2]. [S3, S4]' — dangling [S3, S4] merged into C1 (no duplicate [S1] or [S2])."""
    extractor = ClaimExtractor()
    claims = extractor.extract_claims(
        "Qsymia contains phentermine and topiramate [S1, S2]. [S3, S4]",
        domain="biomedical",
    )
    assert len(claims) == 1
    assert "[S1]" in claims[0].source_ids
    assert "[S2]" in claims[0].source_ids
    assert "[S3]" in claims[0].source_ids
    assert "[S4]" in claims[0].source_ids
    # No duplicates
    assert len(claims[0].source_ids) == 4


def test_pure_citation_block_without_prior_claim_does_not_crash() -> None:
    """A pure citation block at the very start of text with no prior claim is silently skipped."""
    extractor = ClaimExtractor()
    claims = extractor.extract_claims("[S1, S2, S3]", domain="medical")
    assert claims == [], "Pure leading citation block with no prose should yield no claims"


def test_inline_citation_before_period_binds_correctly() -> None:
    """Inline citations placed before the period (correct format) must bind without back-assignment."""
    extractor = ClaimExtractor()
    claims = extractor.extract_claims(
        "AIDS is caused by HIV [S1, S2, S3, S4].",
        domain="medical",
    )
    assert len(claims) == 1
    assert claims[0].source_ids == ["[S1]", "[S2]", "[S3]", "[S4]"]


def test_multi_claim_dangling_citations_back_assign_only_to_preceding_claim() -> None:
    """Multi-sentence text: each dangling block back-assigns only to its immediately preceding claim."""
    extractor = ClaimExtractor()
    text = (
        "HIV is a retrovirus [S1]. "
        "It depletes CD4 T cells. [S2, S3] "
        "AIDS is the final stage of HIV infection [S4]."
    )
    claims = extractor.extract_claims(text, domain="medical")
    # Should have 3 claims
    assert len(claims) == 3
    c1, c2, c3 = claims
    assert "[S1]" in c1.source_ids
    # Dangling [S2, S3] must be back-assigned to C2 ("It depletes CD4 T cells.")
    assert "[S2]" in c2.source_ids
    assert "[S3]" in c2.source_ids
    # C3 has its own inline citation
    assert "[S4]" in c3.source_ids
    # Cross-contamination guard: C1 must not receive [S2] or [S3]
    assert "[S2]" not in c1.source_ids
    assert "[S3]" not in c1.source_ids


def test_verification_engine_aids_dangling_citation_routes_to_nli() -> None:
    """End-to-end: AIDS answer with post-sentence [S1,S2,S3,S4] must call NLI, not INSUFFICIENT_EVIDENCE."""
    med_v = MedicalVerifier(backend="heuristic")
    bio_v = BiomedicalVerifier(backend="heuristic")
    engine = VerificationEngine(medical_verifier=med_v, biomedical_verifier=bio_v)

    sources = [
        {
            "source_id": "S1",
            "domain": "medical",
            "title": "AIDS Overview",
            "snippet": "AIDS is caused by the human immunodeficiency virus (HIV).",
        },
        {
            "source_id": "S2",
            "domain": "medical",
            "title": "HIV Biology",
            "snippet": "HIV is a lentivirus that primarily infects CD4 T cells.",
        },
        {
            "source_id": "S3",
            "domain": "medical",
            "title": "Immunodeficiency",
            "snippet": "HIV destroys CD4+ T cells, causing immunodeficiency.",
        },
        {
            "source_id": "S4",
            "domain": "medical",
            "title": "AIDS Definition",
            "snippet": "AIDS is the advanced stage of HIV infection.",
        },
    ]
    res = engine.verify_answer_claims(
        answer="AIDS is caused by the human immunodeficiency virus (HIV). [S1, S2, S3, S4]",
        domain="medical",
        sources=sources,
    )
    assert res.total_claims == 1, "Should extract exactly 1 claim"
    c1 = res.claims[0]
    # Must have citations bound — not INSUFFICIENT_EVIDENCE due to uncited claim
    assert c1.source_ids == ["[S1]", "[S2]", "[S3]", "[S4]"]
    assert c1.status != ClaimVerificationStatus.INSUFFICIENT_EVIDENCE or (
        # INSUFFICIENT_EVIDENCE is acceptable only if heuristic model returns insufficient_input
        c1.model_name != "N/A (Uncited claim)"
    ), f"Claim must not be 'Uncited claim' — got model_name={c1.model_name!r}, status={c1.status!r}"
    # Must have attempted NLI evaluation with at least some source evals
    assert len(c1.evidence_sources) > 0, "NLI must be invoked for cited claims"
