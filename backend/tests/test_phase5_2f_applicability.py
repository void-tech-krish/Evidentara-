"""Tests for Phase 5.2F: Biomedical NLI Applicability-Aware Verification & Parent Aggregation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.verification.applicability import (
    BiomedicalClaimCategory,
    aggregate_parent_document_context,
    assess_context_adequacy,
    classify_biomedical_claim_applicability,
)
from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.medical_verifier import MedicalVerifier
from app.verification.models.biomedical_nli_model import BioNLIModelError
from app.verification.schemas import ClaimVerificationStatus
from app.verification.verification_engine import VerificationEngine

client = TestClient(app)


def _mock_bionli_pred(label: str = "CONSISTENT", p_con: float = 0.88) -> dict:
    p_in = round(1.0 - p_con, 6)
    logits = [-1.0, 1.0] if label == "CONSISTENT" else [1.0, -1.0]
    return {
        "model_name": "BioNLI-BiomedBERT",
        "native_task": "binary_mechanistic_consistency",
        "label": label,
        "class_probabilities": {"inconsistent": p_in, "consistent": round(p_con, 6)},
        "raw_logits": logits,
        "raw_score": 1.0,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "confidence": None,
        "status": "evaluated",
        "latency_ms": 21.5,
    }


def _mock_med_pred(label: str = "entailment") -> dict:
    return {
        "label": label,
        "raw_score": 2.8,
        "raw_logits": {"entailment": 2.8, "neutral": -0.9, "contradiction": -2.1},
        "uncalibrated_probabilities": {"entailment": 0.95, "neutral": 0.03, "contradiction": 0.02},
        "confidence": None,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "model_name": "ygivenx/modernbert-base-mednli",
        "latency_ms": 18.2,
    }


# ---------------------------------------------------------------------------
# 1. Claim Applicability Classification Tests
# ---------------------------------------------------------------------------


def test_mechanistic_and_molecular_claims_applicable_to_bionli() -> None:
    """Mechanistic consistency and molecular interaction claims classify as BioNLI-applicable."""
    mol = classify_biomedical_claim_applicability("Gefitinib inhibits EGFR tyrosine kinase phosphorylation.")
    assert mol.category == BiomedicalClaimCategory.MOLECULAR_INTERACTION
    assert mol.applicable_to_bionli is True

    mech = classify_biomedical_claim_applicability(
        "RNMT overexpression promotes glycolysis and mitigates endothelial dysfunction in CHD."
    )
    assert mech.category == BiomedicalClaimCategory.MECHANISTIC_CONSISTENCY
    assert mech.applicable_to_bionli is True


def test_qsymia_drug_composition_factoid_and_outcome_excluded() -> None:
    """Out-of-scope biomedical claim classes are rejected before BioNLI invocation."""
    qsymia_short = classify_biomedical_claim_applicability("Qsymia contains phentermine and topiramate.")
    assert qsymia_short.category == BiomedicalClaimCategory.DRUG_COMPOSITION
    assert qsymia_short.applicable_to_bionli is False

    qsymia_rag = classify_biomedical_claim_applicability(
        "The two medications included in the Qsymia pill are phentermine and topiramate."
    )
    assert qsymia_rag.category == BiomedicalClaimCategory.DRUG_COMPOSITION
    assert qsymia_rag.applicable_to_bionli is False

    factoid = classify_biomedical_claim_applicability(
        "BRCA1 is a human tumor suppressor gene located on chromosome 17."
    )
    assert factoid.category == BiomedicalClaimCategory.BIOMEDICAL_FACTOID
    assert factoid.applicable_to_bionli is False

    clinical_outcome = classify_biomedical_claim_applicability(
        "The FDA approved Qsymia for long-term weight management in patients with obesity."
    )
    assert clinical_outcome.category == BiomedicalClaimCategory.CLINICAL_OUTCOME
    assert clinical_outcome.applicable_to_bionli is False


def test_multi_passage_synthesis_detected_across_distinct_parents() -> None:
    """Claim combining entities distributed across distinct parent documents is flagged as multi_passage_synthesis."""
    sources = [
        {
            "source_id": "[S1]",
            "document_id": "doc_a",
            "snippet": "Belviq contains lorcaserin for weight management.",
        },
        {
            "source_id": "[S2]",
            "document_id": "doc_b",
            "snippet": "Xenical uses orlistat as a lipase inhibitor.",
        },
    ]
    res = classify_biomedical_claim_applicability(
        "Both Belviq and Xenical are anti-obesity agents from distinct trials.",
        cited_sources=sources,
    )
    assert res.category == BiomedicalClaimCategory.MULTI_PASSAGE_SYNTHESIS
    assert res.applicable_to_bionli is False


def test_out_of_scope_claim_routes_to_not_evaluated_without_bionli_or_heuristic() -> None:
    """Qsymia drug composition routes to NOT_EVALUATED without calling BioNLI or heuristic fallback."""
    mock_bio_model = MagicMock()
    bio_v = BiomedicalVerifier(backend="bionli_biomedbert")
    bio_v._bionli_model = mock_bio_model

    engine = VerificationEngine(
        medical_verifier=MedicalVerifier(backend="heuristic"),
        biomedical_verifier=bio_v,
    )
    sources = [
        {
            "source_id": "[S1]",
            "domain": "biomedical",
            "chunk_id": "doc_bio_bioasq_1051#c001",
            "document_id": "doc_bio_bioasq_1051",
            "pmid": "24986038",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/24986038/",
            "title": "Qsymia Study",
            "snippet": "The recommended dose is Qsymia (phentermine 7.5 mg plus topiramate 46.0 mg).",
        }
    ]
    resp = engine.verify_answer_claims(
        answer="The two medications included in the Qsymia pill are phentermine and topiramate [S1].",
        domain="biomedical",
        sources=sources,
    )
    mock_bio_model.predict_pair.assert_not_called()
    assert resp.evidence_verified is False
    assert resp.not_evaluated_count == 1
    assert resp.claims[0].status == ClaimVerificationStatus.NOT_EVALUATED
    assert resp.claims[0].label == "not_evaluated"
    assert resp.claims[0].applicability_category == "drug_composition"
    assert resp.claims[0].applicability_status == "out_of_scope"
    assert resp.claims[0].raw_score is None
    assert resp.claims[0].calibrated is False
    assert resp.claims[0].confidence is None


# ---------------------------------------------------------------------------
# 2. Context Insufficiency Tests
# ---------------------------------------------------------------------------


def test_context_insufficiency_blocks_intro_methods_chunk_missing_entities() -> None:
    """Intro/Methods-only chunk lacking RESULTS and target entities (Mixed S2 pattern) routes to INSUFFICIENT_EVIDENCE."""
    mock_bio_model = MagicMock()
    bio_v = BiomedicalVerifier(backend="bionli_biomedbert")
    bio_v._bionli_model = mock_bio_model

    # disable parent lookup so #c001 is assessed purely in isolation
    engine = VerificationEngine(
        medical_verifier=MedicalVerifier(backend="heuristic"),
        biomedical_verifier=bio_v,
        parent_chunk_lookup={},
    )
    s2_intro_only = {
        "source_id": "[S2]",
        "domain": "biomedical",
        "chunk_id": "doc_bio_pubmed_ebb85#c001",
        "document_id": "doc_bio_pubmed_ebb85",
        "pmid": "43049080",
        "source_url": "https://pubmed.ncbi.nlm.nih.gov/43049080/",
        "snippet": (
            "OBJECTIVE: An abnormal DLco is prevalent in people with HIV. "
            "DESIGN: Transcriptomic pilot study. METHODS: scRNA-seq of PBMCs and BAL."
        ),
    }
    resp = engine.verify_answer_claims(
        answer="In HIV patients, CD4+ T cells exhibit downregulation of TNF-alpha signaling [S2].",
        domain="biomedical",
        sources=[s2_intro_only],
    )
    mock_bio_model.predict_pair.assert_not_called()
    assert resp.evidence_verified is False
    assert resp.unsupported_claim_count == 1
    c = resp.claims[0]
    assert c.status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
    assert c.applicability_status == "insufficient_context"
    assert c.context_adequacy["adequate"] is False
    assert "TNF" in c.context_adequacy["missing_entities"] or "CD4" in c.context_adequacy["missing_entities"]
    assert c.raw_score is None


def test_context_adequacy_detects_fragmented_negation_and_missing_numbers() -> None:
    """Fragmented mid-abstract chunk losing negation/numerical context is flagged as inadequate."""
    adq = assess_context_adequacy(
        claim_text="Treatment reduced MMP9 expression by 45% without altering cell viability.",
        evidence_text="...expression of MMP9 was measured in cultured endothelial cells after stimulation.",
        source_meta={"chunk_id": "doc_x#c002", "document_id": "doc_x", "total_chunks": 3},
    )
    assert adq.adequate is False
    assert adq.chunk_boundary_fragmented is True
    assert adq.numerical_values_preserved is False
    assert "45%" in adq.missing_numerical_values


# ---------------------------------------------------------------------------
# 3. Parent-Document Aggregation & Provenance Preservation Tests
# ---------------------------------------------------------------------------


def test_parent_document_aggregation_merges_same_parent_and_never_merges_unrelated() -> None:
    """Adjacent chunks from the SAME parent_doc_id combine in order; distinct parent docs stay separate."""
    sources = [
        {
            "source_id": "[S4]",
            "domain": "biomedical",
            "chunk_id": "doc_bio_pubmed_ebb85#c002",
            "document_id": "doc_bio_pubmed_ebb85",
            "pmid": "43049080",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/43049080/",
            "title": "TNF-alpha signaling in HIV",
            "snippet": "RESULTS: Downregulation of TNF-alpha signaling was observed in CD4+ T cells.",
        },
        {
            "source_id": "[S2]",
            "domain": "biomedical",
            "chunk_id": "doc_bio_pubmed_ebb85#c001",
            "document_id": "doc_bio_pubmed_ebb85",
            "pmid": "43049080",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/43049080/",
            "title": "TNF-alpha signaling in HIV",
            "snippet": "OBJECTIVE: To investigate DLco abnormalities in PWH using scRNA-seq.",
        },
        {
            "source_id": "[S6]",
            "domain": "biomedical",
            "chunk_id": "doc_bio_pubmed_other#c001",
            "document_id": "doc_bio_pubmed_other",
            "pmid": "43050793",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/43050793/",
            "title": "Unrelated study",
            "snippet": "Helping others alters sympathetic signaling.",
        },
    ]

    groups, meta = aggregate_parent_document_context(sources)
    assert meta["aggregation_applied"] is True
    assert len(groups) == 2  # Parent doc ebb85 combined; unrelated doc_other kept isolated

    ebb = groups[0]
    assert ebb.parent_doc_id == "doc_bio_pubmed_ebb85"
    assert ebb.aggregated_chunk_ids == ["doc_bio_pubmed_ebb85#c001", "doc_bio_pubmed_ebb85#c002"]
    assert ebb.chunk_indices == [1, 2]
    assert ebb.pmid == "43049080"
    assert ebb.source_url == "https://pubmed.ncbi.nlm.nih.gov/43049080/"
    assert ebb.combined_text.startswith("OBJECTIVE:")
    assert "RESULTS: Downregulation" in ebb.combined_text
    assert "Helping others" not in ebb.combined_text

    other = groups[1]
    assert other.parent_doc_id == "doc_bio_pubmed_other"
    assert other.aggregation_applied is False


def test_parent_chunk_store_enriches_single_chunk_citation_and_preserves_provenance() -> None:
    """When only #c001 is cited, sibling #c002 from parent_chunk_lookup completes context cleanly."""
    mock_bio_model = MagicMock()
    mock_bio_model.predict_pair.return_value = _mock_bionli_pred("CONSISTENT", 0.91)
    bio_v = BiomedicalVerifier(backend="bionli_biomedbert")
    bio_v._bionli_model = mock_bio_model

    lookup = {
        "doc_bio_pubmed_ebb85": [
            {
                "chunk_id": "doc_bio_pubmed_ebb85#c001",
                "parent_doc_id": "doc_bio_pubmed_ebb85",
                "chunk_index": 1,
                "total_chunks": 2,
                "pmid": "43049080",
                "source_url": "https://pubmed.ncbi.nlm.nih.gov/43049080/",
                "content": "OBJECTIVE: Transcriptomic study in people with HIV.",
            },
            {
                "chunk_id": "doc_bio_pubmed_ebb85#c002",
                "parent_doc_id": "doc_bio_pubmed_ebb85",
                "chunk_index": 2,
                "total_chunks": 2,
                "pmid": "43049080",
                "source_url": "https://pubmed.ncbi.nlm.nih.gov/43049080/",
                "content": "RESULTS: CD4+ T cells exhibited downregulation of TNF-alpha signaling.",
            },
        ]
    }
    engine = VerificationEngine(
        medical_verifier=MedicalVerifier(backend="heuristic"),
        biomedical_verifier=bio_v,
        parent_chunk_lookup=lookup,
    )
    resp = engine.verify_answer_claims(
        answer="CD4+ T cells exhibit downregulation of TNF-alpha signaling in HIV [S2].",
        domain="biomedical",
        sources=[
            {
                "source_id": "[S2]",
                "domain": "biomedical",
                "chunk_id": "doc_bio_pubmed_ebb85#c001",
                "document_id": "doc_bio_pubmed_ebb85",
                "pmid": "43049080",
                "source_url": "https://pubmed.ncbi.nlm.nih.gov/43049080/",
                "snippet": "OBJECTIVE: Transcriptomic study in people with HIV.",
            }
        ],
    )
    mock_bio_model.predict_pair.assert_called_once()
    call_prem = mock_bio_model.predict_pair.call_args.kwargs["premise"]
    assert "OBJECTIVE:" in call_prem
    assert "RESULTS: CD4+ T cells exhibited downregulation of TNF-alpha signaling." in call_prem

    c = resp.claims[0]
    assert c.source_ids == ["[S2]"]
    assert c.label == "CONSISTENT"
    assert c.evidence_provenance[0]["parent_doc_id"] == "doc_bio_pubmed_ebb85"
    assert c.evidence_provenance[0]["aggregated_chunk_ids"] == [
        "doc_bio_pubmed_ebb85#c001",
        "doc_bio_pubmed_ebb85#c002",
    ]
    assert c.evidence_provenance[0]["pmid"] == "43049080"
    assert c.evidence_provenance[0]["source_url"] == "https://pubmed.ncbi.nlm.nih.gov/43049080/"
    assert resp.evidence_verified is False  # Uncalibrated BioNLI never certifies verified=True


# ---------------------------------------------------------------------------
# 4. Mixed-Domain Isolation, Model Unavailable & Uncalibrated Guards
# ---------------------------------------------------------------------------


def test_mixed_domain_isolation_and_citation_preservation() -> None:
    """Medical claims route to ModernBERT-MedNLI without BioNLI gating; Biomedical uses applicability routing."""
    mock_med = MagicMock()
    mock_med.predict_pair.return_value = _mock_med_pred("entailment")
    med_v = MedicalVerifier(backend="modernbert_mednli")
    med_v._nli_model = mock_med

    mock_bio = MagicMock()
    mock_bio.predict_pair.return_value = _mock_bionli_pred("CONSISTENT", 0.89)
    bio_v = BiomedicalVerifier(backend="bionli_biomedbert")
    bio_v._bionli_model = mock_bio

    engine = VerificationEngine(medical_verifier=med_v, biomedical_verifier=bio_v, parent_chunk_lookup={})
    resp = engine.verify_answer_claims(
        answer=(
            "AIDS is caused by HIV [S1]. "
            "Qsymia contains phentermine and topiramate [S2]. "
            "Metformin activates AMPK signaling [S3]."
        ),
        domain="mixed",
        sources=[
            {
                "source_id": "[S1]",
                "domain": "medical",
                "snippet": "AIDS is caused by the human immunodeficiency virus (HIV).",
            },
            {
                "source_id": "[S2]",
                "domain": "biomedical",
                "chunk_id": "bioasq_1",
                "document_id": "bioasq_1",
                "snippet": "Qsymia (phentermine 7.5 mg plus topiramate 46.0 mg).",
            },
            {
                "source_id": "[S3]",
                "domain": "biomedical",
                "chunk_id": "pubmed_3#c001",
                "document_id": "pubmed_3",
                "snippet": "Metformin activates AMPK signaling in hepatocytes.",
            },
        ],
    )
    assert resp.total_claims == 3
    assert resp.evidence_verified is False
    c_med, c_qsymia, c_bio = resp.claims

    # Medical claim untouched by BioNLI gating
    assert c_med.domain == "medical"
    assert c_med.applicability_category is None
    assert c_med.label == "entailment"
    assert c_med.source_ids == ["[S1]"]

    # Out-of-scope Qsymia skipped safely
    assert c_qsymia.status == ClaimVerificationStatus.NOT_EVALUATED
    assert c_qsymia.applicability_category == "drug_composition"
    assert c_qsymia.source_ids == ["[S2]"]

    # Applicable mechanistic biomedical claim ran BioNLI-BiomedBERT
    assert c_bio.label == "CONSISTENT"
    assert c_bio.applicability_category == "molecular_interaction"
    assert c_bio.source_ids == ["[S3]"]
    assert c_bio.calibrated is False
    assert c_bio.confidence is None
    mock_med.predict_pair.assert_called_once()
    mock_bio.predict_pair.assert_called_once()


def test_applicable_claim_handles_model_unavailable_without_heuristic_fallback() -> None:
    """When BioNLIModel raises BioNLIModelError on an applicable claim, MODEL_UNAVAILABLE is emitted."""
    mock_bio = MagicMock()
    mock_bio.predict_pair.side_effect = BioNLIModelError("Checkpoint integrity failure")
    bio_v = BiomedicalVerifier(backend="bionli_biomedbert")
    bio_v._bionli_model = mock_bio

    with patch("app.api.routes.verification.load_biomedical_verifier", return_value=bio_v):
        res = client.post(
            "/api/v1/verify",
            json={
                "answer": "Gefitinib inhibits EGFR kinase signaling [S1].",
                "domain": "biomedical",
                "sources": [
                    {
                        "source_id": "[S1]",
                        "domain": "biomedical",
                        "snippet": "Gefitinib inhibits EGFR tyrosine kinase signaling.",
                    }
                ],
            },
        )
    assert res.status_code == 200
    data = res.json()
    assert data["evidence_verified"] is False
    assert data["claims"][0]["status"] == "model_unavailable"
    assert data["claims"][0]["label"] == "not_evaluated"
    assert data["claims"][0]["calibrated"] is False
    assert data["claims"][0]["confidence"] is None


def test_uncalibrated_badge_restrictions_preserved_in_frontend() -> None:
    """Frontend components retain uncalibrated guards and render Phase 5.2F applicability badges safely."""
    sp = Path("frontend/src/components/chat/SourcePanel.tsx").read_text(encoding="utf-8")
    mb = Path("frontend/src/components/chat/MessageBubble.tsx").read_text(encoding="utf-8")

    assert "canShowGreenVerified" in mb
    assert "hasUncalibratedClaims && !hasUncalibratedBioNLI" in mb
    assert "effectiveVerified" in sp
    assert "applicability_category" in sp
    assert "Parent-Doc Context Aggregated:" in sp
    assert "not_calibrated" in sp
