"""Regression tests for evidence-meta claim classification and comparative medical retrieval.

Covers:
1. Evidence-meta statements (observed live C1/C3 failure modes + false-positive clinical guards).
2. Genuine clinical contradictions (never suppressed by meta handling).
3. Uncited medical claims.
4. Missing evidence / invalid source tags / empty snippets.
5. Valid cited clinical claims (ModernBERT-MedNLI with calibration flags preserved).
6. Comparative medical query decomposition, stub filtering, balanced selection, and live index check.
7. Mixed-domain routing with evidence-meta statements.
8. Frontend separation of evidence-coverage notices vs clinical contradiction alerts.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.pipelines.medical_pipeline import MedicalPipeline
from app.retrieval.comparative import (
    balanced_comparative_selection,
    decompose_comparative_query,
    is_stub_link_chunk,
)
from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.evidence_meta import is_evidence_meta_statement
from app.verification.medical_verifier import MedicalVerifier
from app.verification.schemas import ClaimVerificationStatus
from app.verification.verification_engine import VerificationEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
client = TestClient(app)

S3_HEART_FAILURE_STUB = {
    "source_id": "S3",
    "domain": "medical",
    "title": "Heart Failure: What is (are) Heart Failure?",
    "source_url": "http://nihseniorhealth.gov/heartfailure/toc.html",
    "chunk_id": "doc_med_medquad_6d39c24dc2dc5eaa#c001",
    "document_id": "doc_med_medquad_6d39c24dc2dc5eaa",
    "snippet": "More detailed information on heart failure is available at http://www.nhlbi.nih.gov/health/dci",
}

S4_CARDIAC_ARREST_TREATMENT = {
    "source_id": "S4",
    "domain": "medical",
    "title": "Sudden Cardiac Arrest: What are the treatments for Sudden Cardiac Arrest?",
    "source_url": "http://www.nhlbi.nih.gov/health/health-topics/topics/scda",
    "chunk_id": "doc_med_medquad_96ecc7fab4d6eb93#c001",
    "document_id": "doc_med_medquad_96ecc7fab4d6eb93",
    "snippet": (
        "Emergency Treatment Sudden cardiac arrest (SCA) is an emergency. "
        "A person having SCA needs to be treated with a defibrillator right away. "
        "This device sends an electric shock to the heart."
    ),
}


def _mock_med_pred(label: str) -> dict:
    logits_map = {
        "entailment": {"entailment": 2.4, "neutral": -0.9, "contradiction": -1.7},
        "contradiction": {"entailment": -1.5, "neutral": -0.8, "contradiction": 2.1},
        "neutral": {"entailment": -0.7, "neutral": 1.9, "contradiction": -1.2},
    }
    probs_map = {
        "entailment": {"entailment": 0.94, "neutral": 0.04, "contradiction": 0.02},
        "contradiction": {"entailment": 0.03, "neutral": 0.06, "contradiction": 0.91},
        "neutral": {"entailment": 0.07, "neutral": 0.88, "contradiction": 0.05},
    }
    logits = logits_map[label]
    return {
        "label": label,
        "raw_score": logits[label],
        "raw_logits": logits,
        "uncalibrated_probabilities": probs_map[label],
        "confidence": None,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "model_name": "ygivenx/modernbert-base-mednli",
        "latency_ms": 15.2,
    }


# ---------------------------------------------------------------------------
# 1. Evidence-Meta Statement Classifier & Clinical Guard Tests
# ---------------------------------------------------------------------------


def test_evidence_meta_classifier_positive_and_clinical_negative_guards() -> None:
    """Meta-statements are captured while clinical negative findings are never swallowed."""
    meta_examples = [
        "The provided evidence does not define heart failure or describe the difference between heart failure and cardiac arrest.",
        "Heart failure is only referenced by a link without content in the evidence.",
        "The retrieved evidence does not explain heart failure.",
        "Only a reference link is available.",
        "The available passages do not establish the requested difference.",
        "Evidence coverage limitation: Retrieved passages do not provide sufficient information to compare both conditions.",
    ]
    for stmt in meta_examples:
        is_meta, reason = is_evidence_meta_statement(stmt)
        assert is_meta is True, f"Expected meta=True for: {stmt!r}"
        assert "Evidence-coverage" in reason

    clinical_statements = [
        "Cardiac arrest (sudden cardiac arrest) is an emergency requiring immediate defibrillation.",
        "Heart failure does not mean the heart suddenly stops working.",
        "No evidence supports the idea that home-use AEDs save more lives.",
        "Aspirin does not cure acute myocardial infarction.",
        "Beta blockers are not indicated for acute cardiogenic shock.",
        "Heart failure always requires immediate defibrillation.",
    ]
    for stmt in clinical_statements:
        is_meta, _ = is_evidence_meta_statement(stmt)
        assert is_meta is False, f"Clinical statement falsely classified as meta: {stmt!r}"


# ---------------------------------------------------------------------------
# 2. Exact Live Failure Reproduction Fix (Heart Failure vs Cardiac Arrest)
# ---------------------------------------------------------------------------


def test_observed_heart_failure_vs_cardiac_arrest_meta_claims_not_sent_to_modernbert() -> None:
    """Exact live scenario: C1 and C3 become NOT_EVALUATED (evidence_meta); C2 goes to ModernBERT -> SUPPORTED."""
    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_nli = MagicMock()
    mock_nli.predict_pair.return_value = _mock_med_pred("entailment")
    med_v._nli_model = mock_nli

    engine = VerificationEngine(medical_verifier=med_v)
    answer = (
        "The provided evidence does not define heart failure or describe the difference between heart failure and cardiac arrest. "
        "Cardiac arrest (sudden cardiac arrest) is an emergency requiring immediate defibrillation [S4]. "
        "Heart failure is only referenced by a link without content in the evidence [S3]."
    )

    resp_default = engine.verify_answer_claims(
        answer=answer,
        domain="medical",
        sources=[S3_HEART_FAILURE_STUB, S4_CARDIAC_ARREST_TREATMENT],
        require_calibration=False,
    )
    assert "evidence-coverage meta-statement" in resp_default.decision_reason

    mock_nli.reset_mock()
    resp = engine.verify_answer_claims(
        answer=answer,
        domain="medical",
        sources=[S3_HEART_FAILURE_STUB, S4_CARDIAC_ARREST_TREATMENT],
        require_calibration=True,
    )

    # ModernBERT must ONLY be invoked once (for C2 vs S4), NEVER for C1 or C3
    assert mock_nli.predict_pair.call_count == 1
    call_kwargs = mock_nli.predict_pair.call_args.kwargs
    assert "immediate defibrillation" in call_kwargs["hypothesis"]
    assert "defibrillator" in call_kwargs["premise"]

    assert resp.total_claims == 3
    assert resp.contradicted_claim_count == 0
    assert resp.supported_claim_count == 1
    assert resp.not_evaluated_count == 2
    assert resp.evidence_verified is False
    assert resp.applicability_summary["evidence_meta_count"] == 2
    assert "calibration_status=not_calibrated" in resp.decision_reason

    c1, c2, c3 = resp.claims
    assert c1.status == ClaimVerificationStatus.NOT_EVALUATED
    assert c1.applicability_category == "evidence_meta"
    assert c1.calibrated is False
    assert c1.confidence is None

    assert c2.status == ClaimVerificationStatus.SUPPORTED
    assert c2.label == "entailment"
    assert c2.source_ids == ["[S4]"]
    assert c2.calibrated is False
    assert c2.calibration_status == "not_calibrated"
    assert c2.confidence is None

    # C3 must preserve provenance [S3] without triggering CONTRADICTED
    assert c3.status == ClaimVerificationStatus.NOT_EVALUATED
    assert c3.label == "not_evaluated"
    assert c3.applicability_category == "evidence_meta"
    assert c3.applicability_status == "evidence_meta"
    assert c3.source_ids == ["[S3]"]
    assert len(c3.evidence_sources) == 1
    assert c3.evidence_sources[0].source_id == "[S3]"
    assert c3.evidence_sources[0].label == "not_evaluated"
    assert c3.evidence_provenance[0]["parent_doc_id"] == "doc_med_medquad_6d39c24dc2dc5eaa"
    assert c3.calibrated is False
    assert c3.confidence is None


# ---------------------------------------------------------------------------
# 3. Genuine Clinical Contradiction, Uncited Claims, Missing Evidence
# ---------------------------------------------------------------------------


def test_genuine_contradiction_preserved_alongside_evidence_meta_statement() -> None:
    """Meta-claim filtering never suppresses genuine clinical contradictions."""
    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_nli = MagicMock()
    mock_nli.predict_pair.return_value = _mock_med_pred("contradiction")
    med_v._nli_model = mock_nli

    engine = VerificationEngine(medical_verifier=med_v)
    answer = (
        "Sudden cardiac arrest does not require a defibrillator right away [S4]. "
        "Heart failure is only referenced by a link without content in the evidence [S3]."
    )
    resp = engine.verify_answer_claims(
        answer=answer,
        domain="medical",
        sources=[S3_HEART_FAILURE_STUB, S4_CARDIAC_ARREST_TREATMENT],
    )

    assert mock_nli.predict_pair.call_count == 1
    assert resp.contradicted_claim_count == 1
    assert resp.not_evaluated_count == 1
    assert resp.evidence_verified is False
    assert resp.claims[0].status == ClaimVerificationStatus.CONTRADICTED
    assert resp.claims[0].contradicting_sources == ["[S4]"]
    assert resp.claims[1].status == ClaimVerificationStatus.NOT_EVALUATED
    assert resp.claims[1].applicability_category == "evidence_meta"


def test_uncited_and_missing_evidence_clinical_claims() -> None:
    """Uncited factual claims and missing source tags route to INSUFFICIENT_EVIDENCE."""
    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_nli = MagicMock()
    med_v._nli_model = mock_nli

    engine = VerificationEngine(medical_verifier=med_v)
    resp = engine.verify_answer_claims(
        answer=(
            "Heart failure requires emergency defibrillation without delay. "
            "Sudden cardiac arrest is caused by ventricular fibrillation [S99]. "
            "Cardiac arrest needs urgent treatment [S5]."
        ),
        domain="medical",
        sources=[
            S4_CARDIAC_ARREST_TREATMENT,
            {"source_id": "S5", "domain": "medical", "title": "Empty", "snippet": ""},
        ],
    )

    mock_nli.predict_pair.assert_not_called()
    assert resp.evidence_verified is False
    c1, c2, c3 = resp.claims
    assert c1.status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
    assert c1.model_name == "N/A (Uncited claim)"
    assert c2.status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
    assert c2.invalid_source_ids == ["[S99]"]
    assert c3.status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
    assert c3.raw_score is None


# ---------------------------------------------------------------------------
# 4. Comparative Query Decomposition, Stub Filtering & Balanced Selection
# ---------------------------------------------------------------------------


def test_comparative_decomposition_stub_filter_and_balanced_selection() -> None:
    """Comparative queries decompose both conditions, drop link stubs, and balance entities."""
    is_comp, e1, e2, sub_queries = decompose_comparative_query(
        "What is the difference between heart failure and cardiac arrest?"
    )
    assert is_comp is True
    assert e1 == "heart failure"
    assert e2 == "cardiac arrest"
    assert len(sub_queries) == 4
    assert any("heart failure" in sq for sq in sub_queries)
    assert any("cardiac arrest" in sq for sq in sub_queries)

    assert is_stub_link_chunk(S3_HEART_FAILURE_STUB["snippet"]) is True
    assert is_stub_link_chunk(S4_CARDIAC_ARREST_TREATMENT["snippet"]) is False

    candidates = [
        {"chunk_id": "ca_prev", "title": "Sudden Cardiac Arrest Prevention", "snippet": "ICD reduces sudden cardiac arrest mortality.", "reranker_score": -1.5},
        {"chunk_id": "stub_hf", "title": "Heart Failure: What is Heart Failure?", "snippet": S3_HEART_FAILURE_STUB["snippet"], "reranker_score": -1.8},
        {"chunk_id": "ca_treat", "title": "Sudden Cardiac Arrest Treatment", "snippet": S4_CARDIAC_ARREST_TREATMENT["snippet"], "reranker_score": -2.2},
        {"chunk_id": "hf_def", "title": "Diabetes, Heart Disease, and Stroke", "snippet": "Heart failure is a chronic condition in which the heart cannot pump blood properly.", "reranker_score": -3.1},
    ]
    selected = balanced_comparative_selection(
        reranked_candidates=candidates,
        e1="heart failure",
        e2="cardiac arrest",
        top_k=3,
        e1_scores={"hf_def": 0.9},
        e2_scores={"ca_treat": 0.8, "ca_prev": -0.4},
    )
    selected_ids = [c["chunk_id"] for c in selected]
    assert "stub_hf" not in selected_ids
    assert "hf_def" in selected_ids
    assert selected_ids[0] == "hf_def"
    assert "ca_treat" in selected_ids


def test_live_medical_index_comparative_retrieval_heart_failure_vs_cardiac_arrest() -> None:
    """When local medical indexes exist, comparative retrieval returns non-stub evidence for both entities."""
    pipe = MedicalPipeline()
    if not pipe.is_index_built():
        return

    ev = pipe.get_evidence(
        query="What is the difference between heart failure and cardiac arrest?",
        method="hybrid",
        retrieve_k=20,
        rerank_top_k=5,
        device="cpu",
    )
    assert len(ev) >= 2
    combined_texts = [
        (str(item.get("title", "")) + " " + str(item.get("snippet", ""))).lower()
        for item in ev
    ]
    assert not any(is_stub_link_chunk(str(item.get("snippet", ""))) for item in ev)
    assert any("heart failure" in t for t in combined_texts)
    assert any("cardiac arrest" in t for t in combined_texts)


# ---------------------------------------------------------------------------
# 5. Mixed-Domain Routing & Real ModernBERT Checkpoint Sanity Check
# ---------------------------------------------------------------------------


def test_mixed_domain_routing_with_evidence_meta_and_api_verify() -> None:
    """Mixed-domain verification preserves BioNLI/MedNLI isolation and marks meta-claims NOT_EVALUATED."""
    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_med = MagicMock()
    mock_med.predict_pair.return_value = _mock_med_pred("entailment")
    med_v._nli_model = mock_med

    bio_v = BiomedicalVerifier(backend="bionli_biomedbert")
    mock_bio = MagicMock()
    mock_bio.predict_pair.return_value = {
        "model_name": "BioNLI-BiomedBERT",
        "native_task": "binary_mechanistic_consistency",
        "label": "CONSISTENT",
        "class_probabilities": {"inconsistent": 0.08, "consistent": 0.92},
        "raw_logits": [-1.2, 1.2],
        "raw_score": 1.2,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "confidence": None,
        "status": "evaluated",
        "latency_ms": 22.0,
    }
    bio_v._bionli_model = mock_bio

    with (
        patch("app.api.routes.verification.load_medical_verifier", return_value=med_v),
        patch("app.api.routes.verification.load_biomedical_verifier", return_value=bio_v),
    ):
        resp = client.post(
            "/api/v1/verify",
            json={
                "answer": (
                    "Sudden cardiac arrest requires immediate defibrillation [S1]. "
                    "Beta blockers inhibit adrenergic receptor signaling in cardiomyocytes [S2]. "
                    "Heart failure is only referenced by a link without content in the evidence [S3]."
                ),
                "domain": "mixed",
                "sources": [
                    {**S4_CARDIAC_ARREST_TREATMENT, "source_id": "S1"},
                    {
                        "source_id": "S2",
                        "domain": "biomedical",
                        "title": "Beta Blocker Signaling",
                        "snippet": "Beta blockers inhibit beta-adrenergic receptor signaling in cardiomyocytes.",
                    },
                    S3_HEART_FAILURE_STUB,
                ],
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_claims"] == 3
    assert body["contradicted_claim_count"] == 0
    assert body["supported_claim_count"] == 2
    assert body["not_evaluated_count"] == 1
    assert body["claims"][2]["applicability_category"] == "evidence_meta"
    assert body["claims"][2]["status"] == "not_evaluated"
    assert mock_med.predict_pair.call_count == 1
    assert mock_bio.predict_pair.call_count == 1


def test_real_modernbert_checkpoint_c2_entailed_and_c3_excluded() -> None:
    """With the real local ModernBERT-MedNLI checkpoint, C2 is entailed and C3 never enters NLI."""
    ckpt = REPO_ROOT / "backend" / "storage" / "models" / "medical" / "modernbert-base-mednli"
    if not ckpt.is_dir():
        return

    real_med = MedicalVerifier(backend="modernbert_mednli")
    eng = VerificationEngine(medical_verifier=real_med)
    resp = eng.verify_answer_claims(
        answer=(
            "The provided evidence does not define heart failure or describe the difference between heart failure and cardiac arrest. "
            "Cardiac arrest (sudden cardiac arrest) is an emergency requiring immediate defibrillation [S4]. "
            "Heart failure is only referenced by a link without content in the evidence [S3]."
        ),
        domain="medical",
        sources=[S3_HEART_FAILURE_STUB, S4_CARDIAC_ARREST_TREATMENT],
        require_calibration=True,
    )
    assert resp.contradicted_claim_count == 0
    assert resp.supported_claim_count == 1
    assert resp.not_evaluated_count == 2
    assert resp.claims[1].status == ClaimVerificationStatus.SUPPORTED
    assert resp.claims[2].status == ClaimVerificationStatus.NOT_EVALUATED
    assert resp.claims[2].applicability_category == "evidence_meta"


def test_frontend_renders_evidence_coverage_separately_from_contradictions() -> None:
    """Frontend components separate evidence-coverage notices from clinical contradictions."""
    bubble_src = (REPO_ROOT / "frontend" / "src" / "components" / "chat" / "MessageBubble.tsx").read_text(
        encoding="utf-8"
    )
    panel_src = (REPO_ROOT / "frontend" / "src" / "components" / "chat" / "SourcePanel.tsx").read_text(
        encoding="utf-8"
    )

    assert "Evidence coverage limitation" in bubble_src
    assert "Evidence Contradiction Alert" in bubble_src
    assert "isEvidenceMetaClaim" in bubble_src

    assert "Evidence Coverage Notices" in panel_src
    assert "EVIDENCE COVERAGE" in panel_src
    assert "isEvidenceMetaClaim" in panel_src
    assert "Atomic Claim Evaluations" in panel_src
