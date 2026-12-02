"""Tests for Phase 5: Domain-Specific Claim-Level Evidence Verification.

Validates:
1. Atomic claim extraction, predicate splitting, citation preservation
2. Medical NLI verifier (clinical polarity, entailment, contradiction)
3. Biomedical NLI verifier (mechanistic directionality, entity interaction)
4. Verification engine multi-source aggregation and strict 7-criteria decision policy
5. Uncertainty calibration, entropy, and ECE
6. Verification evaluation metrics (Macro F1, confusion matrix, claim support rate)
7. REST API endpoint POST /api/v1/verify and chat verification integration
8. Dataset loaders (MedNLI credentialed handling, BioNLI binary format)
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.evaluation.verification_metrics import VerificationMetrics
from app.main import app
from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.claim_extractor import ClaimExtractor
from app.verification.dataset_loader import BioNLILoader, MedNLILoader
from app.verification.medical_verifier import MedicalVerifier
from app.verification.schemas import (
    ClaimVerificationStatus,
    NLILabel,
)
from app.verification.uncertainty import (
    calculate_entropy,
    compute_ece,
    temperature_scaling,
)
from app.verification.verification_engine import VerificationEngine

# ---------------------------------------------------------------------------
# 1. Claim Extractor Tests
# ---------------------------------------------------------------------------


def test_claim_extractor_single_sentence():
    extractor = ClaimExtractor()
    text = "Metformin is the first-line medication for type 2 diabetes [S1]."
    claims = extractor.extract_claims(text)
    assert len(claims) == 1
    assert "Metformin is the first-line medication" in claims[0].claim_text
    assert "[S1]" not in claims[0].claim_text
    assert claims[0].citations == ["[S1]"]


def test_claim_extractor_compound_predicate_splitting():
    extractor = ClaimExtractor()
    text = "Insulin lowers blood glucose levels and promotes glycogen synthesis in the liver [S1][S2]."
    claims = extractor.extract_claims(text)
    assert len(claims) >= 2
    # Both split claims should inherit citations [S1] and [S2]
    for c in claims:
        assert "[S1]" in c.citations
        assert "[S2]" in c.citations
        assert "[S1]" not in c.claim_text
        assert "[S2]" not in c.claim_text


def test_claim_extractor_preserves_coordinated_entities():
    extractor = ClaimExtractor()
    text = "Mutations in BRCA1 and BRCA2 markedly increase lifetime risk of breast cancer [S3]."
    claims = extractor.extract_claims(text)
    assert len(claims) == 1
    assert "BRCA1 and BRCA2" in claims[0].claim_text
    assert claims[0].citations == ["[S3]"]


def test_claim_extractor_uncited_claims():
    extractor = ClaimExtractor()
    text = "Physical exercise is generally beneficial for cardiovascular health."
    claims = extractor.extract_claims(text)
    assert len(claims) == 1
    assert claims[0].citations == []


# ---------------------------------------------------------------------------
# 2. Medical Verifier Tests
# ---------------------------------------------------------------------------


def test_medical_verifier_entailment():
    verifier = MedicalVerifier()
    premise = "Lisinopril is an ACE inhibitor used to treat hypertension and congestive heart failure."
    hypothesis = "Lisinopril is an ACE inhibitor for hypertension."
    output = verifier.verify_claim(hypothesis, premise)
    assert output.predicted_label == NLILabel.ENTAILMENT
    assert "mednli" in output.data_split_evaluated.lower()


def test_medical_verifier_contradiction():
    verifier = MedicalVerifier()
    premise = "Beta-blockers decrease heart rate and reduce myocardial oxygen demand."
    hypothesis = "Beta-blockers increase heart rate and stimulate cardiac output."
    output = verifier.verify_claim(hypothesis, premise)
    assert output.predicted_label == NLILabel.CONTRADICTION


def test_medical_verifier_neutral():
    verifier = MedicalVerifier()
    premise = "Amoxicillin is an antibiotic effective against susceptible gram-positive bacteria."
    hypothesis = "Amoxicillin is manufactured in facilities located in Michigan."
    output = verifier.verify_claim(hypothesis, premise)
    assert output.predicted_label == NLILabel.NEUTRAL


# ---------------------------------------------------------------------------
# 3. Biomedical Verifier Tests
# ---------------------------------------------------------------------------


def test_biomedical_verifier_entailment():
    verifier = BiomedicalVerifier(backend="heuristic")
    premise = "KRAS G12C mutation constitutively activates downstream MAPK signaling cascades."
    hypothesis = "KRAS G12C activates MAPK signaling."
    output = verifier.verify_claim(hypothesis, premise)
    assert output.predicted_label == NLILabel.ENTAILMENT


def test_biomedical_verifier_polarity_contradiction():
    verifier = BiomedicalVerifier(backend="heuristic")
    premise = "Imatinib inhibits BCR-ABL tyrosine kinase catalytic activity."
    hypothesis = "Imatinib stimulates BCR-ABL tyrosine kinase catalytic activity."
    output = verifier.verify_claim(hypothesis, premise)
    assert output.predicted_label == NLILabel.CONTRADICTION


def test_biomedical_verifier_unsupported_mechanism():
    verifier = BiomedicalVerifier(backend="heuristic")
    premise = "TP53 is a tumor suppressor gene frequently mutated in human cancers."
    hypothesis = "TP53 directly phosphorylates EGFR to induce angiogenesis."
    output = verifier.verify_claim(hypothesis, premise)
    assert output.predicted_label == NLILabel.NEUTRAL


# ---------------------------------------------------------------------------
# 4. Verification Engine & Strict 7-Criteria Decision Policy Tests
# ---------------------------------------------------------------------------


def test_verification_engine_all_supported():
    engine = VerificationEngine()
    sources = [
        {
            "source_id": "[S1]",
            "title": "Diabetes Guidelines",
            "snippet": "Metformin reduces hepatic gluconeogenesis and is first-line for type 2 diabetes.",
        }
    ]
    answer = "Metformin reduces hepatic glucose production [S1]."
    response = engine.verify_answer_claims(answer, sources, domain="medical")

    assert response.evidence_verified is True
    assert response.overall_status == ClaimVerificationStatus.SUPPORTED
    assert response.unsupported_claim_count == 0
    assert response.contradicted_claim_count == 0
    assert len(response.claims) == 1
    assert response.claims[0].status == ClaimVerificationStatus.SUPPORTED


def test_verification_engine_contradiction_fails_strict_policy():
    engine = VerificationEngine()
    sources = [
        {
            "source_id": "[S1]",
            "title": "Platelet Pharmacology",
            "snippet": "Aspirin irreversibly inhibits platelet COX-1, reducing thromboxane A2.",
        }
    ]
    answer = "Aspirin increases thromboxane A2 synthesis to promote clotting [S1]."
    response = engine.verify_answer_claims(answer, sources, domain="medical")

    assert response.evidence_verified is False
    assert response.overall_status == ClaimVerificationStatus.CONTRADICTED
    assert response.contradicted_claim_count >= 1
    assert "contradicted" in response.decision_reason.lower()


def test_verification_engine_uncited_claim_fails_strict_policy():
    engine = VerificationEngine()
    sources = [
        {
            "source_id": "[S1]",
            "title": "Oncology Report",
            "snippet": "EGFR mutations confer sensitivity to erlotinib in lung adenocarcinoma.",
        }
    ]
    answer = "Erlotinib is active against EGFR-mutant lung tumors [S1]. Regular aerobic exercise prevents all mutations."
    response = engine.verify_answer_claims(answer, sources, domain="biomedical")

    assert response.evidence_verified is False
    assert response.unsupported_claim_count >= 1
    assert "unsupported" in response.decision_reason.lower() or "un-cited" in response.decision_reason.lower()


def test_verification_engine_conflicting_sources():
    engine = VerificationEngine()
    sources = [
        {
            "source_id": "[S1]",
            "title": "Study A",
            "snippet": "Drug X significantly reduces systemic inflammation.",
        },
        {
            "source_id": "[S2]",
            "title": "Study B",
            "snippet": "Drug X increases systemic inflammation markers in human subjects.",
        },
    ]
    answer = "Drug X reduces systemic inflammation [S1][S2]."
    response = engine.verify_answer_claims(answer, sources, domain="medical")

    assert response.evidence_verified is False
    assert response.conflicting_claim_count >= 1
    assert response.claims[0].status == ClaimVerificationStatus.CONFLICTING_EVIDENCE


# ---------------------------------------------------------------------------
# 5. Uncertainty Calibration & Metrics Tests
# ---------------------------------------------------------------------------


def test_calculate_entropy():
    uniform = [0.333, 0.333, 0.334]
    ent_uniform = calculate_entropy(uniform)
    deterministic = [0.999, 0.001, 0.0]
    ent_det = calculate_entropy(deterministic)

    assert ent_uniform > ent_det
    assert ent_det < 0.1


def test_temperature_scaling():
    logits = [2.0, 1.0, 0.1]
    probs_t1 = temperature_scaling(logits, temperature=1.0)
    probs_t2 = temperature_scaling(logits, temperature=2.0)

    assert abs(sum(probs_t1) - 1.0) < 1e-4
    assert abs(sum(probs_t2) - 1.0) < 1e-4
    # Higher temperature should soften the distribution (lower max probability)
    assert max(probs_t2) < max(probs_t1)


def test_compute_ece():
    confidences = [0.9, 0.8, 0.7, 0.6]
    accuracies = [True, True, False, False]
    ece = compute_ece(confidences, accuracies, num_bins=2)
    assert 0.0 <= ece <= 1.0


def test_verification_metrics_classification():
    y_true = ["entailment", "contradiction", "neutral", "entailment"]
    y_pred = ["entailment", "contradiction", "entailment", "entailment"]
    res = VerificationMetrics.compute_classification_metrics(y_true, y_pred)

    assert res["total_samples"] == 4
    assert res["accuracy"] == 0.75
    assert "macro_f1" in res
    assert "confusion_matrix" in res
    assert res["per_class"]["contradiction"]["f1"] == 1.0


def test_verification_metrics_claims():
    claims = [
        {"claim_id": "C1", "status": "SUPPORTED", "citations": ["[S1]"]},
        {"claim_id": "C2", "status": "CONTRADICTED", "citations": ["[S2]"]},
        {"claim_id": "C3", "status": "INSUFFICIENT_EVIDENCE", "citations": []},
    ]
    res = VerificationMetrics.compute_claim_metrics(claims)

    assert res["total_claims"] == 3
    assert res["supported_count"] == 1
    assert res["contradicted_count"] == 1
    assert res["claim_support_rate"] == round(1 / 3, 4)
    assert res["contradiction_rate"] == round(1 / 3, 4)
    assert res["citation_coverage_rate"] == round(2 / 3, 4)


# ---------------------------------------------------------------------------
# 6. REST API Endpoints Tests
# ---------------------------------------------------------------------------


def test_api_verify_endpoint():
    from unittest.mock import patch

    from app.core.config import Settings

    client = TestClient(app)
    payload = {
        "answer": "Metformin is the first-line medication for type 2 diabetes [S1].",
        "sources": [
            {
                "source_id": "[S1]",
                "title": "Type 2 Diabetes Guidelines",
                "snippet": "Metformin remains the initial drug of choice for type 2 diabetes management.",
            }
        ],
        "domain": "medical",
    }
    uncal_settings = Settings(MEDICAL_NLI_REQUIRE_CALIBRATION=False)
    with patch("app.api.routes.verification.get_settings", return_value=uncal_settings):
        response = client.post("/api/v1/verify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "claims" in data
    assert "evidence_verified" in data
    assert "decision_reason" in data
    assert len(data["claims"]) == 1
    assert data["claims"][0]["status"].lower() == "supported"
    assert data["evidence_verified"] is True


def test_api_verify_empty_answer_fails():
    client = TestClient(app)
    payload = {"answer": "   ", "sources": [], "domain": "medical"}
    response = client.post("/api/v1/verify", json=payload)
    assert response.status_code in (400, 422)


# ---------------------------------------------------------------------------
# 7. Dataset Loader Tests
# ---------------------------------------------------------------------------


def test_mednli_loader_honest_handling():
    loader = MedNLILoader()
    manifest = loader.get_manifest()
    assert manifest["dataset"] == "MedNLI"
    assert "physionet_credentialed" in manifest["access_mode"]
    assert "splits" in manifest
    # If credentialed files are not present, load_split returns empty list without raising
    train_records = loader.load_split("train")
    assert isinstance(train_records, list)


def test_bionli_loader_inspect_binary_format():
    loader = BioNLILoader()
    manifest = loader.get_manifest()
    assert manifest["dataset"] == "BioNLI"
    assert manifest["label_format"] == "binary"
    assert "consistent" in manifest["labels"]
    assert "inconsistent" in manifest["labels"]


# ---------------------------------------------------------------------------
# 8. Advanced Verification Policy & Edge Cases Tests
# ---------------------------------------------------------------------------


def test_verification_engine_missing_source_id():
    engine = VerificationEngine()
    sources = [
        {
            "source_id": "[S1]",
            "title": "Clinical Source",
            "snippet": "Metformin reduces hepatic gluconeogenesis in type 2 diabetes.",
            "domain": "medical",
        }
    ]
    # Answer cites non-existent source [S99]
    answer = "Metformin lowers blood sugar [S99]."
    response = engine.verify_answer_claims(answer, sources, domain="medical")

    assert response.evidence_verified is False
    assert response.claims[0].status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
    assert "invalid" in response.decision_reason.lower() or "non-existent" in response.decision_reason.lower()


def test_verification_engine_mixed_domain():
    engine = VerificationEngine(biomedical_verifier=BiomedicalVerifier(backend="heuristic"))
    sources = [
        {
            "source_id": "[S1]",
            "title": "Diabetes Guidelines",
            "snippet": "Metformin reduces hepatic gluconeogenesis and is first-line for type 2 diabetes.",
            "domain": "medical",
        },
        {
            "source_id": "[S2]",
            "title": "Oncology Pathways",
            "snippet": "KRAS G12C mutation constitutively activates downstream MAPK signaling cascades.",
            "domain": "biomedical",
        },
    ]
    answer = "Metformin reduces hepatic glucose production [S1]. KRAS G12C activates MAPK signaling [S2]."
    response = engine.verify_answer_claims(answer, sources, domain="mixed")

    assert response.evidence_verified is True
    assert len(response.claims) == 2
    assert response.claims[0].status == ClaimVerificationStatus.SUPPORTED
    assert response.claims[1].status == ClaimVerificationStatus.SUPPORTED
    assert response.claims[0].domain == "medical"
    assert response.claims[1].domain == "biomedical"


def test_verification_engine_require_calibration_policy():
    engine = VerificationEngine()
    sources = [
        {
            "source_id": "[S1]",
            "title": "Clinical Study",
            "snippet": "Metformin reduces hepatic gluconeogenesis and is first-line for type 2 diabetes.",
            "domain": "medical",
        }
    ]
    answer = "Metformin reduces hepatic glucose production [S1]."
    # When require_calibration=True, uncalibrated baselines must keep evidence_verified=False
    response = engine.verify_answer_claims(answer, sources, domain="medical", require_calibration=True)

    assert response.evidence_verified is False
    assert "uncertified" in response.decision_reason.lower()
    assert "pending" in response.decision_reason.lower()


def test_verification_metrics_empirical_audit():
    audit = VerificationMetrics.generate_empirical_evaluation_audit()
    assert audit["mednli_evaluation_status"]["access"] == "pending_physionet_credentialing"
    assert audit["mednli_evaluation_status"]["fine_tuning"] is False
    assert audit["bionli_evaluation_status"]["is_native_three_class"] is False
    assert audit["human_review_status"]["template_total_pairs"] == 120
    assert audit["calibration_status"]["calibrated_on_production_corpus"] is False

