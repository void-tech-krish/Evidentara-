"""Regression tests for verification badge gating, conditional notices, and Phase 5 master state."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.domain.domain_classifier import Domain
from app.services.llm.answer_generator import (
    PHASE_1_DISCLAIMER,
    PHASE_4_DISCLAIMER,
    AnswerGenerator,
)
from app.verification.medical_verifier import MedicalVerifier
from app.verification.schemas import ClaimVerificationStatus
from app.verification.verification_engine import VerificationEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
client = TestClient(app)


def test_uncalibrated_supported_claims_keep_evidence_verified_false_when_calibration_required() -> None:
    """When require_calibration=True and uncalibrated, overall evidence_verified stays False without suppressing claim NLI output."""
    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_nli = MagicMock()
    mock_nli.predict_pair.return_value = {
        "label": "entailment",
        "raw_score": 2.6917,
        "raw_logits": {"entailment": 2.6917, "neutral": -1.0792, "contradiction": -1.9881},
        "uncalibrated_probabilities": {"entailment": 0.9687, "neutral": 0.0223, "contradiction": 0.009},
        "confidence": None,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "model_name": "ygivenx/modernbert-base-mednli",
    }
    med_v._nli_model = mock_nli

    engine = VerificationEngine(medical_verifier=med_v)
    resp = engine.verify_answer_claims(
        answer="It is caused by HIV, which attacks and weakens the body's immune system [S1, S2].",
        domain="medical",
        sources=[
            {"source_id": "S1", "domain": "medical", "title": "AIDS", "snippet": "AIDS is caused by HIV."},
            {"source_id": "S2", "domain": "medical", "title": "Immune", "snippet": "HIV weakens the immune system."},
        ],
        require_calibration=True,
    )

    assert resp.evidence_verified is False
    assert "CLAIM EVALUATION COMPLETE — UNCALIBRATED" in resp.decision_reason
    assert len(resp.claims) == 1
    claim = resp.claims[0]
    assert claim.status == ClaimVerificationStatus.SUPPORTED
    assert claim.label == "entailment"
    assert claim.raw_score == 2.6917
    assert claim.raw_logits == {"entailment": 2.6917, "neutral": -1.0792, "contradiction": -1.9881}
    assert claim.calibrated is False
    assert claim.calibration_status == "not_calibrated"
    assert claim.confidence is None


def test_chat_endpoint_enforces_calibration_gating_and_updated_notice() -> None:
    """POST /api/v1/chat preserves genuine NLI outputs while keeping evidence_verified=False when uncalibrated."""
    mock_med_pipe = MagicMock()
    mock_med_pipe.is_index_built.return_value = True
    mock_med_pipe.get_evidence.return_value = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "domain": "medical",
            "title": "AIDS-Related Lymphoma",
            "text": "AIDS is caused by the human immunodeficiency virus (HIV), which attacks and weakens the body's immune system.",
            "reranker_score": 0.98,
        }
    ]
    mock_pipeline_mgr = MagicMock()
    mock_pipeline_mgr.get_medical_pipeline.return_value = mock_med_pipe

    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_nli = MagicMock()
    mock_nli.predict_pair.return_value = {
        "label": "entailment",
        "raw_score": 2.85,
        "raw_logits": {"entailment": 2.85, "neutral": -1.1, "contradiction": -2.0},
        "uncalibrated_probabilities": {"entailment": 0.97, "neutral": 0.02, "contradiction": 0.01},
        "confidence": None,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "model_name": "ygivenx/modernbert-base-mednli",
    }
    med_v._nli_model = mock_nli

    mock_client = MagicMock()
    mock_client.default_model = "gemini-2.5-flash"
    mock_client.generate_response.return_value = (
        "AIDS is caused by HIV, which weakens the immune system [S1]."
    )
    real_gen = AnswerGenerator(client=mock_client)

    with (
        patch("app.api.routes.chat.get_pipeline_manager", return_value=mock_pipeline_mgr),
        patch(
            "app.api.routes.chat.AnswerGenerator.generate_grounded_answer",
            side_effect=real_gen.generate_grounded_answer,
        ),
        patch("app.verification.verification_engine.load_medical_verifier", return_value=med_v),
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "What causes AIDS?",
                "domain": "medical",
                "enable_rag": True,
                "enable_verification": True,
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_verified"] is False
    assert "CLAIM EVALUATION COMPLETE — UNCALIBRATED" in data["decision_reason"]
    assert "scheduled for Phase 5" not in data["disclaimer"]
    assert "Model outputs remain uncalibrated" in data["disclaimer"]
    assert len(data["claims"]) == 1
    assert data["claims"][0]["status"] == "supported"
    assert data["claims"][0]["calibrated"] is False
    assert data["claims"][0]["calibration_status"] == "not_calibrated"
    assert data["claims"][0]["confidence"] is None


def test_conditional_phase1_and_updated_phase5_notices() -> None:
    """Direct-LLM uses PHASE_1_DISCLAIMER while grounded RAG excludes outdated Phase 5 scheduling text."""
    mock_client = MagicMock()
    mock_client.default_model = "gemini-2.5-flash"
    mock_client.generate_response.return_value = "Direct response without retrieval."
    gen = AnswerGenerator(client=mock_client)

    direct_res = gen.generate_answer("What is HIV?", domain=Domain.MEDICAL)
    assert direct_res.pipeline_status == "llm_only"
    assert direct_res.disclaimer == PHASE_1_DISCLAIMER

    assert "scheduled for Phase 5" not in PHASE_4_DISCLAIMER
    assert "Medical and Biomedical claim-level NLI evaluation is active" in PHASE_4_DISCLAIMER

    mock_client.generate_response.return_value = "HIV causes AIDS [S1]."
    grounded_res = gen.generate_grounded_answer(
        query="What causes AIDS?",
        domain=Domain.MEDICAL,
        evidence=[{"chunk_id": "c1", "title": "AIDS", "text": "AIDS is caused by HIV."}],
    )
    assert grounded_res.pipeline_status == "rag_grounded"
    assert grounded_res.disclaimer == PHASE_4_DISCLAIMER


def test_frontend_verification_badge_gating_and_conditional_notices() -> None:
    """Frontend components never render green Verified badges on uncalibrated claims and gate Phase 1 warnings."""
    bubble_src = (REPO_ROOT / "frontend" / "src" / "components" / "chat" / "MessageBubble.tsx").read_text(
        encoding="utf-8"
    )
    panel_src = (REPO_ROOT / "frontend" / "src" / "components" / "chat" / "SourcePanel.tsx").read_text(
        encoding="utf-8"
    )
    aichat_src = (REPO_ROOT / "frontend" / "src" / "pages" / "AIChat.tsx").read_text(encoding="utf-8")

    assert "CLAIM EVALUATION COMPLETE — UNCALIBRATED" in bubble_src
    assert "EVALUATION COMPLETE — UNVERIFIED" in bubble_src
    assert "hasUncalibratedClaims" in bubble_src
    assert "const isDirectLlmWithoutRetrieval = message.pipeline_status === 'llm_only';" in bubble_src
    assert "domain={message.domain}" in bubble_src
    assert "Model outputs remain uncalibrated" in bubble_src

    assert "CLAIM EVALUATION COMPLETE — UNCALIBRATED" in panel_src
    assert "EVALUATION COMPLETE — UNVERIFIED" in panel_src
    assert "Incomplete / Unverified" not in panel_src
    assert "Retrieved — Not Cited" in panel_src
    assert "Uncited claim" in panel_src
    assert "boundCitationIds" in panel_src
    assert "showMedicalCard" in panel_src
    assert "showBioCard = hasBiomedicalScope && Boolean(bioResearch)" in panel_src
    assert "hasMedicalScope" in panel_src
    assert "hasBiomedicalScope" in panel_src
    assert "retrievalStatus === 'grounded' || retrievalStatus === 'success'" in panel_src
    assert "hasUncalibratedClaims" in panel_src
    assert "Score unavailable" in panel_src
    assert "invalid_source_ids" in panel_src

    assert "Claim-level verification (MedNLI/BioNLI) is scheduled for Phase 5." not in bubble_src
    assert "Medical and Biomedical claim-level NLI evaluation is active." in bubble_src
    assert "scheduled for Phase 5" not in panel_src
    assert "scheduled for Phase 5" not in aichat_src
    assert "Uncalibrated" in aichat_src


def test_chat_endpoint_marks_unbound_sources_not_cited() -> None:
    """Retrieved sources not bound to any extracted atomic claim stay source.cited=False rather than auto-binding."""
    mock_med_pipe = MagicMock()
    mock_med_pipe.is_index_built.return_value = True
    mock_med_pipe.get_evidence.return_value = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "domain": "medical",
            "title": "AIDS-Related Lymphoma",
            "text": "AIDS is caused by the human immunodeficiency virus (HIV).",
            "reranker_score": 0.98,
        }
    ]
    mock_pipeline_mgr = MagicMock()
    mock_pipeline_mgr.get_medical_pipeline.return_value = mock_med_pipe

    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_nli = MagicMock()
    med_v._nli_model = mock_nli

    mock_client = MagicMock()
    mock_client.default_model = "gemini-2.5-flash"
    # Short fragment "See [S1]." is skipped by ClaimExtractor, leaving factual claim uncited
    mock_client.generate_response.return_value = (
        "See [S1]. AIDS is caused by HIV without attaching a source reference."
    )
    real_gen = AnswerGenerator(client=mock_client)

    with (
        patch("app.api.routes.chat.get_pipeline_manager", return_value=mock_pipeline_mgr),
        patch(
            "app.api.routes.chat.AnswerGenerator.generate_grounded_answer",
            side_effect=real_gen.generate_grounded_answer,
        ),
        patch("app.verification.verification_engine.load_medical_verifier", return_value=med_v),
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "What causes AIDS?",
                "domain": "medical",
                "enable_rag": True,
                "enable_verification": True,
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["evidence_verified"] is False
    assert data["claims"][0]["source_ids"] == []
    assert data["sources"][0]["cited"] is False
    mock_nli.predict_pair.assert_not_called()


def test_screenshot_scenario_uncited_claim_never_shows_sources_as_cited() -> None:
    """Exact screenshot guard: when factual claim C1 has no bound citation, retrieved S1/S2 must have cited=False."""
    mock_med_pipe = MagicMock()
    mock_med_pipe.is_index_built.return_value = True
    mock_med_pipe.get_evidence.return_value = [
        {
            "chunk_id": "c1",
            "document_id": "d1",
            "domain": "medical",
            "title": "AIDS-Related Lymphoma",
            "text": "AIDS is caused by the human immunodeficiency virus (HIV).",
            "reranker_score": 0.99,
        },
        {
            "chunk_id": "c2",
            "document_id": "d2",
            "domain": "medical",
            "title": "HIV Mechanism",
            "text": "HIV attacks and weakens the body's immune system.",
            "reranker_score": 0.96,
        },
    ]
    mock_pipeline_mgr = MagicMock()
    mock_pipeline_mgr.get_medical_pipeline.return_value = mock_med_pipe

    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_nli = MagicMock()
    med_v._nli_model = mock_nli

    mock_client = MagicMock()
    mock_client.default_model = "gemini-2.5-flash"
    # "See [S1, S2]." is skipped by ClaimExtractor; C1 lacks bound citations
    mock_client.generate_response.return_value = (
        "AIDS is caused by the human immunodeficiency virus (HIV). See [S1, S2]."
    )
    real_gen = AnswerGenerator(client=mock_client)

    with (
        patch("app.api.routes.chat.get_pipeline_manager", return_value=mock_pipeline_mgr),
        patch(
            "app.api.routes.chat.AnswerGenerator.generate_grounded_answer",
            side_effect=real_gen.generate_grounded_answer,
        ),
        patch("app.verification.verification_engine.load_medical_verifier", return_value=med_v),
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "What causes AIDS?",
                "domain": "medical",
                "enable_rag": True,
                "enable_verification": True,
                "top_k": 3,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert len(data["claims"]) == 1
    assert data["claims"][0]["model_name"] == "N/A (Uncited claim)"
    assert data["claims"][0]["source_ids"] == []
    assert len(data["sources"]) == 2
    assert all(src["cited"] is False for src in data["sources"])
    assert data["evidence_verified"] is False
    mock_nli.predict_pair.assert_not_called()


def test_sparse_mixed_domain_source_map_preserves_explicit_source_ids() -> None:
    """build_source_map must never let sparse positional index overwrite an explicit S3 source with S4."""
    engine = VerificationEngine()
    sources = [
        {"source_id": "S1", "domain": "medical", "title": "AIDS", "snippet": "AIDS is caused by HIV."},
        {"source_id": "S3", "domain": "medical", "title": "Anal Cancer", "snippet": "HIV causes AIDS."},
        {"source_id": "S4", "domain": "biomedical", "title": "TNF-alpha", "snippet": "TNF-alpha signaling."},
        {"source_id": "S6", "domain": "biomedical", "title": "Monocytes", "snippet": "CD4+ T cells."},
    ]
    source_map = engine.build_source_map(sources)
    assert source_map["[S3]"]["domain"] == "medical"
    assert source_map["[S3]"]["title"] == "Anal Cancer"
    assert source_map["[S4]"]["domain"] == "biomedical"
    assert "[S2]" not in source_map


def test_direct_llm_route_sets_llm_only_and_disabled_retrieval_status() -> None:
    """enable_rag=False emits pipeline_status='llm_only', retrieval_status='disabled', and PHASE_1_DISCLAIMER."""
    mock_client = MagicMock()
    mock_client.default_model = "gemini-2.5-flash"
    mock_client.generate_response.return_value = "Direct zero-shot answer."
    real_gen = AnswerGenerator(client=mock_client)

    with patch(
        "app.api.routes.chat.AnswerGenerator.generate_answer",
        side_effect=real_gen.generate_answer,
    ):
        response = client.post(
            "/api/v1/chat",
            json={
                "question": "What is hypertension?",
                "domain": "medical",
                "enable_rag": False,
                "enable_verification": False,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["pipeline_status"] == "llm_only"
    assert data["retrieval_status"] == "disabled"
    assert data["disclaimer"] == PHASE_1_DISCLAIMER
    assert data["sources"] == []


def test_bionli_activation_env_precedence_and_binary_label_mapping(monkeypatch) -> None:
    """Dev .env activates bionli_biomedbert on CPU while preserving explicit heuristic selection & INCONSISTENT mapping."""
    from app.core.config import Settings
    from app.verification.biomedical_verifier import BiomedicalVerifier
    from app.verification.models.biomedical_nli_model import BioNLIModel
    from app.verification.schemas import CanonicalNLIOutput, NLILabel

    env_settings = Settings()
    assert env_settings.BIOMEDICAL_NLI_BACKEND == "bionli_biomedbert"
    assert env_settings.BIOMEDICAL_NLI_DEVICE == "cpu"

    monkeypatch.setenv("BIOMEDICAL_NLI_BACKEND", "heuristic")
    override_settings = Settings()
    assert override_settings.BIOMEDICAL_NLI_BACKEND == "heuristic"
    assert BiomedicalVerifier(backend="heuristic").backend == "heuristic"

    # CanonicalNLIOutput.predicted_label must map INCONSISTENT -> CONTRADICTION before checking 'consistent' substring
    inconsistent_out = CanonicalNLIOutput(source_id="[S1]", domain="biomedical", label="INCONSISTENT")
    consistent_out = CanonicalNLIOutput(source_id="[S1]", domain="biomedical", label="CONSISTENT")
    assert inconsistent_out.predicted_label == NLILabel.CONTRADICTION
    assert consistent_out.predicted_label == NLILabel.ENTAILMENT

    # Real local BioNLI-BiomedBERT checkpoint executes if present cleanly on CPU
    ckpt = REPO_ROOT / "backend" / "storage" / "models" / "biomedical" / "bionli" / "biomedbert-bionli"
    if ckpt.is_dir():
        model = BioNLIModel(model_path=ckpt, device="cpu")
        assert model.verify_checkpoint() is True
        pred = model.predict_pair(
            premise="Gefitinib inhibits EGFR tyrosine kinase phosphorylation in lung adenocarcinoma cells.",
            hypothesis="Gefitinib inhibits EGFR kinase signaling.",
        )
        assert pred["label"] in {"CONSISTENT", "INCONSISTENT"}
        assert pred["calibrated"] is False
        assert pred["calibration_status"] == "not_calibrated"
        assert pred["confidence"] is None
        assert len(pred["raw_logits"]) == 2
        assert pred["latency_ms"] >= 0.0


def test_biomedical_empty_input_vs_model_failure_semantics() -> None:
    """Empty/whitespace biomedical inputs yield INSUFFICIENT_EVIDENCE/insufficient_input; failures yield MODEL_UNAVAILABLE."""
    from app.verification.biomedical_verifier import BiomedicalVerifier
    from app.verification.models.biomedical_nli_model import BioNLIModelError

    bio_v = BiomedicalVerifier(backend="bionli_biomedbert")
    engine = VerificationEngine(biomedical_verifier=bio_v)

    for claim_text, ev_text in [
        ("Gefitinib inhibits EGFR.", ""),
        ("Gefitinib inhibits EGFR.", "   \n  "),
        ("", "Gefitinib inhibits EGFR tyrosine kinase."),
    ]:
        out = bio_v.verify_biomedical_claim(claim=claim_text, evidence=ev_text, source_id="[S1]")
        assert out.status == "insufficient_input"
        assert out.label == "not_evaluated"
        assert out.raw_score is None
        assert out.confidence is None
        assert out.probabilities is None
        assert out.details.get("latency_ms") is None

    # VerificationEngine over missing/empty biomedical passage
    eng_empty = engine.verify_answer_claims(
        answer="Gefitinib inhibits EGFR [S1].",
        domain="biomedical",
        sources=[{"source_id": "[S1]", "domain": "biomedical", "title": "Empty", "snippet": ""}],
    )
    assert eng_empty.evidence_verified is False
    assert eng_empty.claims[0].status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
    assert eng_empty.claims[0].label == "not_evaluated"
    assert eng_empty.claims[0].raw_score is None
    assert eng_empty.claims[0].confidence is None
    assert eng_empty.claims[0].probabilities is None
    assert eng_empty.claims[0].latency_ms is None
    assert eng_empty.claims[0].evidence_sources[0].status == "insufficient_input"
    assert eng_empty.claims[0].evidence_sources[0].label == "not_evaluated"
    assert eng_empty.claims[0].evidence_sources[0].raw_score is None

    # Actual checkpoint/execution failure yields MODEL_UNAVAILABLE without heuristic fallback
    failing_bio = BiomedicalVerifier(backend="bionli_biomedbert")
    mock_bad_model = MagicMock()
    mock_bad_model.predict_pair.side_effect = BioNLIModelError("Checkpoint missing or SHA mismatch")
    failing_bio._bionli_model = mock_bad_model
    eng_fail = VerificationEngine(biomedical_verifier=failing_bio).verify_answer_claims(
        answer="Gefitinib inhibits EGFR [S1].",
        domain="biomedical",
        sources=[{"source_id": "[S1]", "domain": "biomedical", "title": "EGFR", "snippet": "Gefitinib inhibits EGFR."}],
    )
    assert eng_fail.evidence_verified is False
    assert eng_fail.claims[0].status == ClaimVerificationStatus.MODEL_UNAVAILABLE
    assert eng_fail.claims[0].label == "not_evaluated"
    assert eng_fail.claims[0].latency_ms is None
    assert eng_fail.claims[0].evidence_sources[0].status == "model_unavailable"


def test_verify_and_chat_calibration_policy_consistency() -> None:
    """POST /api/v1/verify and POST /api/v1/chat equivalently enforce MEDICAL_NLI_REQUIRE_CALIBRATION across domains."""
    from app.verification.biomedical_verifier import BiomedicalVerifier

    med_v = MedicalVerifier(backend="modernbert_mednli")
    mock_med = MagicMock()
    mock_med.predict_pair.return_value = {
        "label": "entailment",
        "raw_score": 3.1,
        "raw_logits": {"entailment": 3.1, "neutral": -1.2, "contradiction": -2.0},
        "uncalibrated_probabilities": {"entailment": 0.98, "neutral": 0.01, "contradiction": 0.01},
        "confidence": None,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "model_name": "ygivenx/modernbert-base-mednli",
        "latency_ms": 18.4,
    }
    med_v._nli_model = mock_med

    bio_v = BiomedicalVerifier(backend="bionli_biomedbert")
    mock_bio = MagicMock()
    mock_bio.predict_pair.return_value = {
        "model_name": "BioNLI-BiomedBERT",
        "native_task": "binary_mechanistic_consistency",
        "label": "CONSISTENT",
        "class_probabilities": {"inconsistent": 0.1, "consistent": 0.9},
        "raw_logits": [-1.1, 1.1],
        "raw_score": 1.1,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "confidence": None,
        "status": "evaluated",
        "latency_ms": 42.1,
    }
    bio_v._bionli_model = mock_bio

    with (
        patch("app.api.routes.verification.load_medical_verifier", return_value=med_v),
        patch("app.api.routes.verification.load_biomedical_verifier", return_value=bio_v),
    ):
        for payload in (
            {
                "answer": "Metformin lowers blood glucose [S1].",
                "domain": "medical",
                "sources": [{"source_id": "[S1]", "domain": "medical", "snippet": "Metformin lowers glucose."}],
            },
            {
                "answer": "Gefitinib inhibits EGFR signaling [S1].",
                "domain": "biomedical",
                "sources": [{"source_id": "[S1]", "domain": "biomedical", "snippet": "Gefitinib inhibits EGFR."}],
            },
            {
                "answer": "Metformin lowers glucose [S1]. Gefitinib inhibits EGFR [S2].",
                "domain": "mixed",
                "sources": [
                    {"source_id": "[S1]", "domain": "medical", "snippet": "Metformin lowers glucose."},
                    {"source_id": "[S2]", "domain": "biomedical", "snippet": "Gefitinib inhibits EGFR."},
                ],
            },
        ):
            resp = client.post("/api/v1/verify", json=payload)
            assert resp.status_code == 200
            body = resp.json()
            assert body["evidence_verified"] is False
            for c in body["claims"]:
                assert c["calibrated"] is False
                assert c["calibration_status"] == "not_calibrated"
                assert c["confidence"] is None


def test_medical_nli_real_latency_and_unavailable_null_latency() -> None:
    """MedicalNLIModel & MedicalVerifier measure non-null ms latency for inference and return None on empty/failure."""
    med_v = MedicalVerifier(backend="modernbert_mednli")
    empty_out = med_v.verify_medical_claim("", "Some medical evidence.", "[S1]")
    assert empty_out.status == "insufficient_input"
    assert empty_out.details.get("latency_ms") is None

    failing_v = MedicalVerifier(backend="modernbert_mednli")
    bad_mdl = MagicMock()
    bad_mdl.predict_pair.side_effect = RuntimeError("Load failure")
    failing_v._nli_model = bad_mdl
    fail_out = failing_v.verify_medical_claim("AIDS is caused by HIV.", "AIDS is caused by HIV.", "[S1]")
    assert fail_out.status == "model_unavailable"
    assert fail_out.details.get("latency_ms") is None

    ckpt = REPO_ROOT / "backend" / "storage" / "models" / "medical" / "modernbert-base-mednli"
    if ckpt.is_dir():
        real_med = MedicalVerifier(backend="modernbert_mednli")
        eng = VerificationEngine(medical_verifier=real_med)
        resp = eng.verify_answer_claims(
            answer="AIDS is caused by HIV [S1].",
            domain="medical",
            sources=[{"source_id": "[S1]", "domain": "medical", "snippet": "AIDS is caused by the human immunodeficiency virus (HIV)."}],
            require_calibration=True,
        )
        assert resp.evidence_verified is False
        c = resp.claims[0]
        assert isinstance(c.latency_ms, float)
        assert c.latency_ms > 0.0
        assert c.evidence_sources[0].latency_ms == c.latency_ms


def test_phase5_3_4_5_two_reviewer_state_and_checkpoint_integrity() -> None:
    """Exactly two reviewer slots exist with zero owner template, blocked IAA/calibration, and untouched checkpoints."""
    phase5_3_dir = REPO_ROOT / "backend" / "research" / "experiments" / "phase5_3_human_annotation"
    assert not (phase5_3_dir / "project_owner").exists()
    assert not (phase5_3_dir / "reviewer_collection" / "project_owner").exists()

    status_path = phase5_3_dir / "reviewer_collection" / "annotation_collection_status.json"
    status_data = json.loads(status_path.read_text(encoding="utf-8"))
    assert status_data["annotations_received_count"] == 0
    assert status_data["reviewer_A_received"] == 0
    assert status_data["reviewer_B_received"] == 0
    assert status_data["fully_annotated_pairs"] == 0
    assert status_data["phase5_4_ready"] is False
    assert status_data["inter_annotator_agreement_status"] == "not_estimable"

    iaa_manifest = json.loads(
        (REPO_ROOT / "backend" / "research" / "experiments" / "phase5_4_inter_annotator_agreement" / "phase5_4_dataset_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert iaa_manifest["phase5_4_status"] == "BLOCKED_PREFLIGHT"
    assert iaa_manifest["phase5_4_complete"] is False

    cal_report = json.loads(
        (REPO_ROOT / "backend" / "research" / "experiments" / "phase5_5_calibration" / "phase5_5_calibration_readiness_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert cal_report["calibration_status"] == "not_calibrated"
    assert cal_report["calibrated"] is False
    assert cal_report["confidence"] is None
    assert cal_report["calibration_readiness"] == "CALIBRATION_NOT_READY"

    med_manifest = json.loads(
        (REPO_ROOT / "backend" / "storage" / "models" / "medical" / "modernbert-base-mednli" / "model_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    bio_checksums = json.loads(
        (REPO_ROOT / "backend" / "storage" / "models" / "biomedical" / "bionli" / "biomedbert-bionli" / "checksums.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        med_manifest["files"]["model.safetensors"]["sha256"]
        == "865233d4f74e5039c91b07e17d685384671c11b031d1174a03b1a184791b384f"
    )
    assert bio_checksums["model.safetensors"] == "4a9fdcc81e70428e3919f9d25c2b19f27246cea1418b717658214a28dab67bd4"
