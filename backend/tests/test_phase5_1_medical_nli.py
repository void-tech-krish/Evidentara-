"""Automated Unit Tests for Phase 5.1: Medical NLI Pretrained Model Integration.

Validates:
1. MedicalNLIModel wrapper architecture, loading, unloading, and status reporting.
2. Directional Premise-Hypothesis inference (Premise=evidence, Hypothesis=claim).
3. Canonical 3-way label resolution (entailment, neutral, contradiction).
4. Strict uncalibrated probability tracking (confidence is None, calibrated is False).
5. MedicalVerifier backend switching between heuristic and modernbert_mednli.
6. Graceful fallback from transformer to heuristic upon exception.
7. VerificationEngine decision policy and schema propagation.
8. API endpoints for model status and lifecycle control.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.verification.medical_verifier import MedicalVerifier
from app.verification.models.medical_nli_model import (
    MedicalNLIModel,
    MedicalNLIModelError,
    get_medical_nli_model,
)
from app.verification.schemas import ClaimVerificationStatus
from app.verification.verification_engine import VerificationEngine


@pytest.fixture(autouse=True)
def reset_cached_verifier():
    """Ensure medical verifier cached state is pristine before and after each test."""
    import app.verification.medical_verifier as mv

    mv._cached_verifier = None
    yield
    mv._cached_verifier = None


# ---------------------------------------------------------------------------
# 1. MedicalNLIModel Unit Tests
# ---------------------------------------------------------------------------


class TestMedicalNLIModel:
    """Unit tests for MedicalNLIModel class."""

    def test_initialization_defaults(self, tmp_path: Path) -> None:
        """Verify default parameters, labels, and unloaded state."""
        model = MedicalNLIModel(
            model_id="test/medical-nli",
            model_path=tmp_path,
            device="cpu",
        )
        assert model.model_id == "test/medical-nli"
        assert model.model_path == tmp_path.resolve()
        assert model.device == "cpu"
        assert not model.is_loaded()
        assert model.id2label == {0: "entailment", 1: "neutral", 2: "contradiction"}
        assert model.label2id == {"entailment": 0, "neutral": 1, "contradiction": 2}

    def test_verify_checkpoint_missing_files(self, tmp_path: Path) -> None:
        """Verify checkpoint verification returns False when files are absent."""
        model = MedicalNLIModel(model_path=tmp_path)
        assert not model.verify_checkpoint()

    def test_verify_checkpoint_all_files_present(self, tmp_path: Path) -> None:
        """Verify checkpoint verification returns True when all required artifacts exist."""
        required = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
        for f in required:
            (tmp_path / f).write_text("{}", encoding="utf-8")

        model = MedicalNLIModel(model_path=tmp_path)
        assert model.verify_checkpoint()

    def test_load_model_missing_checkpoint_raises(self, tmp_path: Path) -> None:
        """Loading a non-existent checkpoint must raise MedicalNLIModelError."""
        model = MedicalNLIModel(model_path=tmp_path / "non_existent_dir")
        with pytest.raises(MedicalNLIModelError, match="checkpoint incomplete"):
            model.load_model()

    def test_predict_pair_mocked(self, tmp_path: Path) -> None:
        """Validate predict_pair output structure and directional tokenization."""
        model = MedicalNLIModel(
            model_id="ygivenx/modernbert-base-mednli",
            model_path=tmp_path,
            device="cpu",
        )

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": MagicMock(to=MagicMock(return_value="t_ids")),
            "attention_mask": MagicMock(to=MagicMock(return_value="t_mask")),
        }

        # Mock logits shape (1, 3): [entailment, neutral, contradiction]
        import torch

        tensor_logits = torch.tensor([[3.5, -0.5, -3.0]])
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([MagicMock(device=torch.device("cpu"))])
        mock_model.return_value = MagicMock(logits=tensor_logits)

        model._tokenizer = mock_tokenizer
        model._model = mock_model

        premise = "Patient was diagnosed with type 2 diabetes mellitus."
        hypothesis = "The patient has diabetes."

        res = model.predict_pair(premise=premise, hypothesis=hypothesis)

        # Directional check: tokenizer was invoked with (premise, hypothesis) in exact order
        mock_tokenizer.assert_called_once()
        args, kwargs = mock_tokenizer.call_args
        assert args[0] == [premise]
        assert args[1] == [hypothesis]

        # Structure checks
        assert res["label"] == "entailment"
        assert res["raw_score"] == pytest.approx(3.5, abs=0.01)
        assert res["confidence"] is None  # Must remain None (uncalibrated)
        assert res["calibrated"] is False
        assert res["calibration_status"] == "not_calibrated"
        assert res["model_name"] == "ygivenx/modernbert-base-mednli"
        assert "entailment" in res["raw_logits"]
        assert "contradiction" in res["raw_logits"]
        assert "neutral" in res["raw_logits"]
        assert res["uncalibrated_probabilities"]["entailment"] > 0.90

    def test_predict_batch_empty(self) -> None:
        """Batch prediction on empty list returns empty list."""
        model = MedicalNLIModel()
        assert model.predict_batch([]) == []

    def test_unload_model_lifecycle(self, tmp_path: Path) -> None:
        """Verify unload_model releases model and tokenizer references."""
        model = MedicalNLIModel(model_path=tmp_path)
        model._tokenizer = MagicMock()
        model._model = MagicMock()
        assert model.is_loaded()

        model.unload_model()
        assert not model.is_loaded()
        assert model._model is None
        assert model._tokenizer is None

    def test_get_model_status_structure(self, tmp_path: Path) -> None:
        """Verify comprehensive diagnostic status fields."""
        model = MedicalNLIModel(
            model_id="test/mednli",
            model_path=tmp_path,
            device="cpu",
        )
        status = model.get_model_status()
        assert status["model_id"] == "test/mednli"
        assert status["device"] == "cpu"
        assert status["is_loaded"] is False
        assert status["is_calibrated"] is False
        assert status["calibration_status"] == "not_calibrated"
        assert status["num_labels"] == 3
        assert status["id2label"] == {0: "entailment", 1: "neutral", 2: "contradiction"}

    def test_singleton_accessor(self) -> None:
        """Verify get_medical_nli_model returns consistent singleton instance."""
        inst1 = get_medical_nli_model()
        inst2 = get_medical_nli_model()
        assert inst1 is inst2


# ---------------------------------------------------------------------------
# 2. MedicalVerifier ModernBERT Integration Tests
# ---------------------------------------------------------------------------


class TestMedicalVerifierIntegration:
    """Tests for MedicalVerifier with modernbert_mednli backend."""

    def test_empty_inputs_return_neutral(self) -> None:
        """Empty claim or evidence returns neutral with insufficient_input status."""
        verifier = MedicalVerifier(backend="modernbert_mednli")
        out = verifier.verify_medical_claim("", "Some evidence")
        assert out.label == "neutral"
        assert out.status == "insufficient_input"
        assert out.confidence is None

    def test_modernbert_backend_entailment(self) -> None:
        """Mocked transformer predicting entailment produces expected CanonicalNLIOutput."""
        verifier = MedicalVerifier(backend="modernbert_mednli")

        mock_nli = MagicMock()
        mock_nli.predict_pair.return_value = {
            "label": "entailment",
            "raw_score": 3.42,
            "raw_logits": {"entailment": 3.42, "neutral": -0.81, "contradiction": -2.61},
            "uncalibrated_probabilities": {"entailment": 0.965, "neutral": 0.025, "contradiction": 0.010},
            "confidence": None,
            "calibrated": False,
            "calibration_status": "not_calibrated",
            "model_name": "ygivenx/modernbert-base-mednli",
        }
        verifier._nli_model = mock_nli

        out = verifier.verify_medical_claim(
            claim="Patient has diabetes.",
            evidence="Patient diagnosed with diabetes mellitus.",
            source_id="[S1]",
        )

        assert out.label == "entailment"
        assert out.raw_score == pytest.approx(3.42, abs=0.01)
        assert out.confidence is None  # Strictly uncalibrated
        assert out.calibrated is False
        assert out.calibration_status == "not_calibrated"
        assert out.details["model_backend"] == "modernbert_mednli"
        assert out.details["contradiction_detected"] is False

    def test_modernbert_backend_contradiction(self) -> None:
        """Mocked transformer predicting contradiction produces contradiction output."""
        verifier = MedicalVerifier(backend="modernbert_mednli")

        mock_nli = MagicMock()
        mock_nli.predict_pair.return_value = {
            "label": "contradiction",
            "raw_score": 3.89,
            "raw_logits": {"entailment": -2.5, "neutral": -1.3, "contradiction": 3.89},
            "uncalibrated_probabilities": {"entailment": 0.002, "neutral": 0.006, "contradiction": 0.992},
            "confidence": None,
            "calibrated": False,
            "calibration_status": "not_calibrated",
            "model_name": "ygivenx/modernbert-base-mednli",
        }
        verifier._nli_model = mock_nli

        out = verifier.verify_medical_claim(
            claim="The tumor was benign.",
            evidence="Biopsy confirmed invasive metastatic adenocarcinoma.",
            source_id="[S2]",
        )

        assert out.label == "contradiction"
        assert out.details["contradiction_detected"] is True
        assert out.confidence is None

    def test_modernbert_no_silent_fallback_when_unavailable(self) -> None:
        """When ModernBERT fails or is unavailable, verifier returns model_unavailable without heuristic fallback."""
        verifier = MedicalVerifier(backend="modernbert_mednli")

        mock_nli = MagicMock()
        mock_nli.predict_pair.side_effect = RuntimeError("Checkpoint missing or memory allocation failure")
        verifier._nli_model = mock_nli

        # Pair with overlapping terms that would have matched heuristic
        out = verifier.verify_medical_claim(
            claim="Metformin is indicated for glycemic control in type 2 diabetes.",
            evidence="Metformin is widely indicated for glycemic control in adult patients with type 2 diabetes.",
            source_id="[S1]",
        )

        assert out.status == "model_unavailable"
        assert out.label == "not_evaluated"
        assert out.details["model_backend"] == "modernbert_mednli"
        assert "Silent heuristic fallback is strictly disabled" in out.details["reason"]
        assert "overlap_ratio" not in out.details  # Proves heuristic was NOT silently executed

    def test_heuristic_backend_explicit_selection(self) -> None:
        """Heuristic baseline remains available for explicit selection."""
        verifier = MedicalVerifier(backend="heuristic")
        assert verifier.backend == "heuristic"

        out = verifier.verify_medical_claim(
            claim="Metformin reduces hepatic glucose production.",
            evidence="Metformin significantly reduces hepatic glucose output in diabetes.",
            source_id="[S1]",
        )

        assert out.label == "entailment"
        assert out.details["model_backend"] == "heuristic"
        assert "overlap_ratio" in out.details

    def test_verify_medical_claims_batch_failure_no_fallback(self) -> None:
        """Batch ModernBERT failure returns model_unavailable without silent fallback."""
        verifier = MedicalVerifier(backend="modernbert_mednli")
        mock_nli = MagicMock()
        mock_nli.predict_batch.side_effect = RuntimeError("Batch tensor allocation failure")
        verifier._nli_model = mock_nli

        pairs = [
            ("Patient has diabetes.", "Patient was diagnosed with diabetes.", "[S1]"),
            ("Tumor is benign.", "Biopsy confirmed malignant carcinoma.", "[S2]"),
        ]
        results = verifier.verify_medical_claims(pairs)
        assert len(results) == 2
        for r in results:
            assert r.status == "model_unavailable"
            assert r.label == "not_evaluated"
            assert r.details["model_backend"] == "modernbert_mednli"
            assert "Silent heuristic fallback is strictly disabled" in r.details["reason"]

    def test_verify_medical_claims_batch(self) -> None:
        """Test verify_medical_claims batching with modernbert_mednli."""
        verifier = MedicalVerifier(backend="modernbert_mednli")

        mock_nli = MagicMock()
        mock_nli.predict_batch.return_value = [
            {
                "label": "entailment",
                "raw_score": 2.8,
                "raw_logits": {"entailment": 2.8, "neutral": -0.5, "contradiction": -2.3},
                "uncalibrated_probabilities": {"entailment": 0.95, "neutral": 0.04, "contradiction": 0.01},
                "confidence": None,
                "calibrated": False,
                "calibration_status": "not_calibrated",
                "model_name": "ygivenx/modernbert-base-mednli",
            },
            {
                "label": "contradiction",
                "raw_score": 3.1,
                "raw_logits": {"entailment": -2.0, "neutral": -1.0, "contradiction": 3.1},
                "uncalibrated_probabilities": {"entailment": 0.01, "neutral": 0.02, "contradiction": 0.97},
                "confidence": None,
                "calibrated": False,
                "calibration_status": "not_calibrated",
                "model_name": "ygivenx/modernbert-base-mednli",
            },
        ]
        verifier._nli_model = mock_nli

        pairs = [
            ("Patient has diabetes.", "Patient was diagnosed with diabetes.", "[S1]"),
            ("Tumor is benign.", "Biopsy confirmed malignant carcinoma.", "[S2]"),
        ]
        results = verifier.verify_medical_claims(pairs)
        assert len(results) == 2
        assert results[0].label == "entailment"
        assert results[1].label == "contradiction"


# ---------------------------------------------------------------------------
# 3. VerificationEngine End-to-End Decision Policy Tests
# ---------------------------------------------------------------------------


class TestVerificationEngineModernBERT:
    """Tests for VerificationEngine decision policy using ModernBERT."""

    def test_answer_verification_with_modernbert_entailment(self) -> None:
        """Answer with valid citations entailed by ModernBERT is evaluated."""
        engine = VerificationEngine()
        mock_nli = MagicMock()
        mock_nli.predict_pair.return_value = {
            "label": "entailment",
            "raw_score": 3.1,
            "raw_logits": {"entailment": 3.1, "neutral": -0.8, "contradiction": -2.3},
            "uncalibrated_probabilities": {"entailment": 0.96, "neutral": 0.03, "contradiction": 0.01},
            "confidence": None,
            "calibrated": False,
            "calibration_status": "not_calibrated",
            "model_name": "ygivenx/modernbert-base-mednli",
        }
        custom_verifier = MedicalVerifier(backend="modernbert_mednli")
        custom_verifier._nli_model = mock_nli
        engine.medical_verifier = custom_verifier

        answer = "Metformin lowers blood sugar levels in type 2 diabetes [S1]."
        sources = [
            {
                "source_id": "S1",
                "domain": "medical",
                "title": "Diabetes Treatment",
                "snippet": "Metformin effectively lowers blood sugar in adult patients with type 2 diabetes.",
            }
        ]

        resp = engine.verify_answer_claims(answer=answer, domain="medical", sources=sources)
        assert resp.total_claims == 1
        assert resp.supported_claim_count == 1
        assert resp.claims[0].status == ClaimVerificationStatus.SUPPORTED
        assert resp.claims[0].calibrated is False
        assert resp.claims[0].calibration_status == "not_calibrated"
        assert resp.claims[0].evidence_sources[0].raw_logits is not None

    def test_answer_verification_suppression_when_calibration_required(self) -> None:
        """When require_calibration=True, uncalibrated models force evidence_verified=False."""
        engine = VerificationEngine()
        mock_nli = MagicMock()
        mock_nli.predict_pair.return_value = {
            "label": "entailment",
            "raw_score": 3.1,
            "raw_logits": {"entailment": 3.1, "neutral": -0.8, "contradiction": -2.3},
            "uncalibrated_probabilities": {"entailment": 0.96, "neutral": 0.03, "contradiction": 0.01},
            "confidence": None,
            "calibrated": False,
            "calibration_status": "not_calibrated",
            "model_name": "ygivenx/modernbert-base-mednli",
        }
        custom_verifier = MedicalVerifier(backend="modernbert_mednli")
        custom_verifier._nli_model = mock_nli
        engine.medical_verifier = custom_verifier

        answer = "Metformin lowers blood glucose [S1]."
        sources = [
            {
                "source_id": "S1",
                "domain": "medical",
                "title": "Diabetes Guidelines",
                "snippet": "Metformin lowers blood glucose in patients.",
            }
        ]

        # Enforce require_calibration=True
        resp = engine.verify_answer_claims(
            answer=answer,
            domain="medical",
            sources=sources,
            require_calibration=True,
        )
        assert resp.evidence_verified is False
        assert "uncertified" in resp.decision_reason.lower()

    def test_engine_model_unavailable_marks_claim_not_evaluated(self) -> None:
        """When ModernBERT fails or is unavailable, engine marks claims as MODEL_UNAVAILABLE / not_evaluated."""
        engine = VerificationEngine()
        mock_nli = MagicMock()
        mock_nli.predict_pair.side_effect = RuntimeError("Weights corrupted or missing")
        custom_verifier = MedicalVerifier(backend="modernbert_mednli")
        custom_verifier._nli_model = mock_nli
        engine.medical_verifier = custom_verifier

        answer = "Metformin lowers blood glucose [S1]."
        sources = [
            {
                "source_id": "S1",
                "domain": "medical",
                "title": "Diabetes Treatment",
                "snippet": "Metformin lowers blood glucose in diabetes patients.",
            }
        ]

        resp = engine.verify_answer_claims(answer=answer, domain="medical", sources=sources)
        assert resp.total_claims == 1
        assert resp.claims[0].status == ClaimVerificationStatus.MODEL_UNAVAILABLE
        assert resp.claims[0].label == "not_evaluated"
        assert resp.evidence_verified is False
        assert resp.not_evaluated_count == 1
        assert "model unavailable" in resp.decision_reason.lower()


# ---------------------------------------------------------------------------
# 4. API Endpoints Tests
# ---------------------------------------------------------------------------


class TestVerificationAPIEndpoints:
    """Tests for Phase 5.1 Verification API routes."""

    @pytest.fixture
    def client(self) -> TestClient:
        return TestClient(app)

    def test_get_verification_models_endpoint(self, client: TestClient) -> None:
        """GET /api/v1/verification/models returns models status."""
        response = client.get("/api/v1/verification/models")
        assert response.status_code == 200
        data = response.json()
        assert "active_backend" in data
        assert "device" in data
        assert "calibration_required" in data
        assert "models" in data
        assert "medical" in data["models"]
        assert "biomedical" in data["models"]

        med = data["models"]["medical"]
        assert "model_id" in med
        assert "is_loaded" in med
        assert "is_calibrated" in med
        assert med["is_calibrated"] is False
        assert med["calibration_status"] == "not_calibrated"

    def test_post_medical_load_and_unload_endpoints(self, client: TestClient) -> None:
        """POST /api/v1/verification/models/medical/load and unload execute cleanly."""
        with patch.object(MedicalNLIModel, "load_model") as mock_load, patch.object(
            MedicalNLIModel, "unload_model"
        ) as mock_unload:
            load_resp = client.post("/api/v1/verification/models/medical/load")
            assert load_resp.status_code == 200
            assert load_resp.json()["status"] == "success"
            mock_load.assert_called_once()

            unload_resp = client.post("/api/v1/verification/models/medical/unload")
            assert unload_resp.status_code == 200
            assert unload_resp.json()["status"] == "success"
            mock_unload.assert_called_once()
