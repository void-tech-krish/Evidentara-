"""Unit and integration tests for Phase 5.2E BioNLI-BiomedBERT integration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

import app.verification.biomedical_verifier as bio_mod
import app.verification.medical_verifier as med_mod
import app.verification.models.biomedical_nli_model as bio_model_mod
import app.verification.models.medical_nli_model as med_model_mod
from app.main import app
from app.pipelines.mixed_pipeline import MixedPipeline
from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.medical_verifier import MedicalVerifier
from app.verification.models.biomedical_nli_model import BioNLIModel, BioNLIModelError
from app.verification.schemas import ClaimVerificationStatus
from app.verification.verification_engine import VerificationEngine

REAL_CHECKPOINT_DIR = Path("backend/storage/models/biomedical/bionli/biomedbert-bionli")


@pytest.fixture(autouse=True)
def _reset_verifier_singletons() -> None:
    """Prevent singleton leakage across tests."""
    med_mod._cached_verifier = None
    bio_mod._cached_biomedical_verifier = None
    med_model_mod._cached_nli_model = None
    bio_model_mod._cached_bionli_model = None
    yield
    med_mod._cached_verifier = None
    bio_mod._cached_biomedical_verifier = None
    med_model_mod._cached_nli_model = None
    bio_model_mod._cached_bionli_model = None


def _build_valid_mock_checkpoint(ckpt_dir: Path) -> None:
    """Create a valid minimal checkpoint layout with matching SHA-256 checksums."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["BertForSequenceClassification"],
        "num_labels": 2,
        "id2label": {"0": "INCONSISTENT", "1": "CONSISTENT"},
        "label2id": {"INCONSISTENT": 0, "CONSISTENT": 1},
        "max_position_embeddings": 512,
        "vocab_size": 30522,
    }
    meta = {
        "model_id": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "saved_epoch": 3,
        "metrics": {"macro_f1": 0.8365, "balanced_accuracy": 0.8859},
        "status": "uncalibrated_probabilities",
    }
    files_content = {
        "model.safetensors": b"fake-safetensors-payload-for-unit-test",
        "config.json": json.dumps(config).encode("utf-8"),
        "tokenizer.json": b'{"version":"1.0"}',
        "vocab.txt": b"[PAD]\n[CLS]\n[SEP]\n",
        "tokenizer_config.json": b'{"do_lower_case": true}',
        "special_tokens_map.json": b'{"cls_token": "[CLS]"}',
        "training_meta.json": json.dumps(meta).encode("utf-8"),
    }
    checksums = {}
    for fname, content in files_content.items():
        (ckpt_dir / fname).write_bytes(content)
        checksums[fname] = hashlib.sha256(content).hexdigest()
    (ckpt_dir / "checksums.json").write_text(json.dumps(checksums), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Checkpoint Verification, Loading & Error Handling
# ---------------------------------------------------------------------------


def test_real_checkpoint_integrity_verified() -> None:
    """Actual saved BioNLI-BiomedBERT checkpoint passes SHA-256 and label config validation."""
    if not REAL_CHECKPOINT_DIR.is_dir():
        pytest.skip("Saved checkpoint directory not present")
    model = BioNLIModel(model_path=REAL_CHECKPOINT_DIR, device="cpu")
    assert model.verify_checkpoint() is True
    status = model.get_model_status()
    assert status["checkpoint_verified"] is True
    assert status["model_available"] is True
    assert status["is_calibrated"] is False
    assert status["calibration_status"] == "not_calibrated"
    assert status["id2label"] == {0: "INCONSISTENT", 1: "CONSISTENT"}


def test_missing_weights_fails_verification_and_load(tmp_path: Path) -> None:
    """Missing model.safetensors fails verify_checkpoint and raises BioNLIModelError."""
    ckpt = tmp_path / "missing_weights"
    _build_valid_mock_checkpoint(ckpt)
    (ckpt / "model.safetensors").unlink()

    model = BioNLIModel(model_path=ckpt, device="cpu")
    assert model.verify_checkpoint() is False
    with pytest.raises(BioNLIModelError, match="Missing or empty checkpoint files"):
        model.load_model()


def test_corrupted_checkpoint_sha256_mismatch(tmp_path: Path) -> None:
    """Corrupted model.safetensors fails SHA-256 verification."""
    ckpt = tmp_path / "corrupted_ckpt"
    _build_valid_mock_checkpoint(ckpt)
    (ckpt / "model.safetensors").write_bytes(b"tampered-weights")

    model = BioNLIModel(model_path=ckpt, device="cpu")
    assert model.verify_checkpoint() is False
    assert "SHA-256 mismatch" in (model.get_model_status()["verification_error"] or "")
    with pytest.raises(BioNLIModelError, match="SHA-256 mismatch"):
        model.load_model()


def test_corrupted_config_invalid_labels(tmp_path: Path) -> None:
    """Checkpoint with invalid binary label mapping is rejected."""
    ckpt = tmp_path / "bad_labels"
    _build_valid_mock_checkpoint(ckpt)
    bad_cfg = {
        "num_labels": 3,
        "id2label": {"0": "ENTAILMENT", "1": "NEUTRAL", "2": "CONTRADICTION"},
        "label2id": {"ENTAILMENT": 0, "NEUTRAL": 1, "CONTRADICTION": 2},
        "max_position_embeddings": 512,
    }
    raw = json.dumps(bad_cfg).encode("utf-8")
    (ckpt / "config.json").write_bytes(raw)
    checksums = json.loads((ckpt / "checksums.json").read_text(encoding="utf-8"))
    checksums["config.json"] = hashlib.sha256(raw).hexdigest()
    (ckpt / "checksums.json").write_text(json.dumps(checksums), encoding="utf-8")

    model = BioNLIModel(model_path=ckpt, device="cpu")
    assert model.verify_checkpoint() is False
    assert "Expected num_labels=2" in (model.get_model_status()["verification_error"] or "")


# ---------------------------------------------------------------------------
# 2. BioNLIModel Inference, Directionality & Uncalibrated Semantics (Mocked)
# ---------------------------------------------------------------------------


def test_bionli_model_loading_and_inference_direction(tmp_path: Path) -> None:
    """Verifies local_files_only loading, CPU device, premise->hypothesis order, and binary labels."""
    ckpt = tmp_path / "valid_ckpt"
    _build_valid_mock_checkpoint(ckpt)

    captured_calls: list[tuple[list[str], list[str]]] = []

    def fake_tokenizer(premises, hypotheses, **kwargs):
        captured_calls.append((list(premises), list(hypotheses)))
        assert kwargs["truncation"] is True
        assert kwargs["max_length"] == 512
        assert kwargs["return_tensors"] == "pt"
        n = len(premises)
        return {
            "input_ids": torch.ones((n, 8), dtype=torch.long),
            "attention_mask": torch.ones((n, 8), dtype=torch.long),
        }

    fake_model = MagicMock()
    fake_param = torch.nn.Parameter(torch.zeros(1))
    fake_model.parameters.return_value = iter([fake_param])
    fake_model.config.id2label = {"0": "INCONSISTENT", "1": "CONSISTENT"}
    fake_model.config.architectures = ["BertForSequenceClassification"]
    # Two logits: item 0 -> CONSISTENT (idx 1 higher); item 1 -> INCONSISTENT (idx 0 higher)
    fake_model.side_effect = [
        MagicMock(logits=torch.tensor([[-1.2, 2.4]])),
        MagicMock(logits=torch.tensor([[-1.2, 2.4], [2.1, -0.9]])),
    ]

    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tokenizer) as mock_tok_load,
        patch("transformers.AutoModelForSequenceClassification.from_pretrained", return_value=fake_model) as mock_mdl_load,
    ):
        model = BioNLIModel(model_path=ckpt, device="cpu")
        single = model.predict_pair(
            premise="Evidence passage text.",
            hypothesis="Claim hypothesis text.",
        )

        # Verify secure local loading flags
        mock_tok_load.assert_called_once_with(str(ckpt.resolve()), local_files_only=True)
        mock_mdl_load.assert_called_once_with(
            str(ckpt.resolve()),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )

        # Verify CPU placement and strict Premise -> Hypothesis ordering
        fake_model.to.assert_called_with(torch.device("cpu"))
        fake_model.eval.assert_called()
        assert captured_calls[0] == (["Evidence passage text."], ["Claim hypothesis text."])

        assert single["model_name"] == "BioNLI-BiomedBERT"
        assert single["native_task"] == "binary_mechanistic_consistency"
        assert single["label"] == "CONSISTENT"
        assert single["calibrated"] is False
        assert single["calibration_status"] == "not_calibrated"
        assert single["confidence"] is None
        assert single["status"] == "evaluated"
        assert len(single["raw_logits"]) == 2
        assert "consistent" in single["class_probabilities"]
        assert "inconsistent" in single["class_probabilities"]

        # Batch inference
        fake_model.parameters.return_value = iter([fake_param])
        batch = model.predict_batch([
            ("Premise A.", "Hypothesis A."),
            ("Premise B.", "Hypothesis B."),
        ])
        assert len(batch) == 2
        assert batch[0]["label"] == "CONSISTENT"
        assert batch[1]["label"] == "INCONSISTENT"


# ---------------------------------------------------------------------------
# 3. BiomedicalVerifier Explicit Backend Selection & No-Silent-Fallback
# ---------------------------------------------------------------------------


def test_explicit_heuristic_vs_bionli_selection() -> None:
    """Heuristic runs when selected; bionli_biomedbert runs when explicitly selected."""
    heur = BiomedicalVerifier(backend="heuristic")
    assert heur.backend == "heuristic"
    res = heur.verify_biomedical_claim(
        claim="BRCA1 suppresses tumor growth.",
        evidence="BRCA1 suppresses tumor growth in mammary tissue.",
    )
    assert res.details["model_backend"] == "heuristic"
    assert res.label == "entailment"

    with pytest.raises(ValueError, match="Unsupported biomedical NLI backend"):
        BiomedicalVerifier(backend="unknown_backend")


def test_bionli_no_silent_fallback_when_model_unavailable() -> None:
    """When bionli_biomedbert fails, returns MODEL_UNAVAILABLE without falling back to heuristic."""
    verifier = BiomedicalVerifier(backend="bionli_biomedbert")
    mock_model = MagicMock()
    mock_model.predict_pair.side_effect = BioNLIModelError("Checkpoint corrupted")
    verifier._bionli_model = mock_model

    out = verifier.verify_biomedical_claim(
        claim="Gefitinib inhibits EGFR.",
        evidence="Gefitinib inhibits EGFR tyrosine kinase.",
        source_id="[S1]",
    )
    assert out.status == "model_unavailable"
    assert out.label == "not_evaluated"
    assert out.calibrated is False
    assert out.calibration_status == "not_calibrated"
    assert out.confidence is None
    assert "Silent heuristic fallback is strictly disabled" in out.details["reason"]


# ---------------------------------------------------------------------------
# 4. VerificationEngine Citation Integration & Mixed-Domain Separation
# ---------------------------------------------------------------------------


def test_verification_engine_biomedical_consistent_remains_unverified_when_uncalibrated() -> None:
    """BioNLI CONSISTENT result preserves binary label and keeps evidence_verified=False while uncalibrated."""
    mock_bio_model = MagicMock()
    mock_bio_model.predict_pair.return_value = {
        "model_name": "BioNLI-BiomedBERT",
        "native_task": "binary_mechanistic_consistency",
        "label": "CONSISTENT",
        "class_probabilities": {"inconsistent": 0.08, "consistent": 0.92},
        "raw_logits": [-1.1, 1.34],
        "raw_score": 1.34,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "confidence": None,
        "status": "evaluated",
        "latency_ms": 42.5,
    }
    bio_verifier = BiomedicalVerifier(backend="bionli_biomedbert")
    bio_verifier._bionli_model = mock_bio_model

    engine = VerificationEngine(
        medical_verifier=MedicalVerifier(backend="heuristic"),
        biomedical_verifier=bio_verifier,
    )

    resp = engine.verify_answer_claims(
        answer="Gefitinib inhibits EGFR tyrosine kinase activity [S1].",
        domain="biomedical",
        sources=[
            {
                "source_id": "[S1]",
                "domain": "biomedical",
                "pmid": "12345678",
                "title": "EGFR Inhibition Study",
                "snippet": "Gefitinib inhibits EGFR tyrosine kinase phosphorylation in NSCLC.",
            }
        ],
    )

    assert resp.total_claims == 1
    assert resp.evidence_verified is False  # Uncalibrated results MUST remain unverified
    assert "uncalibrated" in resp.decision_reason.lower()
    claim = resp.claims[0]
    assert claim.label == "CONSISTENT"
    assert claim.native_task == "binary_mechanistic_consistency"
    assert claim.calibrated is False
    assert claim.calibration_status == "not_calibrated"
    assert claim.confidence is None
    assert claim.evidence_sources[0].pmid == "12345678"
    assert resp.research_models["bionli_biomedbert"]["enabled"] is True
    assert resp.research_models["bionli_biomedbert"]["label"] == "CONSISTENT"


def test_verification_engine_biomedical_model_unavailable_marks_claim_not_evaluated() -> None:
    """Unavailable BioNLI checkpoint marks claim MODEL_UNAVAILABLE and evidence_verified=False."""
    mock_bio_model = MagicMock()
    mock_bio_model.predict_pair.side_effect = BioNLIModelError("Missing safetensors")
    bio_verifier = BiomedicalVerifier(backend="bionli_biomedbert")
    bio_verifier._bionli_model = mock_bio_model

    engine = VerificationEngine(
        medical_verifier=MedicalVerifier(backend="heuristic"),
        biomedical_verifier=bio_verifier,
    )

    resp = engine.verify_answer_claims(
        answer="TP53 regulates apoptosis [S1].",
        domain="biomedical",
        sources=[
            {
                "source_id": "[S1]",
                "domain": "biomedical",
                "snippet": "TP53 regulates apoptosis pathways.",
            }
        ],
    )
    assert resp.evidence_verified is False
    assert resp.not_evaluated_count == 1
    assert resp.claims[0].status == ClaimVerificationStatus.MODEL_UNAVAILABLE
    assert resp.claims[0].label == "not_evaluated"


def test_mixed_domain_separation_medical_and_biomedical() -> None:
    """MixedPipeline keeps Medical 3-way schema distinct from Biomedical binary BioNLI schema."""
    mock_med_model = MagicMock()
    mock_med_model.predict_pair.return_value = {
        "label": "entailment",
        "raw_score": 2.9,
        "raw_logits": {"entailment": 2.9, "neutral": -0.5, "contradiction": -2.4},
        "uncalibrated_probabilities": {"entailment": 0.94, "neutral": 0.04, "contradiction": 0.02},
        "confidence": None,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "model_name": "ygivenx/modernbert-base-mednli",
    }
    med_verifier = MedicalVerifier(backend="modernbert_mednli")
    med_verifier._nli_model = mock_med_model

    mock_bio_model = MagicMock()
    mock_bio_model.predict_pair.return_value = {
        "model_name": "BioNLI-BiomedBERT",
        "native_task": "binary_mechanistic_consistency",
        "label": "INCONSISTENT",
        "class_probabilities": {"inconsistent": 0.85, "consistent": 0.15},
        "raw_logits": [0.9, -0.83],
        "raw_score": 0.9,
        "calibrated": False,
        "calibration_status": "not_calibrated",
        "confidence": None,
        "status": "evaluated",
        "latency_ms": 38.0,
    }
    bio_verifier = BiomedicalVerifier(backend="bionli_biomedbert")
    bio_verifier._bionli_model = mock_bio_model

    mixed = MixedPipeline()
    resp = mixed.verify_mixed_answer(
        answer=(
            "Metformin lowers fasting glucose in diabetic patients [S1]. "
            "Metformin stimulates glucagon secretion via AMPK inhibition [S2]."
        ),
        sources=[
            {
                "source_id": "[S1]",
                "domain": "medical",
                "snippet": "Metformin reduces fasting plasma glucose in type 2 diabetes.",
            },
            {
                "source_id": "[S2]",
                "domain": "biomedical",
                "pmid": "87654321",
                "snippet": "Metformin activates AMPK to suppress hepatic gluconeogenesis.",
            },
        ],
        medical_verifier=med_verifier,
        biomedical_verifier=bio_verifier,
    )

    assert resp.total_claims == 2
    assert resp.evidence_verified is False
    med_claim, bio_claim = resp.claims[0], resp.claims[1]
    assert med_claim.domain == "medical"
    assert med_claim.label == "entailment"
    assert bio_claim.domain == "biomedical"
    assert bio_claim.label == "INCONSISTENT"  # Preserves binary label, not rewritten to contradiction
    assert bio_claim.status == ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
    assert resp.contradicted_claim_count == 0
    assert resp.research_models["bionli_biomedbert"]["label"] == "INCONSISTENT"


# ---------------------------------------------------------------------------
# 5. FastAPI Model Status & Frontend Display Checks
# ---------------------------------------------------------------------------


def test_api_verification_models_status_includes_bionli() -> None:
    """GET /api/v1/verification/models exposes both Medical and Biomedical models and heuristics."""
    client = TestClient(app)
    resp = client.get("/api/v1/verification/models")
    assert resp.status_code == 200
    data = resp.json()

    assert "active_backends" in data
    assert "medical" in data["models"]
    assert "medical_heuristic" in data["models"]
    assert "biomedical" in data["models"]
    assert "biomedical_heuristic" in data["models"]
    assert data["calibration_status"] == "not_calibrated"

    bio = data["models"]["biomedical"]
    assert bio["model_id"] == "BioNLI-BiomedBERT"
    assert bio["native_task"] == "binary_mechanistic_consistency"
    assert bio["is_calibrated"] is False
    assert bio["calibration_status"] == "not_calibrated"


def test_api_biomedical_load_and_unload_endpoints() -> None:
    """POST /api/v1/verification/models/biomedical/load and unload execute cleanly."""
    client = TestClient(app)
    with (
        patch.object(BioNLIModel, "load_model") as mock_load,
        patch.object(BioNLIModel, "unload_model") as mock_unload,
    ):
        load_resp = client.post("/api/v1/verification/models/biomedical/load")
        assert load_resp.status_code == 200
        assert load_resp.json()["status"] == "success"
        mock_load.assert_called_once()

        unload_resp = client.post("/api/v1/verification/models/biomedical/unload")
        assert unload_resp.status_code == 200
        assert unload_resp.json()["status"] == "success"
        mock_unload.assert_called_once()


def test_frontend_components_display_distinct_bionli_labels() -> None:
    """React SourcePanel and MessageBubble define distinct binary BioNLI badges and uncalibrated guards."""
    sp_text = Path("frontend/src/components/chat/SourcePanel.tsx").read_text(encoding="utf-8")
    mb_text = Path("frontend/src/components/chat/MessageBubble.tsx").read_text(encoding="utf-8")

    for required_label in (
        "BIO NLI CONSISTENT",
        "BIO NLI INCONSISTENT",
        "MODEL UNAVAILABLE",
        "NOT EVALUATED",
        "binary_mechanistic_consistency",
        "not_calibrated",
    ):
        assert required_label in sp_text, f"Missing '{required_label}' in SourcePanel.tsx"

    assert "hasUncalibratedBioNLI" in mb_text
    assert "BioNLI Inconsistent (Uncalibrated)" in mb_text
