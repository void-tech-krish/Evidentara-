"""Pretrained Medical Natural Language Inference (NLI) Model Wrapper for Evidentara Phase 5.1.

Wraps the ModernBERT-base-mednli model (ygivenx/modernbert-base-mednli) fine-tuned
on MedNLI for 3-way clinical classification (entailment, neutral, contradiction).

Key Specifications:
- Device: CPU by default to avoid GPU VRAM contention with embedding/reranking models.
- Form: Premise (retrieved passage) -> Hypothesis (generated claim). Never inverted.
- Status: Uncalibrated probabilities. Confidence remains None and calibrated is False
  until Phase 5.5 formal calibration on held-out MedNLI split.
"""

from __future__ import annotations

import gc
import json
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.logger import app_logger

_medical_nli_lock = threading.Lock()
_cached_nli_model: MedicalNLIModel | None = None

REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)


class MedicalNLIModelError(RuntimeError):
    """Raised when the Medical NLI model fails to load or execute."""


class MedicalNLIModel:
    """Production-grade wrapper for local ModernBERT MedNLI transformer model."""

    def __init__(
        self,
        model_id: str | None = None,
        model_path: Path | str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
    ) -> None:
        """Initialize MedicalNLIModel with paths and runtime parameters."""
        settings = get_settings()
        self.model_id = model_id or settings.MEDICAL_NLI_MODEL_ID
        raw_path = model_path or settings.MEDICAL_NLI_MODEL_PATH
        self.model_path = Path(raw_path).resolve()
        self.device = (device or settings.MEDICAL_NLI_DEVICE).lower()
        self.batch_size = batch_size or settings.MEDICAL_NLI_BATCH_SIZE
        self.max_length = max_length or settings.MEDICAL_NLI_MAX_LENGTH

        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._id2label: dict[int, str] = {
            0: "entailment",
            1: "neutral",
            2: "contradiction",
        }
        self._label2id: dict[str, int] = {
            "entailment": 0,
            "neutral": 1,
            "contradiction": 2,
        }
        self._architecture: str = "ModernBertForSequenceClassification"

    @property
    def id2label(self) -> dict[int, str]:
        """Return integer-to-canonical-label mapping."""
        return dict(self._id2label)

    @property
    def label2id(self) -> dict[str, int]:
        """Return canonical-label-to-integer mapping."""
        return dict(self._label2id)

    def is_loaded(self) -> bool:
        """Check whether tokenizer and model weights are currently resident in memory."""
        return self._tokenizer is not None and self._model is not None

    def verify_checkpoint(self) -> bool:
        """Verify that all required model and tokenizer artifacts exist on disk."""
        if not self.model_path.is_dir():
            return False
        return all((self.model_path / fname).is_file() for fname in REQUIRED_CHECKPOINT_FILES)

    def load_model(self) -> None:
        """Lazily load tokenizer and sequence classification model into memory."""
        if self.is_loaded():
            return

        with self._lock:
            if self.is_loaded():
                return

            if not self.verify_checkpoint():
                missing = [f for f in REQUIRED_CHECKPOINT_FILES if not (self.model_path / f).is_file()]
                err_msg = (
                    f"ModernBERT MedNLI checkpoint incomplete at '{self.model_path}'. "
                    f"Missing files: {missing}. Please run download script or verify storage."
                )
                app_logger.error(err_msg)
                raise MedicalNLIModelError(err_msg)

            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                app_logger.info(
                    "Loading MedicalNLIModel from '{path}' on device '{dev}'",
                    path=str(self.model_path),
                    dev=self.device,
                )

                tokenizer = AutoTokenizer.from_pretrained(
                    str(self.model_path),
                    local_files_only=True,
                )

                model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_path),
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                )

                # Resolve label mapping from model config
                if hasattr(model.config, "id2label") and model.config.id2label:
                    norm_id2label: dict[int, str] = {}
                    for k, v in model.config.id2label.items():
                        norm_id2label[int(k)] = str(v).lower()
                    self._id2label = norm_id2label
                    self._label2id = {v: k for k, v in norm_id2label.items()}

                if hasattr(model.config, "architectures") and model.config.architectures:
                    self._architecture = model.config.architectures[0]

                target_device = torch.device(self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu")
                model.to(target_device)
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                app_logger.success(
                    "Successfully loaded MedicalNLIModel ({arch}) | Labels: {labels}",
                    arch=self._architecture,
                    labels=self._id2label,
                )
            except Exception as exc:
                self._tokenizer = None
                self._model = None
                app_logger.exception("Failed to load MedicalNLIModel: {exc}", exc=str(exc))
                raise MedicalNLIModelError(f"Failed to load MedicalNLIModel: {exc}") from exc

    def unload_model(self) -> None:
        """Unload model and tokenizer from memory to release RAM/VRAM."""
        with self._lock:
            self._model = None
            self._tokenizer = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            app_logger.info("Unloaded MedicalNLIModel from memory.")

    def get_model_status(self) -> dict[str, Any]:
        """Return diagnostic runtime status for API exposure and monitoring."""
        manifest_data: dict[str, Any] = {}
        manifest_path = self.model_path / "model_manifest.json"
        if manifest_path.is_file():
            try:
                with open(manifest_path, encoding="utf-8") as f:
                    manifest_data = json.load(f)
            except Exception:
                pass

        return {
            "model_id": self.model_id,
            "model_path": str(self.model_path),
            "is_loaded": self.is_loaded(),
            "device": self.device,
            "architecture": self._architecture,
            "num_labels": len(self._id2label),
            "id2label": self._id2label,
            "label2id": self._label2id,
            "is_calibrated": False,
            "calibration_status": "not_calibrated",
            "checkpoint_verified": self.verify_checkpoint(),
            "model_available": self.verify_checkpoint(),
            "manifest": manifest_data,
        }

    def predict_pair(self, premise: str, hypothesis: str) -> dict[str, Any]:
        """Predict clinical entailment relationship between premise and hypothesis.

        CRITICAL DIRECTIONAL REQUIREMENT:
        Premise = retrieved medical passage / evidence context.
        Hypothesis = generated atomic medical claim.
        DO NOT INVERT PREMISE AND HYPOTHESIS.

        Returns:
            Structured dict containing canonical label, raw logits, uncalibrated probabilities,
            confidence=None (strictly uncalibrated), and metadata.
        """
        results = self.predict_batch([(premise, hypothesis)])
        return results[0]

    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        """Predict clinical NLI labels for a batch of (premise, hypothesis) pairs."""
        if not pairs:
            return []

        self.load_model()
        import torch

        results: list[dict[str, Any]] = []

        # Process in chunks of self.batch_size (checkpoint loading excluded from inference timer)
        for chunk_start in range(0, len(pairs), self.batch_size):
            chunk = pairs[chunk_start : chunk_start + self.batch_size]
            premises = [p[0].strip() for p in chunk]
            hypotheses = [p[1].strip() for p in chunk]

            t0 = time.perf_counter()
            # Prefer truncating only the premise so the claim (hypothesis) is preserved intact
            try:
                inputs = self._tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation="only_first",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
            except Exception:
                inputs = self._tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

            # Move inputs to target device
            target_device = next(self._model.parameters()).device
            inputs = {k: v.to(target_device) for k, v in inputs.items()}

            with torch.inference_mode():
                outputs = self._model(**inputs)
                logits = outputs.logits  # shape: (batch_size, num_labels)
                probs = torch.softmax(logits, dim=-1)

            logits_list = logits.cpu().tolist()
            probs_list = probs.cpu().tolist()
            chunk_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = round(chunk_ms / max(len(chunk), 1), 2)

            for i in range(len(chunk)):
                curr_logits = logits_list[i]
                curr_probs = probs_list[i]

                # Map class indices to logits and probabilities
                raw_logits_dict = {
                    label: float(curr_logits[idx])
                    for label, idx in self._label2id.items()
                    if idx < len(curr_logits)
                }
                uncal_probs_dict = {
                    label: float(curr_probs[idx])
                    for label, idx in self._label2id.items()
                    if idx < len(curr_probs)
                }

                # Predicted class is argmax
                pred_idx = int(max(range(len(curr_logits)), key=lambda k: curr_logits[k]))
                pred_label = self._id2label.get(pred_idx, "neutral")
                raw_score = float(curr_logits[pred_idx])

                results.append(
                    {
                        "label": pred_label,
                        "raw_score": round(raw_score, 4),
                        "raw_logits": {k: round(v, 4) for k, v in raw_logits_dict.items()},
                        "uncalibrated_probabilities": {k: round(v, 4) for k, v in uncal_probs_dict.items()},
                        "confidence": None,  # Strictly None until Phase 5.5 calibration
                        "calibrated": False,
                        "calibration_status": "not_calibrated",
                        "model_name": self.model_id,
                        "latency_ms": per_item_ms,
                    }
                )

        return results


def get_medical_nli_model(
    model_id: str | None = None,
    model_path: Path | str | None = None,
    device: str | None = None,
) -> MedicalNLIModel:
    """Thread-safe accessor for singleton MedicalNLIModel instance."""
    global _cached_nli_model
    with _medical_nli_lock:
        if _cached_nli_model is None:
            _cached_nli_model = MedicalNLIModel(
                model_id=model_id,
                model_path=model_path,
                device=device,
            )
        return _cached_nli_model
