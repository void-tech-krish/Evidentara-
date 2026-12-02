"""Trained BioNLI-BiomedBERT Model Service for Evidentara Phase 5.2E.

Wraps the locally fine-tuned BiomedBERT checkpoint
(backend/storage/models/biomedical/bionli/biomedbert-bionli/) trained on
BioNLI's native binary mechanistic consistency task:
  0 = INCONSISTENT
  1 = CONSISTENT

Key Guarantees:
- Default device: CPU to avoid GPU VRAM contention with embedding/reranking models.
- Local-only loading: local_files_only=True, use_safetensors=True, trust_remote_code=False.
- Full SHA-256 cryptographic checkpoint verification before loading.
- Premise = retrieved biomedical evidence passage; Hypothesis = atomic biomedical claim.
- Uncalibrated softmax outputs: confidence=None, calibrated=False, calibration_status="not_calibrated".
"""

from __future__ import annotations

import gc
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.logger import app_logger

_biomedical_nli_lock = threading.Lock()
_cached_bionli_model: BioNLIModel | None = None

REQUIRED_BIONLI_CHECKPOINT_FILES = (
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "vocab.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "training_meta.json",
    "checksums.json",
)


class BioNLIModelError(RuntimeError):
    """Raised when the BioNLI-BiomedBERT checkpoint fails integrity checks or loading."""


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file via buffered reads."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class BioNLIModel:
    """Thread-safe wrapper for the local fine-tuned BioNLI-BiomedBERT binary classifier."""

    def __init__(
        self,
        model_id: str | None = None,
        base_model_id: str | None = None,
        model_path: Path | str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
    ) -> None:
        """Initialize BioNLIModel paths and inference settings."""
        settings = get_settings()
        self.model_id = model_id or settings.BIOMEDICAL_NLI_MODEL_ID
        self.base_model_id = base_model_id or settings.BIOMEDICAL_NLI_BASE_MODEL_ID
        raw_path = model_path or settings.BIOMEDICAL_NLI_MODEL_PATH
        self.model_path = Path(raw_path).resolve()
        self.device = (device or settings.BIOMEDICAL_NLI_DEVICE).lower()
        self.batch_size = batch_size or settings.BIOMEDICAL_NLI_BATCH_SIZE
        self.max_length = max_length or settings.BIOMEDICAL_NLI_MAX_LENGTH

        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._id2label: dict[int, str] = {0: "INCONSISTENT", 1: "CONSISTENT"}
        self._label2id: dict[str, int] = {"INCONSISTENT": 0, "CONSISTENT": 1}
        self._architecture: str = "BertForSequenceClassification"
        self._verification_error: str | None = None
        self._training_meta: dict[str, Any] = {}

    @property
    def id2label(self) -> dict[int, str]:
        """Return integer-to-binary-label mapping."""
        return dict(self._id2label)

    @property
    def label2id(self) -> dict[str, int]:
        """Return binary-label-to-integer mapping."""
        return dict(self._label2id)

    def is_loaded(self) -> bool:
        """Return True if tokenizer and model weights are resident in memory."""
        return self._tokenizer is not None and self._model is not None

    def verify_checkpoint(self) -> bool:
        """Verify all checkpoint files exist, are non-empty, match SHA-256 checksums, and define binary labels."""
        self._verification_error = None
        if not self.model_path.is_dir():
            self._verification_error = f"Checkpoint directory not found: {self.model_path}"
            return False

        missing_or_empty = [
            fname
            for fname in REQUIRED_BIONLI_CHECKPOINT_FILES
            if not (self.model_path / fname).is_file() or (self.model_path / fname).stat().st_size == 0
        ]
        if missing_or_empty:
            self._verification_error = f"Missing or empty checkpoint files: {missing_or_empty}"
            return False

        try:
            with open(self.model_path / "checksums.json", encoding="utf-8") as f:
                expected_checksums: dict[str, str] = json.load(f)

            for fname in REQUIRED_BIONLI_CHECKPOINT_FILES:
                if fname == "checksums.json":
                    continue
                expected_hash = expected_checksums.get(fname)
                if not expected_hash:
                    self._verification_error = f"Missing SHA-256 entry for {fname} in checksums.json"
                    return False
                actual_hash = _sha256_file(self.model_path / fname)
                if actual_hash != expected_hash:
                    self._verification_error = (
                        f"SHA-256 mismatch for {fname}: expected {expected_hash}, got {actual_hash}"
                    )
                    return False

            with open(self.model_path / "config.json", encoding="utf-8") as f:
                cfg = json.load(f)

            id2label = cfg.get("id2label", {})
            label2id = cfg.get("label2id", {})
            num_labels = cfg.get("num_labels", len(id2label))
            max_pos = cfg.get("max_position_embeddings", 0)

            if num_labels != 2:
                self._verification_error = f"Expected num_labels=2, got {num_labels}"
                return False
            if id2label != {"0": "INCONSISTENT", "1": "CONSISTENT"}:
                self._verification_error = f"Invalid id2label mapping: {id2label}"
                return False
            if label2id != {"INCONSISTENT": 0, "CONSISTENT": 1}:
                self._verification_error = f"Invalid label2id mapping: {label2id}"
                return False
            if max_pos < self.max_length:
                self._verification_error = (
                    f"Checkpoint max_position_embeddings ({max_pos}) < configured max_length ({self.max_length})"
                )
                return False

            with open(self.model_path / "training_meta.json", encoding="utf-8") as f:
                self._training_meta = json.load(f)

            if cfg.get("architectures"):
                self._architecture = str(cfg["architectures"][0])

            return True
        except Exception as exc:
            self._verification_error = f"Checkpoint verification failed: {exc}"
            return False

    def load_model(self) -> None:
        """Lazily load verified checkpoint and tokenizer into memory (thread-safe)."""
        if self.is_loaded():
            return

        with self._lock:
            if self.is_loaded():
                return

            if not self.verify_checkpoint():
                err_msg = (
                    f"BioNLI-BiomedBERT checkpoint invalid at '{self.model_path}': "
                    f"{self._verification_error}. Silent fallback and remote download are disabled."
                )
                app_logger.error(err_msg)
                raise BioNLIModelError(err_msg)

            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                app_logger.info(
                    "Loading BioNLIModel from '{path}' on device '{dev}'",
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
                    use_safetensors=True,
                    trust_remote_code=False,
                )

                if hasattr(model.config, "id2label") and model.config.id2label:
                    self._id2label = {int(k): str(v).upper() for k, v in model.config.id2label.items()}
                    self._label2id = {v: k for k, v in self._id2label.items()}

                if hasattr(model.config, "architectures") and model.config.architectures:
                    self._architecture = str(model.config.architectures[0])

                target_device = torch.device(
                    self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
                )
                model.to(target_device)
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                app_logger.success(
                    "Successfully loaded BioNLIModel ({arch}) | Labels: {labels}",
                    arch=self._architecture,
                    labels=self._id2label,
                )
            except Exception as exc:
                self._tokenizer = None
                self._model = None
                self._verification_error = str(exc)
                app_logger.exception("Failed to load BioNLIModel: {exc}", exc=str(exc))
                raise BioNLIModelError(f"Failed to load BioNLIModel: {exc}") from exc

    def unload_model(self) -> None:
        """Unload BioNLIModel and tokenizer from memory."""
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
            app_logger.info("Unloaded BioNLIModel from memory.")

    def get_model_status(self) -> dict[str, Any]:
        """Return runtime status and checkpoint provenance for API monitoring."""
        verified = self.verify_checkpoint()
        meta_metrics = self._training_meta.get("metrics", {}) if self._training_meta else {}
        return {
            "model_id": self.model_id,
            "base_model_id": self.base_model_id,
            "model_path": str(self.model_path),
            "native_task": "binary_mechanistic_consistency",
            "is_loaded": self.is_loaded(),
            "device": self.device,
            "architecture": self._architecture,
            "num_labels": len(self._id2label),
            "id2label": self._id2label,
            "label2id": self._label2id,
            "max_length": self.max_length,
            "is_calibrated": False,
            "calibration_status": "not_calibrated",
            "checkpoint_verified": verified,
            "model_available": verified,
            "verification_error": self._verification_error,
            "saved_epoch": self._training_meta.get("saved_epoch"),
            "saved_at": self._training_meta.get("saved_at"),
            "dev_macro_f1": meta_metrics.get("macro_f1"),
            "dev_balanced_accuracy": meta_metrics.get("balanced_accuracy"),
        }

    def predict_pair(self, premise: str, hypothesis: str) -> dict[str, Any]:
        """Predict native BioNLI mechanistic consistency between premise and hypothesis.

        DIRECTIONAL INVARIANT:
        - premise = retrieved biomedical evidence passage
        - hypothesis = atomic biomedical claim
        """
        results = self.predict_batch([(premise, hypothesis)])
        return results[0]

    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        """Run batched deterministic inference over (premise, hypothesis) pairs."""
        if not pairs:
            return []

        for premise, hypothesis in pairs:
            if not premise.strip() or not hypothesis.strip():
                raise ValueError("Premise and hypothesis strings must be non-empty for BioNLI inference.")

        self.load_model()
        import torch

        results: list[dict[str, Any]] = []
        target_device = next(self._model.parameters()).device

        for chunk_start in range(0, len(pairs), self.batch_size):
            chunk = pairs[chunk_start : chunk_start + self.batch_size]
            premises = [p[0].strip() for p in chunk]
            hypotheses = [p[1].strip() for p in chunk]

            t0 = time.perf_counter()
            # Prefer truncating only the premise so the biomedical claim (hypothesis) stays intact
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
            inputs = {k: v.to(target_device) for k, v in inputs.items()}

            with torch.inference_mode():
                outputs = self._model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)

            chunk_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = round(chunk_ms / max(len(chunk), 1), 2)

            logits_list = logits.cpu().tolist()
            probs_list = probs.cpu().tolist()

            for i in range(len(chunk)):
                curr_logits = logits_list[i]
                curr_probs = probs_list[i]

                idx_inconsistent = self._label2id.get("INCONSISTENT", 0)
                idx_consistent = self._label2id.get("CONSISTENT", 1)
                pred_idx = int(max(range(len(curr_logits)), key=lambda k: curr_logits[k]))
                pred_label = self._id2label.get(pred_idx, "INCONSISTENT")

                results.append(
                    {
                        "model_name": self.model_id,
                        "native_task": "binary_mechanistic_consistency",
                        "label": pred_label,
                        "class_probabilities": {
                            "inconsistent": round(float(curr_probs[idx_inconsistent]), 6),
                            "consistent": round(float(curr_probs[idx_consistent]), 6),
                        },
                        "raw_logits": [
                            round(float(curr_logits[idx_inconsistent]), 6),
                            round(float(curr_logits[idx_consistent]), 6),
                        ],
                        "raw_score": round(float(curr_logits[pred_idx]), 4),
                        "calibrated": False,
                        "calibration_status": "not_calibrated",
                        "confidence": None,
                        "status": "evaluated",
                        "latency_ms": per_item_ms,
                    }
                )

        return results


def get_biomedical_nli_model(
    model_id: str | None = None,
    model_path: Path | str | None = None,
    device: str | None = None,
) -> BioNLIModel:
    """Thread-safe accessor for singleton BioNLIModel instance."""
    global _cached_bionli_model
    with _biomedical_nli_lock:
        if _cached_bionli_model is None:
            _cached_bionli_model = BioNLIModel(
                model_id=model_id,
                model_path=model_path,
                device=device,
            )
        return _cached_bionli_model
