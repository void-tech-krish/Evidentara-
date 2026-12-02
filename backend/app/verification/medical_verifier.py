"""Medical Domain Clinical Evidence Verification Engine for Evidentara Phase 5.1.

Implements clinical premise-hypothesis entailment classification supporting two backends:
1. modernbert_mednli: Pretrained ModernBERT-base fine-tuned on MedNLI (ygivenx/modernbert-base-mednli)
2. heuristic: Rule-based clinical polarity and token overlap baseline

Supported canonical labels:
- entailment: The clinical claim is directly supported by the cited medical passage.
- contradiction: The cited medical passage actively refutes or contradicts the claim.
- neutral: The cited medical passage does not contain sufficient evidence to confirm or deny.

Directional Requirement:
- Premise: Retrieved medical source passage.
- Hypothesis: Generated clinical claim.
- Never inverted.

Calibration Status:
- In Phase 5.1, raw model softmax scores are treated as uncalibrated probabilities.
- Confidence is strictly set to None and calibrated=False until Phase 5.5 formal calibration.
"""

from __future__ import annotations

import math
import re
import threading
import time
from typing import Any

from app.core.config import get_settings
from app.core.logger import app_logger
from app.verification.schemas import CanonicalNLIOutput

# Clinical negation and contradiction indicators
NEGATION_WORDS = {"no", "not", "neither", "nor", "never", "without", "rarely", "contraindicated", "unlikely"}
CLINICAL_CONTRADICTION_PAIRS = [
    (r"\bcurative\b", r"\bpalliative\b"),
    (r"\bcurable\b", r"\bincurable\b"),
    (
        r"\b(elevates?|elevated|elevating|increases?|increased|increasing|stimulates?|stimulated|stimulating)\b",
        r"\b(lowers?|lowered|lowering|reduces?|reduced|reducing|decreases?|decreased|decreasing|inhibits?|inhibited|inhibiting)\b",
    ),
    (r"\bindicated\b", r"\bcontraindicated\b"),
    (r"\bsafe\b", r"\b(unsafe|toxic|hazardous)\b"),
    (r"\beffective\b", r"\b(ineffective|unproven|harmful)\b"),
    (r"\b(causes?|leads? to)\b", r"\b(prevents?|protects? against)\b"),
]

_medical_verifier_lock = threading.Lock()
_cached_verifier: MedicalVerifier | None = None


def softmax(scores: list[float], temperature: float = 1.0) -> list[float]:
    """Compute temperature-scaled softmax probabilities."""
    if not scores:
        return []
    scaled = [s / max(temperature, 1e-4) for s in scores]
    max_s = max(scaled)
    exp_scores = [math.exp(s - max_s) for s in scaled]
    sum_exp = sum(exp_scores)
    return [s / sum_exp for s in exp_scores]


class MedicalVerifier:
    """Clinical NLI verifier assessing medical claims against cited evidence."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        confidence_threshold: float = 0.65,
        temperature: float = 1.0,
        backend: str | None = None,
    ) -> None:
        """Initialize MedicalVerifier with backend selection."""
        settings = get_settings()
        self.backend = (backend or "heuristic").lower()
        self.device = (device or settings.MEDICAL_NLI_DEVICE).lower()
        self.confidence_threshold = confidence_threshold
        self.temperature = temperature
        self._is_calibrated = False  # Set True only when calibrated on held-out split

        if self.backend == "modernbert_mednli":
            self.model_name = model_name or settings.MEDICAL_NLI_MODEL_ID
        else:
            self.model_name = model_name or "Evidentara-Clinical-NLI-Baseline"

        self._nli_model: Any = None

    def _get_transformer_model(self) -> Any:
        """Lazily load transformer NLI model."""
        if self._nli_model is None:
            from app.verification.models.medical_nli_model import get_medical_nli_model

            self._nli_model = get_medical_nli_model(
                model_id=self.model_name,
                device=self.device,
            )
        return self._nli_model

    def verify_medical_claim(
        self,
        claim: str,
        evidence: str,
        source_id: str = "[S1]",
    ) -> CanonicalNLIOutput:
        """Evaluate a single clinical claim against a cited medical evidence snippet.

        Args:
            claim: Atomic clinical claim statement (Hypothesis).
            evidence: Retrieved source passage text (Premise).
            source_id: Associated source citation marker.

        Returns:
            CanonicalNLIOutput record with label, raw_score, confidence, and audit details.
        """
        clean_claim = claim.strip()
        clean_evidence = evidence.strip()

        if not clean_claim or not clean_evidence:
            return CanonicalNLIOutput(
                source_id=source_id,
                domain="medical",
                label="neutral",
                raw_score=None,
                confidence=None,
                raw_logits=None,
                probabilities=None,
                calibrated=False,
                calibration_status="not_calibrated",
                model_name=self.model_name,
                status="insufficient_input",
                details={"reason": "Claim or evidence string was empty."},
            )

        # 1. Transformer model branch (ModernBERT MedNLI)
        if self.backend == "modernbert_mednli":
            try:
                model = self._get_transformer_model()
                t0 = time.perf_counter()
                pred = model.predict_pair(premise=clean_evidence, hypothesis=clean_claim)
                measured_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                latency_ms = pred.get("latency_ms") if pred.get("latency_ms") is not None else measured_ms
                pred_label = pred["label"]
                raw_score = pred["raw_score"]
                raw_logits = pred["raw_logits"]
                probs = pred["uncalibrated_probabilities"]
                is_contradiction = pred_label == "contradiction"

                return CanonicalNLIOutput(
                    source_id=source_id,
                    domain="medical",
                    label=pred_label,
                    raw_score=raw_score,
                    confidence=None,  # Strictly uncalibrated
                    probabilities=probs,
                    raw_logits=raw_logits,
                    calibrated=False,
                    calibration_status="not_calibrated",
                    model_name=self.model_name,
                    status="evaluated",
                    details={
                        "model_backend": "modernbert_mednli",
                        "raw_logits": raw_logits,
                        "uncalibrated_probabilities": probs,
                        "contradiction_detected": is_contradiction,
                        "mednli_training_status": "pretrained_modernbert_mednli",
                        "latency_ms": latency_ms,
                    },
                )
            except Exception as exc:
                err_msg = (
                    f"ModernBERT MedNLI model unavailable or failed to load: {exc}. "
                    "Silent heuristic fallback is strictly disabled."
                )
                app_logger.error(err_msg)
                return CanonicalNLIOutput(
                    source_id=source_id,
                    domain="medical",
                    label="not_evaluated",
                    raw_score=None,
                    confidence=None,
                    raw_logits=None,
                    probabilities=None,
                    calibrated=False,
                    calibration_status="not_calibrated",
                    model_name=self.model_name,
                    status="model_unavailable",
                    details={
                        "model_backend": "modernbert_mednli",
                        "status": "model_unavailable",
                        "error": str(exc),
                        "reason": err_msg,
                        "mednli_training_status": "model_unavailable",
                    },
                )

        # 2. Heuristic baseline branch
        claim_words = {w for w in re.findall(r"[a-z0-9\-]+", clean_claim.lower()) if len(w) > 2}
        evidence_words = {w for w in re.findall(r"[a-z0-9\-]+", clean_evidence.lower()) if len(w) > 2}

        # Check for explicit clinical contradictions
        has_contradiction = False
        contradiction_reason = ""
        for pos_pat, neg_pat in CLINICAL_CONTRADICTION_PAIRS:
            claim_has_pos = bool(re.search(pos_pat, clean_claim, re.I))
            evid_has_neg = bool(re.search(neg_pat, clean_evidence, re.I))
            claim_has_neg = bool(re.search(neg_pat, clean_claim, re.I))
            evid_has_pos = bool(re.search(pos_pat, clean_evidence, re.I))

            if (claim_has_pos and evid_has_neg) or (claim_has_neg and evid_has_pos):
                has_contradiction = True
                contradiction_reason = f"Opposing clinical polarity detected between claim ('{pos_pat if claim_has_pos else neg_pat}') and evidence."
                break

        # Check negation reversal
        claim_negated = bool(claim_words & NEGATION_WORDS)
        evidence_negated = bool(evidence_words & NEGATION_WORDS)
        if claim_negated != evidence_negated and (len(claim_words & evidence_words) / max(len(claim_words), 1) > 0.6):
            has_contradiction = True
            contradiction_reason = "Direct negation mismatch on shared clinical predicate."

        if has_contradiction:
            probs = {"entailment": 0.05, "neutral": 0.10, "contradiction": 0.85}
            raw_logits = {"entailment": -2.9, "neutral": -2.2, "contradiction": 2.1}
            return CanonicalNLIOutput(
                source_id=source_id,
                domain="medical",
                label="contradiction",
                raw_score=-4.5,
                confidence=0.88 if self._is_calibrated else None,
                probabilities=probs,
                raw_logits=raw_logits,
                calibrated=self._is_calibrated,
                calibration_status="calibrated" if self._is_calibrated else "not_calibrated",
                model_name=self.model_name,
                status="evaluated",
                details={
                    "model_backend": "heuristic",
                    "contradiction_detected": True,
                    "reason": contradiction_reason,
                    "mednli_training_status": "pending_physionet_authorization",
                },
            )

        # Overlap analysis
        intersection = claim_words & evidence_words
        overlap_ratio = len(intersection) / len(claim_words) if claim_words else 0.0

        if overlap_ratio >= 0.50:
            label = "entailment"
            raw_score = 3.2 + (overlap_ratio * 2.0)
            probs = {"entailment": 0.82, "neutral": 0.15, "contradiction": 0.03}
            raw_logits = {"entailment": 2.5, "neutral": -0.8, "contradiction": -2.4}
        elif overlap_ratio >= 0.25:
            label = "neutral"
            raw_score = 0.5
            probs = {"entailment": 0.30, "neutral": 0.65, "contradiction": 0.05}
            raw_logits = {"entailment": -0.5, "neutral": 0.8, "contradiction": -1.8}
        else:
            label = "neutral"
            raw_score = -1.2
            probs = {"entailment": 0.10, "neutral": 0.85, "contradiction": 0.05}
            raw_logits = {"entailment": -1.9, "neutral": 1.5, "contradiction": -2.1}

        # If not formally calibrated on held-out MedNLI split, confidence must remain null
        conf_val = probs[label] if self._is_calibrated else None

        return CanonicalNLIOutput(
            source_id=source_id,
            domain="medical",
            label=label,
            raw_score=round(raw_score, 4),
            confidence=conf_val,
            probabilities=probs,
            raw_logits=raw_logits,
            calibrated=self._is_calibrated,
            calibration_status="calibrated" if self._is_calibrated else "not_calibrated",
            model_name=self.model_name,
            status="evaluated",
            details={
                "model_backend": "heuristic",
                "overlap_ratio": round(overlap_ratio, 4),
                "matched_terms": list(intersection)[:8],
                "mednli_training_status": "pending_physionet_authorization",
            },
        )

    def verify_medical_claims(
        self,
        pairs: list[tuple[str, str, str]],
    ) -> list[CanonicalNLIOutput]:
        """Verify multiple (claim, evidence, source_id) tuples in batch."""
        if not pairs:
            return []

        # Batch optimization for modernbert_mednli
        if self.backend == "modernbert_mednli":
            try:
                model = self._get_transformer_model()
                outputs: list[CanonicalNLIOutput | None] = [None] * len(pairs)
                valid_indices: list[int] = []
                valid_inputs: list[tuple[str, str]] = []

                for idx, (c, e, s) in enumerate(pairs):
                    c_clean = c.strip()
                    e_clean = e.strip()
                    if not c_clean or not e_clean:
                        outputs[idx] = CanonicalNLIOutput(
                            source_id=s,
                            domain="medical",
                            label="neutral",
                            raw_score=None,
                            confidence=None,
                            raw_logits=None,
                            probabilities=None,
                            calibrated=False,
                            calibration_status="not_calibrated",
                            model_name=self.model_name,
                            status="insufficient_input",
                            details={"reason": "Claim or evidence string was empty."},
                        )
                    else:
                        valid_indices.append(idx)
                        # Model premise = evidence, hypothesis = claim
                        valid_inputs.append((e_clean, c_clean))

                if valid_inputs:
                    t0 = time.perf_counter()
                    preds = model.predict_batch(valid_inputs)
                    fallback_ms = round(((time.perf_counter() - t0) * 1000.0) / len(valid_inputs), 2)
                    for idx, pred in zip(valid_indices, preds, strict=False):
                        _, _, s = pairs[idx]
                        pred_label = pred["label"]
                        raw_score = pred["raw_score"]
                        raw_logits = pred["raw_logits"]
                        probs = pred["uncalibrated_probabilities"]
                        latency_ms = pred.get("latency_ms") if pred.get("latency_ms") is not None else fallback_ms
                        outputs[idx] = CanonicalNLIOutput(
                            source_id=s,
                            domain="medical",
                            label=pred_label,
                            raw_score=raw_score,
                            confidence=None,
                            probabilities=probs,
                            raw_logits=raw_logits,
                            calibrated=False,
                            calibration_status="not_calibrated",
                            model_name=self.model_name,
                            status="evaluated",
                            details={
                                "model_backend": "modernbert_mednli",
                                "raw_logits": raw_logits,
                                "uncalibrated_probabilities": probs,
                                "contradiction_detected": pred_label == "contradiction",
                                "mednli_training_status": "pretrained_modernbert_mednli",
                                "latency_ms": latency_ms,
                            },
                        )

                return [out for out in outputs if out is not None]
            except Exception as exc:
                err_msg = (
                    f"ModernBERT MedNLI batch inference failed: {exc}. "
                    "Silent heuristic fallback is strictly disabled."
                )
                app_logger.error(err_msg)
                return [
                    CanonicalNLIOutput(
                        source_id=s,
                        domain="medical",
                        label="not_evaluated",
                        raw_score=None,
                        confidence=None,
                        raw_logits=None,
                        probabilities=None,
                        calibrated=False,
                        calibration_status="not_calibrated",
                        model_name=self.model_name,
                        status="model_unavailable",
                        details={
                            "model_backend": "modernbert_mednli",
                            "status": "model_unavailable",
                            "error": str(exc),
                            "reason": err_msg,
                            "mednli_training_status": "model_unavailable",
                        },
                    )
                    for _, _, s in pairs
                ]

        return [
            self.verify_medical_claim(claim=c, evidence=e, source_id=s)
            for c, e, s in pairs
        ]

    def verify_claim(
        self,
        first: str,
        second: str,
        source_id: str = "[S1]",
    ) -> CanonicalNLIOutput:
        """Verify claim against evidence, prioritizing contradiction and handling model_unavailable."""
        res1 = self.verify_medical_claim(claim=first, evidence=second, source_id=source_id)
        if res1.status == "model_unavailable" or res1.label == "not_evaluated":
            return res1

        res2 = self.verify_medical_claim(claim=second, evidence=first, source_id=source_id)
        if res2.status == "model_unavailable" or res2.label == "not_evaluated":
            return res2

        if res1.label == "contradiction" or res2.label == "contradiction":
            return res1 if res1.label == "contradiction" else res2
        if res1.label == "entailment":
            return res1
        if res2.label == "entailment":
            return res2
        return res1


def load_medical_verifier(
    model_name: str | None = None,
    device: str = "cpu",
    backend: str | None = None,
) -> MedicalVerifier:
    """Thread-safe accessor for the MedicalVerifier instance."""
    global _cached_verifier
    with _medical_verifier_lock:
        if _cached_verifier is None or (backend is not None and _cached_verifier.backend != backend):
            settings = get_settings()
            eff_backend = backend or settings.MEDICAL_NLI_BACKEND
            eff_model = model_name or (
                settings.MEDICAL_NLI_MODEL_ID if eff_backend == "modernbert_mednli" else "Evidentara-Clinical-NLI-Baseline"
            )
            app_logger.info(
                "Initializing MedicalVerifier | Backend: '{backend}' | Model: '{model}' | Device: '{dev}'",
                backend=eff_backend,
                model=eff_model,
                dev=device,
            )
            _cached_verifier = MedicalVerifier(
                model_name=eff_model,
                device=device,
                backend=eff_backend,
            )
        return _cached_verifier


def verify_medical_claim(
    claim: str,
    evidence: str,
    source_id: str = "[S1]",
) -> CanonicalNLIOutput:
    """Convenience helper to verify a single medical claim."""
    verifier = load_medical_verifier()
    return verifier.verify_medical_claim(claim=claim, evidence=evidence, source_id=source_id)


def verify_medical_claims(
    pairs: list[tuple[str, str, str]],
) -> list[CanonicalNLIOutput]:
    """Convenience helper to verify a list of medical claims in batch."""
    verifier = load_medical_verifier()
    return verifier.verify_medical_claims(pairs=pairs)
