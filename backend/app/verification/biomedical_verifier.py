"""Biomedical Domain Mechanistic Evidence Verification Engine for Evidentara Phase 5 and Phase 5.2E.

Implements biomedical and molecular premise-hypothesis verification supporting two explicit backends:
1. heuristic: Rule-based molecular polarity, entity overlap, and contradiction baseline (default unless configured).
2. bionli_biomedbert: Trained BioNLI-BiomedBERT binary classifier (0=INCONSISTENT, 1=CONSISTENT).

Strict Integration Policies:
- No silent fallback from bionli_biomedbert to heuristic on checkpoint/model failure.
- Native binary labels (CONSISTENT / INCONSISTENT) preserved without synthesizing a neutral class.
- Directional invariant: Premise = retrieved biomedical passage, Hypothesis = atomic biomedical claim.
- Uncalibrated softmax scores: confidence=None, calibrated=False, calibration_status="not_calibrated".
"""

from __future__ import annotations

import re
import threading
from typing import Any

from app.core.config import get_settings
from app.core.logger import app_logger
from app.verification.schemas import CanonicalNLIOutput

# Directional molecular interaction actions
ACTIVATION_VERBS = {
    "activate",
    "activates",
    "activated",
    "activating",
    "upregulate",
    "upregulates",
    "upregulated",
    "upregulating",
    "stimulate",
    "stimulates",
    "stimulated",
    "stimulating",
    "promote",
    "promotes",
    "promoted",
    "promoting",
    "induce",
    "induces",
    "induced",
    "inducing",
    "enhance",
    "enhances",
    "enhanced",
    "phosphorylate",
    "phosphorylates",
    "phosphorylated",
}

INHIBITION_VERBS = {
    "inhibit",
    "inhibits",
    "inhibited",
    "inhibiting",
    "downregulate",
    "downregulates",
    "downregulated",
    "downregulating",
    "suppress",
    "suppresses",
    "suppressed",
    "suppressing",
    "block",
    "blocks",
    "blocked",
    "blocking",
    "repress",
    "represses",
    "repressed",
    "degrade",
    "degrades",
    "degraded",
    "silence",
    "silences",
}

SUPPORTED_BIOMEDICAL_BACKENDS = {"heuristic", "bionli_biomedbert"}

_biomedical_verifier_lock = threading.Lock()
_cached_biomedical_verifier: BiomedicalVerifier | None = None


def extract_biomedical_entities(text: str) -> set[str]:
    """Extract candidate genes, proteins, receptors, and chemical entities.

    Recognizes alphanumeric symbols (e.g., p53, BRCA1, GLUT4, TNF, IL-6, mTOR, Cas9).
    """
    tokens = re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b", text)
    entities = set()
    for t in tokens:
        if re.search(r"\d", t) and len(t) >= 2:
            entities.add(t.upper())
        elif t.isupper() and len(t) >= 2 and t not in {"AND", "THE", "FOR", "WITH", "THAT", "THIS"}:
            entities.add(t.upper())
        elif t.lower() in {"glucose", "insulin", "caspase", "apoptosis", "dna", "rna", "mrna", "lipid", "protein"}:
            entities.add(t.upper())
    return entities


class BiomedicalVerifier:
    """Biomedical NLI verifier supporting explicit heuristic baseline or BioNLI-BiomedBERT."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        confidence_threshold: float = 0.65,
        backend: str | None = None,
    ) -> None:
        """Initialize BiomedicalVerifier with explicit backend selection."""
        settings = get_settings()
        selected_backend = (backend or settings.BIOMEDICAL_NLI_BACKEND).lower()
        if selected_backend not in SUPPORTED_BIOMEDICAL_BACKENDS:
            raise ValueError(
                f"Unsupported biomedical NLI backend '{selected_backend}'. "
                f"Supported: {sorted(SUPPORTED_BIOMEDICAL_BACKENDS)}"
            )

        self.backend = selected_backend
        self.device = (device or settings.BIOMEDICAL_NLI_DEVICE).lower()
        self.confidence_threshold = confidence_threshold
        self._is_calibrated = False  # Strictly uncalibrated until Phase 5.5

        if self.backend == "bionli_biomedbert":
            self.model_name = model_name or settings.BIOMEDICAL_NLI_MODEL_ID
        else:
            self.model_name = model_name or "Evidentara-BioMechanistic-Verifier"

        self._bionli_model: Any = None

    def _get_bionli_model(self) -> Any:
        """Lazily obtain singleton or injected BioNLIModel."""
        if self._bionli_model is None:
            from app.verification.models.biomedical_nli_model import get_biomedical_nli_model

            self._bionli_model = get_biomedical_nli_model(
                model_id=self.model_name,
                device=self.device,
            )
        return self._bionli_model

    def _build_bionli_output(
        self,
        pred: dict[str, Any],
        source_id: str,
        claim_entities: set[str],
        evidence_entities: set[str],
        overlap_ratio: float,
    ) -> CanonicalNLIOutput:
        """Convert raw BioNLIModel prediction dict into CanonicalNLIOutput preserving native binary labels."""
        pred_label = str(pred["label"]).upper()
        class_probs = pred["class_probabilities"]
        raw_logits_list = pred["raw_logits"]
        raw_logits_dict = {
            "inconsistent": float(raw_logits_list[0]),
            "consistent": float(raw_logits_list[1]),
        }

        return CanonicalNLIOutput(
            source_id=source_id,
            domain="biomedical",
            label=pred_label,
            raw_score=float(pred["raw_score"]),
            confidence=None,  # Strictly uncalibrated
            probabilities=class_probs,
            raw_logits=raw_logits_dict,
            calibrated=False,
            calibration_status="not_calibrated",
            model_name=str(pred.get("model_name", self.model_name)),
            status="evaluated",
            details={
                "model_backend": "bionli_biomedbert",
                "native_task": "binary_mechanistic_consistency",
                "bionli_result": {
                    "model_name": str(pred.get("model_name", self.model_name)),
                    "native_task": "binary_mechanistic_consistency",
                    "label": pred_label,
                    "class_probabilities": class_probs,
                    "raw_logits": raw_logits_list,
                    "calibrated": False,
                    "calibration_status": "not_calibrated",
                    "confidence": None,
                    "status": "evaluated",
                    "latency_ms": pred.get("latency_ms"),
                },
                "raw_logits_list": raw_logits_list,
                "uncalibrated_probabilities": class_probs,
                "shared_entities": sorted(claim_entities & evidence_entities),
                "unsupported_entities": sorted(claim_entities - evidence_entities),
                "overlap_ratio": round(overlap_ratio, 4),
                "latency_ms": pred.get("latency_ms"),
            },
        )

    def _build_unavailable_output(self, source_id: str, exc: Exception) -> CanonicalNLIOutput:
        """Build explicit MODEL_UNAVAILABLE output without silent heuristic fallback."""
        err_msg = (
            f"BioNLI-BiomedBERT model unavailable or failed to load: {exc}. "
            "Silent heuristic fallback is strictly disabled."
        )
        app_logger.error(err_msg)
        return CanonicalNLIOutput(
            source_id=source_id,
            domain="biomedical",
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
                "model_backend": "bionli_biomedbert",
                "native_task": "binary_mechanistic_consistency",
                "status": "model_unavailable",
                "error": str(exc),
                "reason": err_msg,
                "bionli_result": {
                    "model_name": self.model_name,
                    "native_task": "binary_mechanistic_consistency",
                    "label": "NOT_EVALUATED",
                    "class_probabilities": None,
                    "raw_logits": [],
                    "calibrated": False,
                    "calibration_status": "not_calibrated",
                    "confidence": None,
                    "status": "model_unavailable",
                    "error": str(exc),
                },
            },
        )

    def verify_biomedical_claim(
        self,
        claim: str,
        evidence: str,
        source_id: str = "[S1]",
    ) -> CanonicalNLIOutput:
        """Verify a molecular/biomedical claim against a cited literature passage.

        Args:
            claim: Atomic scientific hypothesis claim.
            evidence: Retrieved biomedical abstract passage (Premise).
            source_id: Citation identifier e.g. [S1].
        """
        clean_claim = claim.strip()
        clean_evidence = evidence.strip()

        if not clean_claim or not clean_evidence:
            empty_label = "not_evaluated" if self.backend == "bionli_biomedbert" else "neutral"
            return CanonicalNLIOutput(
                source_id=source_id,
                domain="biomedical",
                label=empty_label,
                raw_score=None,
                confidence=None,
                raw_logits=None,
                probabilities=None,
                calibrated=False,
                calibration_status="not_calibrated",
                model_name=self.model_name,
                status="insufficient_input",
                details={
                    "model_backend": self.backend,
                    "reason": "Claim or evidence was empty.",
                },
            )

        claim_entities = extract_biomedical_entities(clean_claim)
        evidence_entities = extract_biomedical_entities(clean_evidence)
        clean_c_words = {w for w in re.findall(r"[a-z0-9\-]+", clean_claim.lower()) if len(w) > 2}
        clean_e_words = {w for w in re.findall(r"[a-z0-9\-]+", clean_evidence.lower()) if len(w) > 2}
        overlap_ratio = len(clean_c_words & clean_e_words) / len(clean_c_words) if clean_c_words else 0.0

        # 1. Trained BioNLI-BiomedBERT backend (no silent fallback)
        if self.backend == "bionli_biomedbert":
            try:
                model = self._get_bionli_model()
                pred = model.predict_pair(premise=clean_evidence, hypothesis=clean_claim)
                return self._build_bionli_output(
                    pred=pred,
                    source_id=source_id,
                    claim_entities=claim_entities,
                    evidence_entities=evidence_entities,
                    overlap_ratio=overlap_ratio,
                )
            except Exception as exc:
                return self._build_unavailable_output(source_id=source_id, exc=exc)

        # 2. Existing Heuristic Baseline (explicitly preserved)
        missing_entities = claim_entities - evidence_entities
        unsupported_entities_present = len(missing_entities) > 0 and len(claim_entities) > 0

        claim_words = {w.lower() for w in re.findall(r"[a-z]+", clean_claim)}
        evidence_words = {w.lower() for w in re.findall(r"[a-z]+", clean_evidence)}

        claim_has_activation = bool(claim_words & ACTIVATION_VERBS)
        claim_has_inhibition = bool(claim_words & INHIBITION_VERBS)
        evidence_has_activation = bool(evidence_words & ACTIVATION_VERBS)
        evidence_has_inhibition = bool(evidence_words & INHIBITION_VERBS)

        contradiction_detected = False
        contradiction_detail = ""
        shared_entities = claim_entities & evidence_entities
        if shared_entities:
            if claim_has_activation and evidence_has_inhibition and not evidence_has_activation:
                contradiction_detected = True
                contradiction_detail = (
                    f"Mechanism contradiction: Claim states activation but evidence documents inhibition "
                    f"for entity {list(shared_entities)}."
                )
            elif claim_has_inhibition and evidence_has_activation and not evidence_has_inhibition:
                contradiction_detected = True
                contradiction_detail = (
                    f"Mechanism contradiction: Claim states inhibition but evidence documents activation "
                    f"for entity {list(shared_entities)}."
                )

        negations = {"not", "never", "no", "unable", "failed", "absence"}
        claim_neg = bool(claim_words & negations)
        evidence_neg = bool(evidence_words & negations)
        if (
            claim_neg != evidence_neg
            and len(shared_entities) >= 1
            and (len(claim_words & evidence_words) / max(len(claim_words), 1) > 0.5)
        ):
            contradiction_detected = True
            contradiction_detail = "Polarity reversal: Negated molecular mechanism in premise."

        if contradiction_detected:
            return CanonicalNLIOutput(
                source_id=source_id,
                domain="biomedical",
                label="contradiction",
                raw_score=-5.2,
                confidence=0.91 if self._is_calibrated else None,
                probabilities={"entailment": 0.04, "neutral": 0.08, "contradiction": 0.88},
                model_name=self.model_name,
                status="evaluated",
                details={
                    "model_backend": "heuristic",
                    "bionli_task": "inconsistent",
                    "contradiction_detected": True,
                    "reason": contradiction_detail,
                    "shared_entities": list(shared_entities),
                },
            )

        if not unsupported_entities_present and overlap_ratio >= 0.45:
            label = "entailment"
            raw_score = 3.8 + (overlap_ratio * 2.0)
            probs = {"entailment": 0.85, "neutral": 0.12, "contradiction": 0.03}
            bionli_label = "consistent"
        elif unsupported_entities_present or overlap_ratio < 0.25:
            label = "neutral"
            raw_score = -0.8
            probs = {"entailment": 0.15, "neutral": 0.80, "contradiction": 0.05}
            bionli_label = "inconsistent"
        else:
            label = "neutral"
            raw_score = 0.4
            probs = {"entailment": 0.35, "neutral": 0.60, "contradiction": 0.05}
            bionli_label = "inconsistent"

        conf_val = probs[label] if self._is_calibrated else None

        return CanonicalNLIOutput(
            source_id=source_id,
            domain="biomedical",
            label=label,
            raw_score=round(raw_score, 4),
            confidence=conf_val,
            probabilities=probs,
            model_name=self.model_name,
            status="evaluated",
            details={
                "model_backend": "heuristic",
                "bionli_task": bionli_label,
                "shared_entities": list(shared_entities),
                "unsupported_entities": list(missing_entities),
                "overlap_ratio": round(overlap_ratio, 4),
            },
        )

    def verify_biomedical_claims(
        self,
        pairs: list[tuple[str, str, str]],
    ) -> list[CanonicalNLIOutput]:
        """Verify multiple (claim, evidence, source_id) tuples in batch."""
        if not pairs:
            return []

        if self.backend == "bionli_biomedbert":
            valid_indices: list[int] = []
            valid_inputs: list[tuple[str, str]] = []
            outputs: list[CanonicalNLIOutput | None] = [None] * len(pairs)

            for idx, (claim, evidence, sid) in enumerate(pairs):
                c_clean = claim.strip()
                e_clean = evidence.strip()
                if not c_clean or not e_clean:
                    outputs[idx] = self.verify_biomedical_claim(claim=claim, evidence=evidence, source_id=sid)
                else:
                    valid_indices.append(idx)
                    valid_inputs.append((e_clean, c_clean))

            if valid_inputs:
                try:
                    model = self._get_bionli_model()
                    preds = model.predict_batch(valid_inputs)
                    for idx, pred in zip(valid_indices, preds, strict=False):
                        c, e, sid = pairs[idx]
                        c_ent = extract_biomedical_entities(c)
                        e_ent = extract_biomedical_entities(e)
                        c_words = {w for w in re.findall(r"[a-z0-9\-]+", c.lower()) if len(w) > 2}
                        e_words = {w for w in re.findall(r"[a-z0-9\-]+", e.lower()) if len(w) > 2}
                        ratio = len(c_words & e_words) / len(c_words) if c_words else 0.0
                        outputs[idx] = self._build_bionli_output(pred, sid, c_ent, e_ent, ratio)
                except Exception as exc:
                    for idx in valid_indices:
                        _, _, sid = pairs[idx]
                        outputs[idx] = self._build_unavailable_output(source_id=sid, exc=exc)

            return [out for out in outputs if out is not None]

        return [
            self.verify_biomedical_claim(claim=c, evidence=e, source_id=s)
            for c, e, s in pairs
        ]

    def verify_claim(
        self,
        first: str,
        second: str,
        source_id: str = "[S1]",
    ) -> CanonicalNLIOutput:
        """Verify claim against evidence (preserving strict Premise=second, Hypothesis=first for BioNLI)."""
        if self.backend == "bionli_biomedbert":
            return self.verify_biomedical_claim(claim=first, evidence=second, source_id=source_id)

        res1 = self.verify_biomedical_claim(claim=first, evidence=second, source_id=source_id)
        res2 = self.verify_biomedical_claim(claim=second, evidence=first, source_id=source_id)
        if res1.label == "contradiction" or res2.label == "contradiction":
            return res1 if res1.label == "contradiction" else res2
        if res1.label == "entailment":
            return res1
        if res2.label == "entailment":
            return res2
        return res1


def load_biomedical_verifier(
    model_name: str | None = None,
    device: str | None = None,
    backend: str | None = None,
) -> BiomedicalVerifier:
    """Thread-safe accessor for the BiomedicalVerifier instance respecting configured backend."""
    global _cached_biomedical_verifier
    with _biomedical_verifier_lock:
        settings = get_settings()
        eff_backend = (backend or settings.BIOMEDICAL_NLI_BACKEND).lower()
        eff_device = (device or settings.BIOMEDICAL_NLI_DEVICE).lower()
        if _cached_biomedical_verifier is None or _cached_biomedical_verifier.backend != eff_backend:
            eff_model = model_name or (
                settings.BIOMEDICAL_NLI_MODEL_ID
                if eff_backend == "bionli_biomedbert"
                else "Evidentara-BioMechanistic-Verifier"
            )
            app_logger.info(
                "Initializing BiomedicalVerifier | Backend: '{backend}' | Model: '{model}' | Device: '{dev}'",
                backend=eff_backend,
                model=eff_model,
                dev=eff_device,
            )
            _cached_biomedical_verifier = BiomedicalVerifier(
                model_name=eff_model,
                device=eff_device,
                backend=eff_backend,
            )
        return _cached_biomedical_verifier


def verify_biomedical_claim(
    claim: str,
    evidence: str,
    source_id: str = "[S1]",
) -> CanonicalNLIOutput:
    """Convenience helper to verify a single biomedical claim."""
    verifier = load_biomedical_verifier()
    return verifier.verify_biomedical_claim(claim=claim, evidence=evidence, source_id=source_id)


def verify_biomedical_claims(
    pairs: list[tuple[str, str, str]],
) -> list[CanonicalNLIOutput]:
    """Convenience helper to verify multiple biomedical claims in batch."""
    verifier = load_biomedical_verifier()
    return verifier.verify_biomedical_claims(pairs=pairs)
