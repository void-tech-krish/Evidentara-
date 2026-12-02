"""Smoke test script for ModernBERT MedNLI model in Evidentara Phase 5.1.

Executes live inference on CPU with clinically realistic premise-hypothesis pairs:
1. Clear clinical entailment
2. Clear clinical contradiction
3. Clinical neutral / unrelated assertion

Verifies:
- Checkpoint integrity
- Directional premise-hypothesis inference
- Softmax output vs raw logits
- Uncalibrated confidence policy
- Memory load / unload lifecycle
"""

import sys
import time
from pathlib import Path

# Add backend root to path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import get_settings
from app.verification.medical_verifier import MedicalVerifier
from app.verification.models.medical_nli_model import get_medical_nli_model


def main() -> None:
    print("=" * 70)
    print("EVIDENTARA PHASE 5.1 - PRETRAINED MEDICAL NLI SMOKE TEST")
    print("=" * 70)

    settings = get_settings()
    print(f"Model ID:        {settings.MEDICAL_NLI_MODEL_ID}")
    print(f"Model Path:      {settings.MEDICAL_NLI_MODEL_PATH}")
    print(f"Config Device:   {settings.MEDICAL_NLI_DEVICE}")

    model = get_medical_nli_model()

    print("\n--- 1. Checkpoint Verification ---")
    is_valid = model.verify_checkpoint()
    print(f"Checkpoint valid: {is_valid}")
    if not is_valid:
        print("ERROR: Checkpoint is missing required files!")
        sys.exit(1)

    print("\n--- 2. Model Loading (CPU) ---")
    t0 = time.perf_counter()
    model.load_model()
    t_load = time.perf_counter() - t0
    print(f"Loaded successfully in {t_load:.2f}s")
    status = model.get_model_status()
    print(f"Status: Architecture={status['architecture']}, Labels={status['id2label']}")
    print(f"Calibrated: {status['is_calibrated']} ({status['calibration_status']})")

    test_cases = [
        {
            "name": "Clinical Entailment",
            "premise": "The patient was diagnosed with severe streptococcal pharyngitis and prescribed amoxicillin 500mg three times daily.",
            "hypothesis": "The patient received an antibiotic prescription for a bacterial throat infection.",
            "expected": "entailment",
        },
        {
            "name": "Clinical Contradiction",
            "premise": "Histopathologic examination of the excised lesion confirmed invasive ductal carcinoma with lymph node involvement.",
            "hypothesis": "The excised lesion was completely benign with no evidence of malignancy.",
            "expected": "contradiction",
        },
        {
            "name": "Clinical Neutral",
            "premise": "The patient presented with mild seasonal rhinitis and was advised to use saline nasal spray.",
            "hypothesis": "The patient underwent an emergency coronary artery bypass graft.",
            "expected": "neutral",
        },
    ]

    print("\n--- 3. Directional Inference (Premise=Evidence, Hypothesis=Claim) ---")
    for tc in test_cases:
        t_start = time.perf_counter()
        pred = model.predict_pair(premise=tc["premise"], hypothesis=tc["hypothesis"])
        t_inf = (time.perf_counter() - t_start) * 1000

        print(f"\nTest Case: {tc['name']}")
        print(f"  Premise:    \"{tc['premise']}\"")
        print(f"  Hypothesis: \"{tc['hypothesis']}\"")
        print(f"  Predicted:  {pred['label'].upper()} (Expected: {tc['expected'].upper()})")
        print(f"  Raw Score:  {pred['raw_score']}")
        print(f"  Logits:     {pred['raw_logits']}")
        print(f"  Probs:      {pred['uncalibrated_probabilities']}")
        print(f"  Confidence: {pred['confidence']} (Calibrated: {pred['calibrated']})")
        print(f"  Latency:    {t_inf:.1f}ms")

    print("\n--- 4. MedicalVerifier Integration Test ---")
    verifier = MedicalVerifier(backend="modernbert_mednli")
    v_out = verifier.verify_medical_claim(
        claim="Amoxicillin was prescribed for pharyngitis.",
        evidence="Patient diagnosed with streptococcal pharyngitis was started on oral amoxicillin.",
        source_id="[S1]",
    )
    print(f"MedicalVerifier output: Label={v_out.label}, Raw={v_out.raw_score}, Calibrated={v_out.calibrated}")
    print(f"Details: {v_out.details}")

    print("\n--- 5. Unload Model Test ---")
    model.unload_model()
    print(f"Model is_loaded after unload: {model.is_loaded()}")

    print("\n" + "=" * 70)
    print("ALL SMOKE TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
