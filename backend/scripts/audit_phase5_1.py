"""Phase 5.1 Final State Audit Script.

Performs all 11 programmatic checks without any mocks:
1. config.json exists.
2. model.safetensors exists.
3. tokenizer.json exists.
4. tokenizer_config.json exists.
5. Model SHA256 checksums match the manifest.
6. MedicalNLIModel actually loads ModernBERT weights.
7. MEDICAL_NLI_BACKEND reports modernbert_mednli.
8. Real unmocked premise-hypothesis inference using local checkpoint.
9. Inference device confirmed as CPU.
10. Heuristic verifier remains available.
11. Probabilities remain uncalibrated.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import get_settings
from app.verification.medical_verifier import MedicalVerifier
from app.verification.models.medical_nli_model import MedicalNLIModel


def run_audit() -> dict:
    results = {}
    model_dir = backend_dir / "storage" / "models" / "medical" / "modernbert-base-mednli"

    print("=" * 70)
    print("EVIDENTARA PHASE 5.1 FINAL STATE AUDIT (UNMOCKED REAL VERIFICATION)")
    print("=" * 70)

    # 1 - 4: Required files check
    required_files = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    for rf in required_files:
        fpath = model_dir / rf
        exists = fpath.is_file()
        size = fpath.stat().st_size if exists else 0
        results[f"{rf}_exists"] = exists
        results[f"{rf}_size_bytes"] = size
        print(f"[{'PASS' if exists else 'FAIL'}] {rf} exists: {exists} ({size:,} bytes)")

    # 5: SHA256 checksums vs manifest
    manifest_file = model_dir / "model_manifest.json"
    manifest_exists = manifest_file.is_file()
    results["manifest_exists"] = manifest_exists
    print(f"[{'PASS' if manifest_exists else 'FAIL'}] model_manifest.json exists: {manifest_exists}")

    sha_matches = True
    manifest_data = {}
    if manifest_exists:
        with open(manifest_file, encoding="utf-8") as f:
            manifest_data = json.load(f)

        for rf in required_files:
            fpath = model_dir / rf
            if fpath.is_file():
                calc_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                expected_sha = manifest_data.get("files", {}).get(rf, {}).get("sha256")
                match = calc_sha == expected_sha
                if not match:
                    sha_matches = False
                results[f"{rf}_sha256_match"] = match
                results[f"{rf}_sha256_actual"] = calc_sha
                print(f"  {rf} SHA256 match: {match} ({calc_sha[:16]}...)")
    results["all_sha256_match"] = sha_matches
    print(f"[{'PASS' if sha_matches else 'FAIL'}] All SHA256 checksums match manifest: {sha_matches}")

    # 6: Actually load ModernBERT weights
    print("\n--- Testing MedicalNLIModel Weight Loading ---")
    model = MedicalNLIModel(model_path=model_dir, device="cpu")
    t0 = time.perf_counter()
    model.load_model()
    t_load = time.perf_counter() - t0
    is_loaded = model.is_loaded()
    results["model_loaded"] = is_loaded
    results["model_load_time_seconds"] = round(t_load, 3)
    results["architecture"] = model._architecture
    results["num_labels"] = len(model.id2label)
    results["id2label"] = model.id2label
    print(f"[{'PASS' if is_loaded else 'FAIL'}] MedicalNLIModel loaded in {t_load:.2f}s")
    print(f"  Architecture: {model._architecture}")
    print(f"  Num Labels: {len(model.id2label)} -> {model.id2label}")

    # 7: MEDICAL_NLI_BACKEND reports modernbert_mednli
    settings = get_settings()
    backend_val = settings.MEDICAL_NLI_BACKEND
    results["configured_backend"] = backend_val
    backend_ok = backend_val == "modernbert_mednli"
    print(f"\n[{'PASS' if backend_ok else 'FAIL'}] MEDICAL_NLI_BACKEND: '{backend_val}' (Expected: 'modernbert_mednli')")

    # 8 & 9: Real unmocked premise-hypothesis inference on CPU
    print("\n--- Real Inference on CPU ---")
    premise = "Clinical examination revealed acute appendicitis with localized peritonitis requiring surgical resection."
    hypothesis = "The patient had an inflamed appendix."
    t_inf_start = time.perf_counter()
    pred = model.predict_pair(premise=premise, hypothesis=hypothesis)
    t_inf = (time.perf_counter() - t_inf_start) * 1000

    # Device verification
    model_device = next(model._model.parameters()).device
    is_cpu = model_device.type == "cpu"
    results["device_is_cpu"] = is_cpu
    results["actual_device"] = str(model_device)
    print(f"[{'PASS' if is_cpu else 'FAIL'}] Model device is CPU: {is_cpu} ({model_device})")

    results["real_inference"] = {
        "premise": premise,
        "hypothesis": hypothesis,
        "predicted_label": pred["label"],
        "raw_score": pred["raw_score"],
        "raw_logits": pred["raw_logits"],
        "uncalibrated_probabilities": pred["uncalibrated_probabilities"],
        "confidence": pred["confidence"],
        "calibrated": pred["calibrated"],
        "calibration_status": pred["calibration_status"],
        "latency_ms": round(t_inf, 1),
    }
    print(f"  Premise:    \"{premise}\"")
    print(f"  Hypothesis: \"{hypothesis}\"")
    print(f"  Predicted Label: {pred['label'].upper()}")
    print(f"  Raw Score (Logit): {pred['raw_score']}")
    print(f"  Raw Logits: {pred['raw_logits']}")
    print(f"  Softmax Probs: {pred['uncalibrated_probabilities']}")
    print(f"  Latency: {t_inf:.1f}ms")

    # 11: Probabilities remain uncalibrated
    confidence_is_none = pred["confidence"] is None
    calibrated_is_false = pred["calibrated"] is False
    calib_status_not_cal = pred["calibration_status"] == "not_calibrated"
    uncalibrated_ok = confidence_is_none and calibrated_is_false and calib_status_not_cal
    results["uncalibrated_verified"] = uncalibrated_ok
    print(f"\n[{'PASS' if uncalibrated_ok else 'FAIL'}] Probabilities remain uncalibrated:")
    print(f"  confidence is None: {confidence_is_none}")
    print(f"  calibrated is False: {calibrated_is_false}")
    print(f"  calibration_status: '{pred['calibration_status']}'")

    # 10: Existing heuristic verifier remains available
    print("\n--- Heuristic Verifier Availability ---")
    heuristic_verifier = MedicalVerifier(backend="heuristic")
    h_out = heuristic_verifier.verify_medical_claim(
        claim="Aspirin lowers thromboxane synthesis.",
        evidence="Aspirin inhibits COX-1, decreasing thromboxane synthesis.",
        source_id="[S1]",
    )
    heuristic_ok = (
        h_out.label == "entailment"
        and h_out.details.get("model_backend") == "heuristic"
        and "overlap_ratio" in h_out.details
    )
    results["heuristic_verifier_available"] = heuristic_ok
    print(f"[{'PASS' if heuristic_ok else 'FAIL'}] Heuristic verifier available: {heuristic_ok}")
    print(f"  Label: {h_out.label}, Backend: {h_out.details.get('model_backend')}")

    # Contrast actual pretrained vs heuristic
    print("\n--- Contrast: Pretrained Transformer vs Heuristic ---")
    print("Pretrained ModernBERT:")
    print(f"  Model ID: {pred['model_name']}")
    print("  Input: Tokenized [CLS] premise [SEP] hypothesis with RoPE embeddings & 22 layers")
    print(f"  Output: Logits -> Softmax: {pred['uncalibrated_probabilities']}")
    print("Heuristic Baseline:")
    print(f"  Model ID: {h_out.model_name}")
    print("  Input: Lexical token set intersection & regex polarity matching")
    print(f"  Output: Overlap ratio {h_out.details.get('overlap_ratio')} -> template scores")

    model.unload_model()
    print("\n" + "=" * 70)
    print("AUDIT EXECUTION COMPLETE")
    print("=" * 70)
    return results


if __name__ == "__main__":
    res = run_audit()
    # Save results to scratch directory
    scratch_dir = Path("backend/research/documentation")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    with open(scratch_dir / "audit_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Audit results written to {scratch_dir / 'audit_results.json'}")
