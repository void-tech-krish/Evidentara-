"""Real CPU inference smoke test for the trained BioNLI-BiomedBERT checkpoint (Phase 5.2E).

Verifies:
- Cryptographic SHA-256 checkpoint integrity
- Real loading of model.safetensors and tokenizer on CPU
- Single premise-hypothesis inference (CONSISTENT and INCONSISTENT examples)
- Batched inference across multiple pairs
- Native binary labels (0=INCONSISTENT, 1=CONSISTENT), raw logits, and uncalibrated softmax
- Host RAM RSS footprint and inference latency
"""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.config import get_settings
from app.verification.models.biomedical_nli_model import get_biomedical_nli_model


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_process_rss_mb() -> float:
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_ulong,
    ]
    pm = _ProcessMemoryCounters()
    pm.cb = ctypes.sizeof(pm)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pm), pm.cb)
    return round(pm.WorkingSetSize / (1024 * 1024), 2)


def main() -> None:
    print("=" * 72)
    print("EVIDENTARA PHASE 5.2E - BIONLI-BIOMEDBERT REAL CPU SMOKE TEST")
    print("=" * 72)

    settings = get_settings()
    print(f"Model ID:      {settings.BIOMEDICAL_NLI_MODEL_ID}")
    print(f"Checkpoint:    {settings.BIOMEDICAL_NLI_MODEL_PATH}")
    print(f"Config Device: {settings.BIOMEDICAL_NLI_DEVICE}")

    model = get_biomedical_nli_model()

    print("\n--- 1. Checkpoint SHA-256 Verification ---")
    verified = model.verify_checkpoint()
    print(f"Checkpoint verified: {verified}")
    if not verified:
        print(f"ERROR: Checkpoint verification failed: {model.get_model_status()['verification_error']}")
        sys.exit(1)

    print("\n--- 2. Model Loading (CPU) ---")
    rss_before = _get_process_rss_mb()
    t_load_start = time.perf_counter()
    model.load_model()
    load_seconds = time.perf_counter() - t_load_start
    rss_after = _get_process_rss_mb()

    status = model.get_model_status()
    print(f"Loaded in {load_seconds:.2f}s | Architecture: {status['architecture']}")
    print(f"Labels: {status['id2label']} | Native Task: {status['native_task']}")
    print(f"Calibrated: {status['is_calibrated']} ({status['calibration_status']})")
    print(f"Host RAM RSS: before={rss_before} MB -> after={rss_after} MB (delta=+{round(rss_after - rss_before, 2)} MB)")

    illustrative_cases = [
        {
            "name": "Illustrative Consistent Mechanism",
            "premise": (
                "Gefitinib selectively inhibits the epidermal growth factor receptor (EGFR) tyrosine "
                "kinase domain, blocking downstream autophosphorylation and cell proliferation in "
                "non-small cell lung cancer lines."
            ),
            "hypothesis": "Gefitinib inhibits EGFR tyrosine kinase activity in lung cancer cells.",
        },
        {
            "name": "Illustrative Inconsistent Mechanism (Role/Target Reversal)",
            "premise": (
                "In pancreatic beta cells, elevated extracellular glucose enters via GLUT2 and "
                "triggers ATP-sensitive potassium channel closure, stimulating insulin secretion."
            ),
            "hypothesis": "Insulin stimulates GLUT2 degradation to suppress glucose entry in beta cells.",
        },
    ]

    print("\n--- 3. Single-Pair Directional Inference (Premise=Passage, Hypothesis=Claim) ---")
    for tc in illustrative_cases:
        t0 = time.perf_counter()
        pred = model.predict_pair(premise=tc["premise"], hypothesis=tc["hypothesis"])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\nCase: {tc['name']}")
        print(f"  Label:            {pred['label']}")
        print(f"  Raw Logits:       {pred['raw_logits']}")
        print(f"  Uncalibrated Prob:{pred['class_probabilities']}")
        print(f"  Confidence:       {pred['confidence']} (calibrated={pred['calibrated']})")
        print(f"  Latency:          {latency_ms:.1f} ms")

    print("\n--- 4. Batch Inference Smoke Test ---")
    batch_pairs = [(tc["premise"], tc["hypothesis"]) for tc in illustrative_cases]
    t_batch = time.perf_counter()
    batch_preds = model.predict_batch(batch_pairs)
    batch_ms = (time.perf_counter() - t_batch) * 1000.0
    print(f"Batch of {len(batch_pairs)} pairs completed in {batch_ms:.1f} ms")
    for idx, bp in enumerate(batch_preds):
        print(f"  Item {idx + 1}: label={bp['label']}, logits={bp['raw_logits']}, probs={bp['class_probabilities']}")

    print("\n--- 5. Unload Lifecycle Test ---")
    model.unload_model()
    print(f"is_loaded after unload: {model.is_loaded()}")
    print("\nNOTE: Illustrative smoke-test outputs only; not a benchmark accuracy evaluation.")


if __name__ == "__main__":
    main()
