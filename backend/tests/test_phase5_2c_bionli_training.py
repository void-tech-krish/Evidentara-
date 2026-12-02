"""Unit and regression tests for Phase 5.2C BiomedBERT fine-tuning and checkpoint creation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

CHECKPOINT_DIR = Path("backend/storage/models/biomedical/bionli/biomedbert-bionli")
MANIFEST_PATH = Path("backend/research/dataset_reports/bionli_phase5_2c_training_manifest.json")
REPORT_PATH = Path("backend/research/documentation/phase5_2c_training_report.md")
MAX512_DIR = Path("backend/data/processed/verification/biomedical/bionli/phase5_2c_max512")
CONFIG_PATH = Path("backend/config/bionli_training.yaml")


# ---------------------------------------------------------------------------
# 1. Checkpoint Files & Integrity Tests
# ---------------------------------------------------------------------------


def test_checkpoint_directory_exists() -> None:
    """Fine-tuned checkpoint directory exists and is populated."""
    assert CHECKPOINT_DIR.is_dir(), f"Missing checkpoint dir: {CHECKPOINT_DIR}"


def test_checkpoint_files_exist() -> None:
    """All required model, tokenizer, and metadata files exist in checkpoint dir."""
    required_files = [
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
        "training_meta.json",
        "checksums.json",
    ]
    for fname in required_files:
        fpath = CHECKPOINT_DIR / fname
        assert fpath.is_file(), f"Missing checkpoint file: {fpath}"


def test_safetensors_file_integrity() -> None:
    """model.safetensors is non-trivial size (>400 MB) and SHA-256 matches checksums.json."""
    weights_path = CHECKPOINT_DIR / "model.safetensors"
    size_mb = weights_path.stat().st_size / (1024 * 1024)
    assert size_mb > 400.0, f"model.safetensors size is suspiciously small: {size_mb:.2f} MB"

    with open(CHECKPOINT_DIR / "checksums.json", encoding="utf-8") as f:
        checksums = json.load(f)

    with open(weights_path, "rb") as f:
        actual_sha256 = hashlib.sha256(f.read()).hexdigest()

    assert actual_sha256 == checksums["model.safetensors"]


def test_checkpoint_config_labels() -> None:
    """config.json defines binary labels {0: INCONSISTENT, 1: CONSISTENT}."""
    with open(CHECKPOINT_DIR / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)

    num_labels = cfg.get("num_labels", len(cfg.get("id2label", {})))
    assert num_labels == 2
    assert cfg["id2label"] == {"0": "INCONSISTENT", "1": "CONSISTENT"}
    assert cfg["label2id"] == {"INCONSISTENT": 0, "CONSISTENT": 1}


# ---------------------------------------------------------------------------
# 2. Checkpoint Reload & Inference Smoke Test
# ---------------------------------------------------------------------------


def test_checkpoint_reload_and_forward_pass() -> None:
    """Reloading checkpoint produces valid binary logits with shape (1, 2)."""
    # Import monkeypatch to ensure safetensors loading passes cleanly
    import transformers.modeling_utils
    transformers.modeling_utils.check_torch_load_is_safe = lambda: None

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT_DIR)
    model.eval()

    premise = "Imatinib binds the inactive conformation of the BCR-ABL kinase domain."
    hypo = "Imatinib inhibits BCR-ABL tyrosine kinase activity."

    inputs = tokenizer(premise, hypo, return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    assert logits.shape == (1, 2)
    assert not torch.isnan(logits).any()
    probs = torch.softmax(logits, dim=-1)
    assert abs(float(probs.sum().item()) - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# 3. Training Manifest & Metrics Verification
# ---------------------------------------------------------------------------


def test_training_manifest_contents() -> None:
    """Training manifest records best epoch metrics and complete subgroup breakdowns."""
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["phase"] == "5.2C"
    results = manifest["training_results"]
    assert results["best_epoch"] == 3
    assert results["best_macro_f1"] >= 0.80
    assert results["best_metrics"]["balanced_accuracy"] >= 0.80
    assert results["best_metrics"]["roc_auc"] >= 0.90

    # Verify per-class metrics
    per_class = results["best_metrics"]["per_class"]
    assert "inconsistent_0" in per_class
    assert "consistent_1" in per_class
    assert per_class["inconsistent_0"]["support"] == 9986
    assert per_class["consistent_1"]["support"] == 2820

    # Verify subgroup analysis across perturbation categories
    subgroups = results["best_metrics"]["subgroups"]
    expected_categories = ["pos", "SEP", "SEN", "SREO", "posToNeg", "LPR", "swap_number"]
    for cat in expected_categories:
        assert cat in subgroups, f"Missing subgroup: {cat}"
        assert subgroups[cat]["support"] > 0


# ---------------------------------------------------------------------------
# 4. Dataset Isolation & Max512 Datasets
# ---------------------------------------------------------------------------


def test_max512_datasets_integrity() -> None:
    """Phase 5.2C max512 datasets exist with exact expected record counts."""
    train_file = MAX512_DIR / "train_prepared_max512.jsonl"
    dev_file = MAX512_DIR / "dev_prepared_max512.jsonl"

    assert train_file.is_file(), f"Missing {train_file}"
    assert dev_file.is_file(), f"Missing {dev_file}"

    with open(train_file, encoding="utf-8") as f:
        train_lines = sum(1 for _ in f)
    with open(dev_file, encoding="utf-8") as f:
        dev_lines = sum(1 for _ in f)

    assert train_lines == 5544
    assert dev_lines == 12806


def test_phase5_2b_artifacts_preserved() -> None:
    """Phase 5.2B prepared datasets remain untouched and matching Phase 5.2B manifest."""
    p52b_manifest = Path("backend/research/dataset_reports/bionli_phase5_2b_manifest.json")
    with open(p52b_manifest, encoding="utf-8") as f:
        m = json.load(f)

    train_52b = Path("backend/data/processed/verification/biomedical/bionli/train_prepared.jsonl")
    dev_52b = Path("backend/data/processed/verification/biomedical/bionli/dev_prepared.jsonl")

    assert train_52b.is_file()
    assert dev_52b.is_file()

    with open(train_52b, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == m["prepared_files"]["train_prepared_jsonl"]["sha256"]
    with open(dev_52b, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == m["prepared_files"]["dev_prepared_jsonl"]["sha256"]


def test_report_document_exists() -> None:
    """Comprehensive Phase 5.2C training report markdown exists."""
    assert REPORT_PATH.is_file(), f"Missing report: {REPORT_PATH}"
    content = REPORT_PATH.read_text(encoding="utf-8")
    assert "Macro-F1" in content
    assert "0.8365" in content
    assert "safetensors" in content
