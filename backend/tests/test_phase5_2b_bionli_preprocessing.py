"""Unit tests for BioNLI dataset preprocessing and BiomedBERT training preparation (Phase 5.2B)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from transformers import AutoTokenizer

from app.verification.training.bionli_preprocessor import (
    EXPECTED_COLUMNS,
    OFFICIAL_PERTURBATION_ALLOWLIST,
    generate_example_id,
    load_and_validate_bionli_csv,
    normalize_scientific_text,
    prepare_tokenized_records,
    validate_cross_split_leakage,
)

RAW_BALANCED_DIR = Path("backend/data/raw/verification/biomedical/bionli/official_data/balanced")
PROCESSED_DIR = Path("backend/data/processed/verification/biomedical/bionli")
MANIFEST_PATH = Path("backend/research/dataset_reports/bionli_phase5_2b_manifest.json")
CONFIG_PATH = Path("backend/config/bionli_training.yaml")


# ---------------------------------------------------------------------------
# 1. Text Normalization & Deterministic IDs
# ---------------------------------------------------------------------------


def test_normalize_scientific_text() -> None:
    """Normalizes whitespace and unicode without destroying Greek symbols or chemical formulas."""
    raw = "  Inhibition   of  TGF-β1   by \t 10 µM compound \n at 37°C.  "
    clean = normalize_scientific_text(raw)
    assert clean == "Inhibition of TGF-β1 by 10 μM compound at 37°C."
    assert "β" in clean
    assert "μ" in clean


def test_generate_example_id_deterministic() -> None:
    """Deterministic example IDs match across multiple runs for identical inputs."""
    id1 = generate_example_id("train", 12345, "Premise sentence.", "Hypothesis sentence.")
    id2 = generate_example_id("train", 12345, "Premise sentence.", "Hypothesis sentence.")
    id3 = generate_example_id("dev", 12345, "Premise sentence.", "Hypothesis sentence.")
    id4 = generate_example_id("train", 12345, "Premise sentence.", "Different hypothesis.")

    assert id1 == id2
    assert id1.startswith("bionli_train_12345_")
    assert id1 != id3  # different split
    assert id1 != id4  # different hypothesis


# ---------------------------------------------------------------------------
# 2. Schema Validation & CSV Ingestion
# ---------------------------------------------------------------------------


def test_load_and_validate_train_csv() -> None:
    """Official train_balanced.csv loads correctly with exact expected rows and columns."""
    train_path = RAW_BALANCED_DIR / "train_balanced.csv"
    if not train_path.exists():
        pytest.skip("train_balanced.csv not available")

    df = load_and_validate_bionli_csv(train_path, split="train")
    assert len(df) == 5544
    assert list(df.columns) == EXPECTED_COLUMNS + ["premise", "hypothesis", "label", "example_id"]
    assert df["label"].value_counts().to_dict() == {1: 2790, 0: 2754}
    assert df["pmid"].nunique() == 5544


def test_load_and_validate_dev_csv() -> None:
    """Official dev_balanced.csv loads correctly with exact expected rows and columns."""
    dev_path = RAW_BALANCED_DIR / "dev_balanced.csv"
    if not dev_path.exists():
        pytest.skip("dev_balanced.csv not available")

    df = load_and_validate_bionli_csv(dev_path, split="dev")
    assert len(df) == 12806
    assert df["label"].value_counts().to_dict() == {0: 9986, 1: 2820}
    assert df["pmid"].nunique() == 2820


def test_schema_mismatch_raises_value_error(tmp_path: Path) -> None:
    """Files with missing or unexpected columns fail schema validation."""
    bad_df = pd.DataFrame({
        "pmid": [1],
        "supp_set": ["premise"],
        "conclusion": ["hypothesis"],
        # missing label_cat and ori_conclusion
    })
    bad_csv = tmp_path / "bad.csv"
    bad_df.to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Schema mismatch"):
        load_and_validate_bionli_csv(bad_csv, split="train", strict_row_count=False)


def test_unknown_label_raises_value_error(tmp_path: Path) -> None:
    """Unknown label categories (e.g. neutral or synthetic) raise validation error."""
    invalid_df = pd.DataFrame({
        "pmid": [1, 2],
        "supp_set": ["p1", "p2"],
        "conclusion": ["c1", "c2"],
        "label_cat": ["pos", "unauthorized_perturbation_category"],
        "ori_conclusion": ["c1", "c2"],
    })
    invalid_csv = tmp_path / "invalid_label.csv"
    invalid_df.to_csv(invalid_csv, index=False)

    with pytest.raises(ValueError, match="Unknown perturbation categories"):
        load_and_validate_bionli_csv(invalid_csv, split="test_split", strict_row_count=False)


def test_binary_label_mapping_all_categories() -> None:
    """All 12 official perturbation strategies map to 0, and pos maps to 1."""
    assert OFFICIAL_PERTURBATION_ALLOWLIST["pos"] == 1
    assert len(OFFICIAL_PERTURBATION_ALLOWLIST) == 13

    for cat, val in OFFICIAL_PERTURBATION_ALLOWLIST.items():
        if cat == "pos":
            assert val == 1
        else:
            assert val == 0


# ---------------------------------------------------------------------------
# 3. Leakage Prevention
# ---------------------------------------------------------------------------


def test_leakage_columns_excluded_from_model_inputs() -> None:
    """ori_conclusion, label_cat, and pmid must not be contained in premise or hypothesis."""
    train_path = RAW_BALANCED_DIR / "train_balanced.csv"
    if not train_path.exists():
        pytest.skip("train_balanced.csv not available")

    df = load_and_validate_bionli_csv(train_path, split="train")
    sample = df.head(10)

    for _, row in sample.iterrows():
        # Hypothesis must equal conclusion, not ori_conclusion
        assert row["hypothesis"] == normalize_scientific_text(row["conclusion"])
        # Premise must equal supp_set
        assert row["premise"] == normalize_scientific_text(row["supp_set"])
        # String representations of pmid should not be injected as prefixes
        assert not row["premise"].startswith(str(row["pmid"]))


def test_cross_split_zero_leakage_verified() -> None:
    """Train and Dev splits have 0 PMID overlap and 0 pair overlap."""
    train_path = RAW_BALANCED_DIR / "train_balanced.csv"
    dev_path = RAW_BALANCED_DIR / "dev_balanced.csv"
    if not train_path.exists() or not dev_path.exists():
        pytest.skip("Raw CSV files not available")

    train_df = load_and_validate_bionli_csv(train_path, split="train")
    dev_df = load_and_validate_bionli_csv(dev_path, split="dev")

    stats = validate_cross_split_leakage(train_df, dev_df)
    assert stats["pmid_overlap_count"] == 0
    assert stats["pair_overlap_count"] == 0
    assert stats["id_overlap_count"] == 0
    assert stats["leakage_status"] == "zero_leakage_verified"


def test_leakage_detection_raises_error() -> None:
    """validate_cross_split_leakage raises ValueError if overlap exists."""
    df1 = pd.DataFrame({
        "pmid": [100, 101],
        "premise": ["premise A", "premise B"],
        "hypothesis": ["hypo A", "hypo B"],
        "example_id": ["id1", "id2"],
    })
    df2 = pd.DataFrame({
        "pmid": [101, 102],  # 101 overlaps
        "premise": ["premise B", "premise C"],
        "hypothesis": ["hypo B", "hypo C"],
        "example_id": ["id2_alt", "id3"],
    })

    with pytest.raises(ValueError, match="CRITICAL LEAKAGE"):
        validate_cross_split_leakage(df1, df2)


# ---------------------------------------------------------------------------
# 4. Tokenization & Record Packaging
# ---------------------------------------------------------------------------


def test_prepare_tokenized_records_structure() -> None:
    """prepare_tokenized_records generates correctly structured dictionary records."""
    model_name = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    sample_df = pd.DataFrame({
        "pmid": [99991],
        "premise": ["Insulin regulates blood glucose levels in pancreatic beta cells."],
        "hypothesis": ["Insulin does not affect glucose concentration."],
        "label": [0],
        "label_cat": ["posToNeg"],
        "example_id": ["bionli_test_99991_abc123"],
    })

    records = prepare_tokenized_records(tokenizer, sample_df, max_length=256)
    assert len(records) == 1
    rec = records[0]

    assert rec["example_id"] == "bionli_test_99991_abc123"
    assert rec["pmid"] == 99991
    assert rec["label"] == 0
    assert rec["perturbation_category"] == "posToNeg"
    assert isinstance(rec["input_ids"], list)
    assert isinstance(rec["attention_mask"], list)
    assert isinstance(rec["token_type_ids"], list)
    assert rec["input_ids"][0] == tokenizer.cls_token_id
    assert rec["token_count"] <= 256
    assert rec["is_truncated"] is False


def test_prepare_tokenized_records_truncation_flag() -> None:
    """Records exceeding max_length have is_truncated set to True."""
    model_name = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Create a long premise that will exceed max_length=16
    long_df = pd.DataFrame({
        "pmid": [99992],
        "premise": ["word " * 30],
        "hypothesis": ["word " * 10],
        "label": [1],
        "label_cat": ["pos"],
        "example_id": ["bionli_test_99992_long"],
    })

    records = prepare_tokenized_records(tokenizer, long_df, max_length=16)
    assert len(records[0]["input_ids"]) == 16
    assert records[0]["is_truncated"] is True


# ---------------------------------------------------------------------------
# 5. Output Artifacts & Manifest Verification
# ---------------------------------------------------------------------------


def test_prepared_jsonl_files_exist_and_counts_match() -> None:
    """train_prepared.jsonl and dev_prepared.jsonl exist with exact expected record counts."""
    train_out = PROCESSED_DIR / "train_prepared.jsonl"
    dev_out = PROCESSED_DIR / "dev_prepared.jsonl"

    assert train_out.exists(), f"Missing {train_out}"
    assert dev_out.exists(), f"Missing {dev_out}"

    with open(train_out, encoding="utf-8") as f:
        train_lines = sum(1 for _ in f)
    with open(dev_out, encoding="utf-8") as f:
        dev_lines = sum(1 for _ in f)

    assert train_lines == 5544
    assert dev_lines == 12806


def test_manifest_matches_prepared_files() -> None:
    """Manifest JSON matches prepared JSONL files and records SHA-256 checksums."""
    assert MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}"

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["phase"] == "5.2B"
    train_info = manifest["prepared_files"]["train_prepared_jsonl"]
    dev_info = manifest["prepared_files"]["dev_prepared_jsonl"]

    assert train_info["record_count"] == 5544
    assert dev_info["record_count"] == 12806

    # Verify SHA-256 checksums match physical files
    train_path = Path(train_info["path"])
    dev_path = Path(dev_info["path"])

    with open(train_path, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == train_info["sha256"]
    with open(dev_path, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == dev_info["sha256"]


def test_training_config_yaml_validity() -> None:
    """Training config YAML contains valid required parameters."""
    assert CONFIG_PATH.exists(), f"Missing {CONFIG_PATH}"

    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["model"]["pretrained_model_name_or_path"] == "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    assert cfg["model"]["num_labels"] == 2
    assert cfg["training"]["epochs"] == 3
    assert cfg["training"]["per_device_train_batch_size"] == 2
    assert cfg["training"]["gradient_accumulation_steps"] == 8
    assert cfg["training"]["effective_batch_size"] == 16
    assert cfg["evaluation"]["early_stopping_metric"] == "macro_f1"
    assert cfg["evaluation"]["subgroup_evaluation"]["enabled"] is True
    assert len(cfg["evaluation"]["subgroup_evaluation"]["categories"]) == 13
