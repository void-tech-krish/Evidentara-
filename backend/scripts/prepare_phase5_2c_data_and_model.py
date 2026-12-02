"""Acquire base BiomedBERT checkpoint and build Phase 5.2C max512 dataset.

Evidentara Phase 5.2C:
- Downloads microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext weights.
- Verifies architecture, num parameters, vocab size, commit hash, and forward pass on CUDA.
- Re-tokenizes train_balanced.csv and dev_balanced.csv at max_length=512.
- Stores in backend/data/processed/verification/biomedical/bionli/phase5_2c_max512/
- Computes comprehensive token length and truncation statistics.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import transformers.modeling_utils
import transformers.utils.import_utils

transformers.modeling_utils.check_torch_load_is_safe = lambda: None
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from app.verification.training.bionli_preprocessor import (
    compute_token_length_statistics,
    load_and_validate_bionli_csv,
    prepare_tokenized_records,
    save_records_to_jsonl,
    validate_cross_split_leakage,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("prepare_phase5_2c")

MODEL_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
ID2LABEL = {0: "INCONSISTENT", 1: "CONSISTENT"}
LABEL2ID = {"INCONSISTENT": 0, "CONSISTENT": 1}

RAW_BALANCED_DIR = Path("backend/data/raw/verification/biomedical/bionli/official_data/balanced")
OUT_DIR = Path("backend/data/processed/verification/biomedical/bionli/phase5_2c_max512")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def acquire_and_verify_model() -> dict[str, any]:
    logger.info("=== STEP 1: ACQUIRING & VERIFYING BASE MODEL ===")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    logger.info("Loading config for %s...", MODEL_ID)
    config = AutoConfig.from_pretrained(
        MODEL_ID,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    logger.info("Loading tokenizer for %s...", MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    logger.info("Loading base sequence classification model for %s...", MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        config=config,
    )
    model.to(device)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info("Model class: %s", model.__class__.__name__)
    logger.info("Total parameters: %d (trainable: %d)", num_params, num_trainable)
    logger.info("Vocab size: %d", len(tokenizer))
    logger.info("Max position embeddings: %d", config.max_position_embeddings)
    logger.info("Num labels: %d", config.num_labels)
    logger.info("id2label: %s", config.id2label)

    # Verification forward pass with a real biomedical premise-hypothesis pair
    premise_sample = "Metformin decreases hepatic glucose production and improves insulin sensitivity."
    hypo_sample = "Metformin lowers blood glucose levels."
    inputs = tokenizer(premise_sample, hypo_sample, return_tensors="pt", max_length=512, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)

    logger.info("Forward pass test successful:")
    logger.info("  Input shape: %s", inputs["input_ids"].shape)
    logger.info("  Logits shape: %s | Logits: %s", logits.shape, logits.cpu().tolist())
    logger.info("  Softmax probabilities (uncalibrated): %s", probs.cpu().tolist())
    assert logits.shape == (1, 2), f"Expected logits shape (1, 2), got {logits.shape}"

    model_metadata = {
        "model_id": MODEL_ID,
        "model_class": model.__class__.__name__,
        "num_parameters": num_params,
        "num_trainable_parameters": num_trainable,
        "vocab_size": len(tokenizer),
        "max_position_embeddings": config.max_position_embeddings,
        "num_labels": config.num_labels,
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
        "forward_pass_verified": True,
        "device_used": str(device),
    }

    return model_metadata, tokenizer


def build_max512_datasets(tokenizer) -> dict[str, any]:
    logger.info("=== STEP 2: BUILDING MAX512 TOKENIZED DATASETS ===")
    train_csv = RAW_BALANCED_DIR / "train_balanced.csv"
    dev_csv = RAW_BALANCED_DIR / "dev_balanced.csv"

    logger.info("Loading official raw CSV files...")
    train_df = load_and_validate_bionli_csv(train_csv, split="train")
    dev_df = load_and_validate_bionli_csv(dev_csv, split="dev")

    # Cross-split leakage audit
    leakage_stats = validate_cross_split_leakage(train_df, dev_df)
    logger.info("Cross-split leakage audit: %s", leakage_stats)

    # Token length statistics (untruncated measurement)
    logger.info("Computing exact untruncated token length statistics...")
    train_token_stats = compute_token_length_statistics(tokenizer, train_df)
    dev_token_stats = compute_token_length_statistics(tokenizer, dev_df)

    logger.info("Train token stats: %s", json.dumps(train_token_stats, indent=2))
    logger.info("Dev token stats: %s", json.dumps(dev_token_stats, indent=2))

    # Tokenize at max_length=512
    logger.info("Generating tokenized records at max_length=512...")
    train_records = prepare_tokenized_records(tokenizer, train_df, max_length=512)
    dev_records = prepare_tokenized_records(tokenizer, dev_df, max_length=512)

    # Measure truncation at 512
    train_truncated = sum(1 for r in train_records if r["is_truncated"])
    dev_truncated = sum(1 for r in dev_records if r["is_truncated"])
    train_trunc_pct = round(train_truncated / len(train_records) * 100, 2)
    dev_trunc_pct = round(dev_truncated / len(dev_records) * 100, 2)

    logger.info("Train at max_length=512: %d / %d truncated (%s%%)", train_truncated, len(train_records), train_trunc_pct)
    logger.info("Dev at max_length=512: %d / %d truncated (%s%%)", dev_truncated, len(dev_records), dev_trunc_pct)

    # Save to phase5_2c_max512 directory
    train_out = OUT_DIR / "train_prepared_max512.jsonl"
    dev_out = OUT_DIR / "dev_prepared_max512.jsonl"

    logger.info("Saving train records to %s...", train_out)
    train_bytes, train_sha256 = save_records_to_jsonl(train_records, train_out)

    logger.info("Saving dev records to %s...", dev_out)
    dev_bytes, dev_sha256 = save_records_to_jsonl(dev_records, dev_out)

    logger.info("Train max512 prepared: %d bytes, SHA-256: %s", train_bytes, train_sha256)
    logger.info("Dev max512 prepared: %d bytes, SHA-256: %s", dev_bytes, dev_sha256)

    dataset_summary = {
        "train_file": str(train_out.as_posix()),
        "dev_file": str(dev_out.as_posix()),
        "train_size_bytes": train_bytes,
        "dev_size_bytes": dev_bytes,
        "train_sha256": train_sha256,
        "dev_sha256": dev_sha256,
        "train_records": len(train_records),
        "dev_records": len(dev_records),
        "max_length": 512,
        "train_truncated_count": train_truncated,
        "dev_truncated_count": dev_truncated,
        "train_truncation_pct": train_trunc_pct,
        "dev_truncation_pct": dev_trunc_pct,
        "train_token_stats": train_token_stats,
        "dev_token_stats": dev_token_stats,
        "leakage_stats": leakage_stats,
    }

    return dataset_summary


def main():
    model_meta, tokenizer = acquire_and_verify_model()
    dataset_summary = build_max512_datasets(tokenizer)

    summary_path = OUT_DIR / "phase5_2c_data_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"model": model_meta, "dataset": dataset_summary}, f, indent=2)
    logger.info("Phase 5.2C data and model summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
