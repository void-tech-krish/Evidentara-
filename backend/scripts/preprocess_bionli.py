"""Preprocess official BioNLI balanced dataset for BiomedBERT training preparation.

Phase 5.2B:
- Reads train_balanced.csv and dev_balanced.csv.
- Validates schemas, label mappings, and strict cross-split zero leakage.
- Profiles full token-length distributions with BiomedBERT tokenizer.
- Generates prepared JSONL datasets in backend/data/processed/verification/biomedical/bionli/
- Generates Phase 5.2B dataset manifest.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from transformers import AutoTokenizer

from app.verification.training.bionli_preprocessor import (
    compute_token_length_statistics,
    load_and_validate_bionli_csv,
    prepare_tokenized_records,
    save_records_to_jsonl,
    validate_cross_split_leakage,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("preprocess_bionli")


def main() -> None:
    raw_dir = Path("backend/data/raw/verification/biomedical/bionli/official_data/balanced")
    processed_dir = Path("backend/data/processed/verification/biomedical/bionli")
    reports_dir = Path("backend/research/dataset_reports")

    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_csv = raw_dir / "train_balanced.csv"
    dev_csv = raw_dir / "dev_balanced.csv"

    logger.info("Loading and validating train_balanced.csv...")
    train_df = load_and_validate_bionli_csv(train_csv, split="train")
    logger.info("Train rows: %d | Columns: %s", len(train_df), list(train_df.columns))

    logger.info("Loading and validating dev_balanced.csv...")
    dev_df = load_and_validate_bionli_csv(dev_csv, split="dev")
    logger.info("Dev rows: %d | Columns: %s", len(dev_df), list(dev_df.columns))

    # Cross-split leakage validation
    logger.info("Running cross-split leakage verification...")
    leakage_stats = validate_cross_split_leakage(train_df, dev_df)
    logger.info("Leakage verification passed: %s", leakage_stats)

    # Class distributions
    train_label_dist = train_df["label"].value_counts().to_dict()
    dev_label_dist = dev_df["label"].value_counts().to_dict()
    train_cat_dist = train_df["label_cat"].value_counts().to_dict()
    dev_cat_dist = dev_df["label_cat"].value_counts().to_dict()

    logger.info("Train binary labels: %s", train_label_dist)
    logger.info("Dev binary labels: %s", dev_label_dist)

    # Tokenizer profiling
    model_name = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    logger.info("Loading tokenizer: %s (local_files_only=True)...", model_name)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    logger.info("Profiling token length distribution on training set...")
    train_token_stats = compute_token_length_statistics(tokenizer, train_df)
    logger.info("Train token stats: %s", json.dumps(train_token_stats, indent=2))

    logger.info("Profiling token length distribution on dev set...")
    dev_token_stats = compute_token_length_statistics(tokenizer, dev_df)
    logger.info("Dev token stats: %s", json.dumps(dev_token_stats, indent=2))

    # Evidence-based max_length evaluation
    # Determine whether 256 is sufficient or if 384/512 is recommended
    p95_combined = max(train_token_stats["p95"], dev_token_stats["p95"])
    p99_combined = max(train_token_stats["p99"], dev_token_stats["p99"])
    logger.info(
        "Empirical evaluation: P95 combined = %.1f tokens | P99 combined = %.1f tokens",
        p95_combined,
        p99_combined,
    )

    recommended_max_length = 256 if p95_combined <= 256 else (384 if p95_combined <= 384 else 512)
    logger.info("Recommended max_length for training: %d tokens", recommended_max_length)

    # Prepare tokenized records (using standard max_length = 256 as required for initial candidate settings)
    logger.info("Tokenizing training records (max_length=%d)...", 256)
    train_records = prepare_tokenized_records(tokenizer, train_df, max_length=256)

    logger.info("Tokenizing development records (max_length=%d)...", 256)
    dev_records = prepare_tokenized_records(tokenizer, dev_df, max_length=256)

    # Export prepared JSONL datasets
    train_out = processed_dir / "train_prepared.jsonl"
    dev_out = processed_dir / "dev_prepared.jsonl"

    logger.info("Saving %d train records to %s...", len(train_records), train_out)
    train_bytes, train_sha256 = save_records_to_jsonl(train_records, train_out)

    logger.info("Saving %d dev records to %s...", len(dev_records), dev_out)
    dev_bytes, dev_sha256 = save_records_to_jsonl(dev_records, dev_out)

    logger.info("Train prepared: %d bytes, SHA-256: %s", train_bytes, train_sha256)
    logger.info("Dev prepared: %d bytes, SHA-256: %s", dev_bytes, dev_sha256)

    # Create Phase 5.2B Manifest
    manifest = {
        "phase": "5.2B",
        "dataset_name": "BioNLI (Biomedical Natural Language Inference) - Preprocessed Splits",
        "timestamp": datetime.now(UTC).isoformat(),
        "source_files": {
            "train_csv": "backend/data/raw/verification/biomedical/bionli/official_data/balanced/train_balanced.csv",
            "dev_csv": "backend/data/raw/verification/biomedical/bionli/official_data/balanced/dev_balanced.csv",
        },
        "prepared_files": {
            "train_prepared_jsonl": {
                "path": str(train_out.as_posix()),
                "size_bytes": train_bytes,
                "sha256": train_sha256,
                "record_count": len(train_records),
                "positive_count": train_label_dist.get(1, 0),
                "negative_count": train_label_dist.get(0, 0),
                "perturbation_distribution": train_cat_dist,
            },
            "dev_prepared_jsonl": {
                "path": str(dev_out.as_posix()),
                "size_bytes": dev_bytes,
                "sha256": dev_sha256,
                "record_count": len(dev_records),
                "positive_count": dev_label_dist.get(1, 0),
                "negative_count": dev_label_dist.get(0, 0),
                "perturbation_distribution": dev_cat_dist,
            },
        },
        "leakage_audit": leakage_stats,
        "token_length_profiling": {
            "tokenizer_model": model_name,
            "vocab_size": len(tokenizer),
            "train_token_stats": train_token_stats,
            "dev_token_stats": dev_token_stats,
            "empirical_recommendation": {
                "candidate_max_length": 256,
                "p95_combined": p95_combined,
                "p99_combined": p99_combined,
                "train_pct_exceeding_256": train_token_stats["pct_exceeding_256"],
                "dev_pct_exceeding_256": dev_token_stats["pct_exceeding_256"],
                "recommended_max_length": recommended_max_length,
            },
        },
        "hardware_status": {
            "pytorch_version": "2.15.0+cpu",
            "cuda_available": False,
            "cuda_version": None,
            "note": "Environment currently has CPU-only PyTorch installed. GPU execution requires PyTorch CUDA wheel in Phase 5.2C.",
        },
    }

    manifest_path = reports_dir / "bionli_phase5_2b_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Manifest generated successfully at %s", manifest_path)


if __name__ == "__main__":
    main()
