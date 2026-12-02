"""BioNLI Dataset Preprocessing and BiomedBERT Training Preparation.

Evidentara Phase 5.2B:
- Rigorous schema validation and CSV loading for official BioNLI balanced dataset.
- Native binary classification mapping (pos -> 1; 12 perturbation categories -> 0).
- Leakage isolation (ori_conclusion, label_cat, and pmid excluded from model inputs).
- Deterministic example ID generation and source attribution preservation.
- Full token-length profiling and evidence-based max_length evaluation.
- Generation of lightweight, clean prepared JSONL datasets.
"""

from __future__ import annotations

import hashlib
import json
import logging
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

# Official BioNLI expected column schema
EXPECTED_COLUMNS = ["pmid", "supp_set", "conclusion", "label_cat", "ori_conclusion"]

# Verified official perturbation category allowlist
# Maps category to binary target: pos -> 1 (consistent); perturbations -> 0 (inconsistent)
OFFICIAL_PERTURBATION_ALLOWLIST: dict[str, int] = {
    "pos": 1,
    "SEP": 0,
    "SEN": 0,
    "SREO": 0,
    "posToNeg": 0,
    "LPR": 0,
    "swap_number": 0,
    "generation_nd_SEN": 0,
    "generation": 0,
    "generation_nd": 0,
    "SRE": 0,
    "negToPos": 0,
    "generation_nd_SRE": 0,
}

EXPECTED_ROW_COUNTS: dict[str, int] = {
    "train": 5544,
    "dev": 12806,
}


def normalize_scientific_text(text: str) -> str:
    """Normalize unicode and whitespace without altering scientific terminology or chemical formulas."""
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    # NFKC normalizes compatibility characters while preserving Greek symbols and numerals
    normalized = unicodedata.normalize("NFKC", text)
    # Collapse multiple whitespace / tabs / newlines into single spaces
    return " ".join(normalized.split())


def generate_example_id(split: str, pmid: int | str, premise: str, hypothesis: str) -> str:
    """Generate a deterministic, reproducible identifier for a (premise, hypothesis) instance."""
    content_hash = hashlib.sha256(f"{premise}|||{hypothesis}".encode()).hexdigest()[:12]
    return f"bionli_{split}_{pmid}_{content_hash}"


def load_and_validate_bionli_csv(
    file_path: str | Path,
    split: str,
    strict_row_count: bool = True,
) -> pd.DataFrame:
    """Load and validate an official BioNLI CSV file.

    Performs schema validation, empty check, label allowlist verification,
    text normalization, and deterministic ID assignment.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"BioNLI dataset file not found at: {path}")

    df = pd.read_csv(path)

    # 1. Schema Validation
    actual_cols = list(df.columns)
    if actual_cols != EXPECTED_COLUMNS:
        raise ValueError(
            f"Schema mismatch in {path.name}: Expected columns {EXPECTED_COLUMNS}, got {actual_cols}"
        )

    # 2. Row count verification
    if strict_row_count and split in EXPECTED_ROW_COUNTS:
        expected_rows = EXPECTED_ROW_COUNTS[split]
        if len(df) != expected_rows:
            raise ValueError(
                f"Row count mismatch in {path.name}: Expected {expected_rows} rows, got {len(df)}"
            )

    # 3. Null and empty string checks
    null_counts = df.isnull().sum()
    if null_counts.any():
        cols_with_null = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Null values detected in {path.name}: {cols_with_null}")

    # 4. Unknown perturbation label rejection
    unique_labels = set(df["label_cat"].unique())
    unknown_labels = unique_labels - set(OFFICIAL_PERTURBATION_ALLOWLIST.keys())
    if unknown_labels:
        raise ValueError(
            f"Unknown perturbation categories detected in {path.name}: {unknown_labels}. "
            f"Allowed categories: {set(OFFICIAL_PERTURBATION_ALLOWLIST.keys())}"
        )

    # 5. Text normalization and empty check
    df["premise"] = df["supp_set"].apply(normalize_scientific_text)
    df["hypothesis"] = df["conclusion"].apply(normalize_scientific_text)

    empty_premise = (df["premise"].str.strip() == "").sum()
    empty_hypothesis = (df["hypothesis"].str.strip() == "").sum()
    if empty_premise > 0 or empty_hypothesis > 0:
        raise ValueError(
            f"Empty premise or hypothesis text detected in {path.name}: "
            f"empty_premise={empty_premise}, empty_hypothesis={empty_hypothesis}"
        )

    # 6. Binary label mapping
    df["label"] = df["label_cat"].map(OFFICIAL_PERTURBATION_ALLOWLIST).astype(int)

    # 7. Deterministic example ID generation
    df["example_id"] = [
        generate_example_id(split, pmid, p, h)
        for pmid, p, h in zip(df["pmid"], df["premise"], df["hypothesis"], strict=False)
    ]

    return df


def validate_cross_split_leakage(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verify strict zero-leakage between training and development splits."""
    train_pmids = set(train_df["pmid"].astype(str))
    dev_pmids = set(dev_df["pmid"].astype(str))
    pmid_overlap = train_pmids.intersection(dev_pmids)

    train_pairs = set(zip(train_df["premise"], train_df["hypothesis"], strict=False))
    dev_pairs = set(zip(dev_df["premise"], dev_df["hypothesis"], strict=False))
    pair_overlap = train_pairs.intersection(dev_pairs)

    train_ids = set(train_df["example_id"])
    dev_ids = set(dev_df["example_id"])
    id_overlap = train_ids.intersection(dev_ids)

    if pmid_overlap:
        raise ValueError(
            f"CRITICAL LEAKAGE: {len(pmid_overlap)} PMIDs overlap between train and dev! Sample: {list(pmid_overlap)[:5]}"
        )

    if pair_overlap:
        raise ValueError(
            f"CRITICAL LEAKAGE: {len(pair_overlap)} (premise, hypothesis) pairs overlap between train and dev!"
        )

    if id_overlap:
        raise ValueError(
            f"CRITICAL LEAKAGE: {len(id_overlap)} example IDs overlap between train and dev!"
        )

    return {
        "train_unique_pmids": len(train_pmids),
        "dev_unique_pmids": len(dev_pmids),
        "pmid_overlap_count": len(pmid_overlap),
        "pair_overlap_count": len(pair_overlap),
        "id_overlap_count": len(id_overlap),
        "leakage_status": "zero_leakage_verified",
    }


def compute_token_length_statistics(
    tokenizer: PreTrainedTokenizerBase,
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Measure exact combined token-length distribution for (premise, hypothesis) pairs."""
    premises = df["premise"].tolist()
    hypotheses = df["hypothesis"].tolist()

    lengths: list[int] = []
    premise_lengths: list[int] = []
    hypothesis_lengths: list[int] = []

    # Batch encode pairs without truncation to obtain true unconstrained token counts
    batch_size = 500
    for i in range(0, len(premises), batch_size):
        batch_p = premises[i : i + batch_size]
        batch_h = hypotheses[i : i + batch_size]

        enc_pair = tokenizer(batch_p, batch_h, truncation=False, add_special_tokens=True)
        for ids in enc_pair["input_ids"]:
            lengths.append(len(ids))

        enc_p = tokenizer(batch_p, truncation=False, add_special_tokens=False)
        for ids in enc_p["input_ids"]:
            premise_lengths.append(len(ids))

        enc_h = tokenizer(batch_h, truncation=False, add_special_tokens=False)
        for ids in enc_h["input_ids"]:
            hypothesis_lengths.append(len(ids))

    arr = np.array(lengths)
    total_count = len(arr)

    stats = {
        "count": int(total_count),
        "mean_length": round(float(np.mean(arr)), 2),
        "std_length": round(float(np.std(arr)), 2),
        "median_length": float(np.median(arr)),
        "min_length": int(np.min(arr)),
        "max_length": int(np.max(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "pct_exceeding_256": round(float(np.sum(arr > 256) / total_count * 100), 2),
        "pct_exceeding_384": round(float(np.sum(arr > 384) / total_count * 100), 2),
        "pct_exceeding_512": round(float(np.sum(arr > 512) / total_count * 100), 2),
        "premise_mean_length": round(float(np.mean(premise_lengths)), 2),
        "hypothesis_mean_length": round(float(np.mean(hypothesis_lengths)), 2),
    }

    return stats


def prepare_tokenized_records(
    tokenizer: PreTrainedTokenizerBase,
    df: pd.DataFrame,
    max_length: int = 256,
) -> list[dict[str, Any]]:
    """Tokenize (premise, hypothesis) pairs and package into model-ready JSONL records.

    Strictly excludes ori_conclusion, label_cat, and pmid from model tensor inputs.
    Preserves them as metadata fields for attribution and subgroup evaluation.
    """
    premises = df["premise"].tolist()
    hypotheses = df["hypothesis"].tolist()
    labels = df["label"].tolist()
    pmids = df["pmid"].tolist()
    categories = df["label_cat"].tolist()
    example_ids = df["example_id"].tolist()

    records: list[dict[str, Any]] = []

    batch_size = 500
    for i in range(0, len(premises), batch_size):
        batch_p = premises[i : i + batch_size]
        batch_h = hypotheses[i : i + batch_size]
        batch_l = labels[i : i + batch_size]
        batch_pmid = pmids[i : i + batch_size]
        batch_cat = categories[i : i + batch_size]
        batch_eid = example_ids[i : i + batch_size]

        encodings = tokenizer(
            batch_p,
            batch_h,
            max_length=max_length,
            truncation=True,
            padding=False,
            return_token_type_ids=True,
            add_special_tokens=True,
        )

        for j in range(len(batch_p)):
            input_ids = encodings["input_ids"][j]
            attention_mask = encodings["attention_mask"][j]
            token_type_ids = encodings.get("token_type_ids", [None] * len(batch_p))[j]

            records.append({
                "example_id": batch_eid[j],
                "pmid": int(batch_pmid[j]),
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
                "label": int(batch_l[j]),
                "perturbation_category": str(batch_cat[j]),
                "token_count": len(input_ids),
                "is_truncated": len(input_ids) >= max_length,
            })

    return records


def save_records_to_jsonl(
    records: list[dict[str, Any]],
    output_path: str | Path,
) -> tuple[int, str]:
    """Save prepared records to JSONL file with LF line endings and compute SHA-256 checksum."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            f.write(line)

    file_size = path.stat().st_size
    with open(path, "rb") as f:
        checksum = hashlib.sha256(f.read()).hexdigest()
    return file_size, checksum
