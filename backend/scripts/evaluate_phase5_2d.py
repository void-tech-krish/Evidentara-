"""Phase 5.2D Offline Evaluation, Heuristic Comparison & Error Analysis Script.

Executes inside backend/.venv-bionli/ against the saved BioNLI-BiomedBERT checkpoint:
1. Audits checkpoint integrity & SHA-256 checksums.
2. Audits prepared max512 dev dataset (12,806 rows) and aligns raw clean pairs for heuristic comparison.
3. Runs batched deterministic GPU inference under torch.inference_mode().
4. Recomputes primary metrics and reconciles against Phase 5.2C training manifest.
5. Evaluates majority-class baseline and rule-based BiomedicalVerifier on identical pairs.
6. Computes perturbation-category subgroup metrics and PMID-grouped bootstrap 95% CIs.
7. Exports prediction_results.jsonl, false_positives.jsonl, false_negatives.jsonl,
   correct_predictions_sample.jsonl, and bionli_phase5_2d_evaluation_manifest.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.training.bionli_evaluator import (
    CALIBRATION_STATUS,
    compute_binary_classification_metrics,
    compute_majority_baseline_metrics,
    compute_perturbation_subgroups,
    evaluate_heuristic_verifier,
    export_jsonl_records,
    grouped_bootstrap_ci,
    make_premise_excerpt,
    sha256_file,
    verify_checkpoint_integrity,
)
from app.verification.training.bionli_preprocessor import load_and_validate_bionli_csv
from app.verification.training.bionli_trainer import BioNLIDataset, collate_bionli_batch, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("evaluate_phase5_2d")

DEFAULT_CHECKPOINT = Path("backend/storage/models/biomedical/bionli/biomedbert-bionli")
DEFAULT_DEV_JSONL = Path(
    "backend/data/processed/verification/biomedical/bionli/phase5_2c_max512/dev_prepared_max512.jsonl"
)
DEFAULT_DEV_CSV = Path("backend/data/raw/verification/biomedical/bionli/official_data/balanced/dev_balanced.csv")
DEFAULT_DATA_SUMMARY = Path(
    "backend/data/processed/verification/biomedical/bionli/phase5_2c_max512/phase5_2c_data_summary.json"
)
DEFAULT_TRAIN_MANIFEST = Path("backend/research/dataset_reports/bionli_phase5_2c_training_manifest.json")
DEFAULT_RESULTS_DIR = Path("backend/research/experiments/results/phase5_2d")
DEFAULT_EVAL_MANIFEST = Path("backend/research/dataset_reports/bionli_phase5_2d_evaluation_manifest.json")


def query_nvidia_smi() -> dict[str, Any]:
    """Inspect current GPU utilization and process memory via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        proc_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        return {
            "gpu_summary": out,
            "compute_processes": proc_out.splitlines() if proc_out else [],
        }
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5.2D BioNLI Evaluation & Error Analysis")
    parser.add_argument("--batch_size", type=int, default=8, help="Evaluation batch size")
    parser.add_argument("--bootstrap_iters", type=int, default=1000, help="PMID-grouped bootstrap iterations")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    # ------------------------------------------------------------------
    # 1. Pre-Evaluation Checkpoint & Dataset Audit
    # ------------------------------------------------------------------
    logger.info("=== 1. PRE-EVALUATION CHECKPOINT & DATASET AUDIT ===")
    ckpt_audit = verify_checkpoint_integrity(DEFAULT_CHECKPOINT, DEFAULT_TRAIN_MANIFEST)
    logger.info("Checkpoint integrity verified: %s", ckpt_audit["checkpoint_dir"])

    if not DEFAULT_DEV_JSONL.is_file():
        raise FileNotFoundError(f"Dev prepared max512 file not found: {DEFAULT_DEV_JSONL}")
    if not DEFAULT_DATA_SUMMARY.is_file():
        raise FileNotFoundError(f"Phase 5.2C data summary not found: {DEFAULT_DATA_SUMMARY}")

    with open(DEFAULT_DATA_SUMMARY, encoding="utf-8") as f:
        data_summary = json.load(f)

    expected_dev_sha = data_summary["dataset"]["dev_sha256"]
    actual_dev_sha = sha256_file(DEFAULT_DEV_JSONL)
    if actual_dev_sha != expected_dev_sha:
        raise ValueError(
            f"Dev prepared dataset SHA-256 mismatch: expected {expected_dev_sha}, got {actual_dev_sha}"
        )
    logger.info("Verified dev_prepared_max512.jsonl SHA-256: %s", actual_dev_sha)

    # Load prepared max512 records & clean raw CSV text (aligned by example_id)
    dev_ds = BioNLIDataset(DEFAULT_DEV_JSONL)
    assert len(dev_ds) == 12806, f"Expected 12806 dev records, got {len(dev_ds)}"

    dev_df = load_and_validate_bionli_csv(DEFAULT_DEV_CSV, split="dev")
    assert len(dev_df) == 12806

    dev_texts: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(dev_df.iterrows()):
        rec = dev_ds.records[idx]
        eid = str(row["example_id"])
        assert str(rec["example_id"]) == eid, f"Row {idx} example_id mismatch"
        assert int(rec["label"]) == int(row["label"]), f"Row {idx} label mismatch"
        assert str(rec["perturbation_category"]) == str(row["label_cat"]), f"Row {idx} category mismatch"
        assert int(rec["pmid"]) == int(row["pmid"]), f"Row {idx} pmid mismatch"
        assert len(rec["input_ids"]) <= 512, f"Row {idx} exceeds max_length 512"
        dev_texts.append({
            "example_id": eid,
            "pmid": int(row["pmid"]),
            "premise": str(row["premise"]),
            "hypothesis": str(row["hypothesis"]),
            "label": int(row["label"]),
            "label_cat": str(row["label_cat"]),
        })

    pos_count = sum(1 for r in dev_ds.records if int(r["label"]) == 1)
    neg_count = sum(1 for r in dev_ds.records if int(r["label"]) == 0)
    assert pos_count == 2820 and neg_count == 9986
    logger.info("Dataset verified: 12,806 examples (2,820 CONSISTENT, 9,986 INCONSISTENT) aligned 1:1 with CSV.")

    # ------------------------------------------------------------------
    # 2. Load Saved Checkpoint & Run Batched Deterministic Inference
    # ------------------------------------------------------------------
    logger.info("=== 2. LOADING SAVED CHECKPOINT & RUNNING INFERENCE ===")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_CHECKPOINT, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        DEFAULT_CHECKPOINT,
        local_files_only=True,
        use_safetensors=True,
    )
    model.to(device)
    model.eval()

    # Ensure token alignment check on first record
    sample_rec = dev_ds.records[0]
    sample_text = dev_texts[0]
    reencoded = tokenizer(
        sample_text["premise"],
        sample_text["hypothesis"],
        max_length=512,
        truncation=True,
        add_special_tokens=True,
    )
    assert reencoded["input_ids"] == sample_rec["input_ids"], "Tokenizer mismatch with prepared max512 inputs!"
    logger.info("Verified exact token-ID match between reloaded tokenizer and dev_prepared_max512.jsonl.")

    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_bionli_batch(b, pad_token_id=tokenizer.pad_token_id),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_logits: list[list[float]] = []
    all_probs: list[list[float]] = []
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_eids: list[str] = []
    all_pmids: list[int] = []
    all_cats: list[str] = []

    infer_start = time.perf_counter()
    with torch.inference_mode():
        for batch in dev_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_fp16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
                logits = outputs.logits
                loss = loss_fn(logits, labels)

            total_loss += float(loss.item())
            logits_fp32 = logits.float().cpu().numpy()
            probs_np = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            preds_np = np.argmax(probs_np, axis=-1)

            all_logits.extend([[round(float(x), 6) for x in row] for row in logits_fp32])
            all_probs.extend([[round(float(x), 6) for x in row] for row in probs_np])
            all_preds.extend([int(p) for p in preds_np])
            all_labels.extend([int(y) for y in labels.cpu().tolist()])
            all_eids.extend([str(e) for e in batch["example_ids"]])
            all_pmids.extend([int(p) for p in batch["pmids"]])
            all_cats.extend([str(c) for c in batch["categories"]])

    infer_duration = time.perf_counter() - infer_start
    avg_dev_loss = total_loss / len(dev_loader)

    max_alloc_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )
    max_reserved_mb = (
        round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )
    smi_info = query_nvidia_smi()

    logger.info(
        "Inference complete in %.2fs (%.3f ms/example) | Dev Loss: %.4f | Peak Alloc: %.2f MB | Peak Reserved: %.2f MB",
        infer_duration,
        (infer_duration / len(dev_ds)) * 1000.0,
        avg_dev_loss,
        max_alloc_mb,
        max_reserved_mb,
    )

    # ------------------------------------------------------------------
    # 3. Recompute Metrics & Reconcile with Phase 5.2C
    # ------------------------------------------------------------------
    logger.info("=== 3. RECOMPUTING PRIMARY METRICS & RECONCILIATION ===")
    pos_probs = [p[1] for p in all_probs]
    biomedbert_metrics = compute_binary_classification_metrics(
        y_true=all_labels,
        y_pred=all_preds,
        y_probs_pos=pos_probs,
        dev_loss=avg_dev_loss,
    )

    with open(DEFAULT_TRAIN_MANIFEST, encoding="utf-8") as f:
        train_manifest = json.load(f)
    prev_best = train_manifest["training_results"]["best_metrics"]

    cm_now = biomedbert_metrics["confusion_matrix"]
    reconciliation = {
        "phase5_2c_reported": {
            "macro_f1": prev_best["macro_f1"],
            "balanced_accuracy": prev_best["balanced_accuracy"],
            "accuracy": prev_best["accuracy"],
            "mcc": prev_best["mcc"],
            "roc_auc": prev_best["roc_auc"],
            "pr_auc": prev_best["pr_auc"],
            "dev_loss": prev_best["dev_loss"],
            "confusion_matrix": prev_best["confusion_matrix"],
        },
        "phase5_2d_recomputed": {
            "macro_f1": biomedbert_metrics["macro_f1"],
            "balanced_accuracy": biomedbert_metrics["balanced_accuracy"],
            "accuracy": biomedbert_metrics["accuracy"],
            "mcc": biomedbert_metrics["mcc"],
            "roc_auc": biomedbert_metrics["roc_auc"],
            "pr_auc": biomedbert_metrics["average_precision_pr_auc"],
            "dev_loss": biomedbert_metrics["dev_loss"],
            "confusion_matrix": cm_now["matrix"],
        },
        "exact_confusion_matrix_match": cm_now["matrix"] == prev_best["confusion_matrix"],
        "deltas": {
            "macro_f1_diff": round(biomedbert_metrics["macro_f1"] - prev_best["macro_f1"], 4),
            "balanced_accuracy_diff": round(
                biomedbert_metrics["balanced_accuracy"] - prev_best["balanced_accuracy"], 4
            ),
            "accuracy_diff": round(biomedbert_metrics["accuracy"] - prev_best["accuracy"], 4),
            "dev_loss_diff": round(biomedbert_metrics["dev_loss"] - prev_best["dev_loss"], 4),
        },
    }
    logger.info("Recomputed Macro-F1: %.4f | Bal Acc: %.4f | Acc: %.4f", biomedbert_metrics["macro_f1"], biomedbert_metrics["balanced_accuracy"], biomedbert_metrics["accuracy"])
    logger.info("Confusion Matrix: %s (Exact match with 5.2C: %s)", cm_now["matrix"], reconciliation["exact_confusion_matrix_match"])

    # ------------------------------------------------------------------
    # 4. Majority Baseline & BiomedicalVerifier Heuristic Comparison
    # ------------------------------------------------------------------
    logger.info("=== 4. MAJORITY BASELINE & HEURISTIC VERIFIER COMPARISON ===")
    majority_metrics = compute_majority_baseline_metrics(all_labels)
    logger.info(
        "Majority Baseline -> Acc: %.4f | Bal Acc: %.4f | Macro-F1: %.4f | MCC: %.4f",
        majority_metrics["accuracy"],
        majority_metrics["balanced_accuracy"],
        majority_metrics["macro_f1"],
        majority_metrics["mcc"],
    )

    # Prepare identical clean pairs in exact evaluation order
    heuristic_pairs = [
        {
            "example_id": dt["example_id"],
            "pmid": dt["pmid"],
            "premise": dt["premise"],
            "hypothesis": dt["hypothesis"],
            "label": dt["label"],
            "perturbation_category": dt["label_cat"],
        }
        for dt in dev_texts
    ]

    heuristic_start = time.perf_counter()
    heuristic_verifier = BiomedicalVerifier()
    heuristic_metrics = evaluate_heuristic_verifier(heuristic_verifier, heuristic_pairs)
    heuristic_duration = time.perf_counter() - heuristic_start
    heuristic_metrics["evaluation_duration_seconds"] = round(heuristic_duration, 2)
    logger.info(
        "BiomedicalVerifier -> Evaluated: %d / %d (Coverage: %.2f%%) | Abstentions: %d",
        heuristic_metrics["evaluated_predictions"],
        heuristic_metrics["total_examples"],
        heuristic_metrics["coverage_pct"],
        heuristic_metrics["abstentions"],
    )

    # ------------------------------------------------------------------
    # 5. Assemble Full Records, Subgroups & Grouped Bootstrap
    # ------------------------------------------------------------------
    logger.info("=== 5. PERTURBATION SUBGROUPS, ERROR EXPORT & GROUPED BOOTSTRAP ===")
    prediction_records: list[dict[str, Any]] = []
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    correct_by_cat: dict[str, list[dict[str, Any]]] = {}

    for i, eid in enumerate(all_eids):
        info = dev_texts[i]
        yt = all_labels[i]
        yp = all_preds[i]
        cat = all_cats[i]
        raw_rec = dev_ds.records[i]

        rec = {
            "example_id": eid,
            "pmid": all_pmids[i],
            "perturbation_category": cat,
            "true_label": yt,
            "true_label_name": "CONSISTENT" if yt == 1 else "INCONSISTENT",
            "predicted_label": yp,
            "predicted_label_name": "CONSISTENT" if yp == 1 else "INCONSISTENT",
            "is_correct": yt == yp,
            "token_count": int(raw_rec.get("token_count", len(raw_rec["input_ids"]))),
            "is_truncated": bool(raw_rec.get("is_truncated", False)),
            "relevant_premise_excerpt": make_premise_excerpt(info["premise"], max_chars=450),
            "hypothesis_text": info["hypothesis"],
            "raw_logits": all_logits[i],
            "uncalibrated_probabilities": all_probs[i],
            "calibration_status": CALIBRATION_STATUS,
        }
        prediction_records.append(rec)

        if yt == 0 and yp == 1:
            false_positives.append(rec)
        elif yt == 1 and yp == 0:
            false_negatives.append(rec)
        else:
            correct_by_cat.setdefault(cat, []).append(rec)

    # Stratified sample of correct predictions (up to 260 examples covering all categories)
    correct_sample: list[dict[str, Any]] = []
    for cat in sorted(correct_by_cat.keys()):
        cat_items = correct_by_cat[cat]
        take = min(20, len(cat_items))
        step = max(1, len(cat_items) // take)
        correct_sample.extend(cat_items[::step][:take])

    subgroup_metrics = compute_perturbation_subgroups(prediction_records, small_sample_threshold=100)
    bootstrap_ci = grouped_bootstrap_ci(
        prediction_records,
        n_bootstrap=args.bootstrap_iters,
        seed=args.seed,
        confidence_level=0.95,
    )
    logger.info("PMID-grouped bootstrap (N=%d PMIDs, %d iters): Macro-F1 CI = [%.4f, %.4f], Bal Acc CI = [%.4f, %.4f]",
                bootstrap_ci["unique_pmids"],
                bootstrap_ci["n_bootstrap"],
                bootstrap_ci["macro_f1"]["ci_lower"],
                bootstrap_ci["macro_f1"]["ci_upper"],
                bootstrap_ci["balanced_accuracy"]["ci_lower"],
                bootstrap_ci["balanced_accuracy"]["ci_upper"])

    # Truncation vs non-truncation error rate diagnostic
    trunc_recs = [r for r in prediction_records if r["is_truncated"]]
    nontrunc_recs = [r for r in prediction_records if not r["is_truncated"]]
    trunc_err_rate = round(
        sum(1 for r in trunc_recs if not r["is_correct"]) / len(trunc_recs) * 100, 2
    ) if trunc_recs else 0.0
    nontrunc_err_rate = round(
        sum(1 for r in nontrunc_recs if not r["is_correct"]) / len(nontrunc_recs) * 100, 2
    ) if nontrunc_recs else 0.0

    truncation_error_analysis = {
        "truncated_count": len(trunc_recs),
        "truncated_errors": sum(1 for r in trunc_recs if not r["is_correct"]),
        "truncated_error_rate_pct": trunc_err_rate,
        "non_truncated_count": len(nontrunc_recs),
        "non_truncated_errors": sum(1 for r in nontrunc_recs if not r["is_correct"]),
        "non_truncated_error_rate_pct": nontrunc_err_rate,
    }

    # Export JSONL artifacts
    pred_size, pred_sha = export_jsonl_records(
        prediction_records, DEFAULT_RESULTS_DIR / "prediction_results.jsonl"
    )
    fp_size, fp_sha = export_jsonl_records(
        false_positives, DEFAULT_RESULTS_DIR / "false_positives.jsonl"
    )
    fn_size, fn_sha = export_jsonl_records(
        false_negatives, DEFAULT_RESULTS_DIR / "false_negatives.jsonl"
    )
    corr_size, corr_sha = export_jsonl_records(
        correct_sample, DEFAULT_RESULTS_DIR / "correct_predictions_sample.jsonl"
    )

    logger.info(
        "Exported error artifacts -> FP: %d, FN: %d, Correct Sample: %d, Full Predictions: %d",
        len(false_positives),
        len(false_negatives),
        len(correct_sample),
        len(prediction_records),
    )

    # ------------------------------------------------------------------
    # 6. Write Phase 5.2D Evaluation Manifest
    # ------------------------------------------------------------------
    manifest = {
        "phase": "5.2D",
        "title": "BioNLI-BiomedBERT Comprehensive Offline Evaluation & Error Analysis",
        "timestamp": datetime.now(UTC).isoformat(),
        "scientific_limitation_notice": (
            "Development-set evaluation after model selection. The dev_balanced split (12,806 examples) "
            "was used for checkpoint selection and early stopping in Phase 5.2C. These metrics do not "
            "represent independent held-out test-set generalization. Public test.csv remains excluded."
        ),
        "calibration_status": CALIBRATION_STATUS,
        "checkpoint_audit": ckpt_audit,
        "dataset_provenance": {
            "prepared_jsonl_path": str(DEFAULT_DEV_JSONL.as_posix()),
            "prepared_jsonl_sha256": actual_dev_sha,
            "raw_csv_path": str(DEFAULT_DEV_CSV.as_posix()),
            "evaluation_split": "dev_balanced (post-selection)",
            "record_count": len(dev_ds),
            "consistent_1_count": pos_count,
            "inconsistent_0_count": neg_count,
            "public_test_csv_excluded": True,
            "metadata_excluded_from_model_inputs": ["ori_conclusion", "label_cat", "pmid"],
        },
        "gpu_and_performance_audit": {
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "device_used": str(device),
            "fp16_autocast": use_fp16,
            "inference_batch_size": args.batch_size,
            "total_inference_duration_seconds": round(infer_duration, 3),
            "average_latency_ms_per_example": round((infer_duration / len(dev_ds)) * 1000.0, 4),
            "peak_pytorch_allocated_mb": max_alloc_mb,
            "peak_pytorch_reserved_mb": max_reserved_mb,
            "nvidia_smi": smi_info,
        },
        "biomedbert_metrics": biomedbert_metrics,
        "reconciliation_with_phase5_2c": reconciliation,
        "majority_baseline_metrics": majority_metrics,
        "heuristic_verifier_comparison": heuristic_metrics,
        "perturbation_subgroups": subgroup_metrics,
        "statistical_uncertainty": bootstrap_ci,
        "truncation_error_analysis": truncation_error_analysis,
        "exported_artifacts": {
            "prediction_results.jsonl": {
                "path": str((DEFAULT_RESULTS_DIR / "prediction_results.jsonl").as_posix()),
                "records": len(prediction_records),
                "size_bytes": pred_size,
                "sha256": pred_sha,
            },
            "false_positives.jsonl": {
                "path": str((DEFAULT_RESULTS_DIR / "false_positives.jsonl").as_posix()),
                "records": len(false_positives),
                "size_bytes": fp_size,
                "sha256": fp_sha,
            },
            "false_negatives.jsonl": {
                "path": str((DEFAULT_RESULTS_DIR / "false_negatives.jsonl").as_posix()),
                "records": len(false_negatives),
                "size_bytes": fn_size,
                "sha256": fn_sha,
            },
            "correct_predictions_sample.jsonl": {
                "path": str((DEFAULT_RESULTS_DIR / "correct_predictions_sample.jsonl").as_posix()),
                "records": len(correct_sample),
                "size_bytes": corr_size,
                "sha256": corr_sha,
            },
        },
    }

    DEFAULT_EVAL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_EVAL_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Evaluation manifest written to %s", DEFAULT_EVAL_MANIFEST)


if __name__ == "__main__":
    main()
