"""Step 6 NLI Evaluation: Disjoint Held-Out BioNLI Benchmark & Baselines.

Evaluates:
1. Majority-Class Baseline (always predict most frequent held-out class: INCONSISTENT)
2. Rule-Based Heuristic Baseline (BiomedicalVerifier(backend="heuristic"))
3. Trained BioNLI-BiomedBERT (BioNLIModel, CPU, deterministic batching)

All metrics are computed on the strictly train/dev-disjoint held-out split:
  benchmark_v1/bionli_heldout_disjoint_test_v1.jsonl (N=4,918 across 1,000 unseen PMIDs).

ModernBERT-MedNLI held-out official test (PhysioNet mli_test_v1.jsonl) remains
explicitly labeled NOT EVALUATED because credentialed raw files are absent locally.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.evaluation.verification_metrics import VerificationMetrics  # noqa: E402
from app.verification.biomedical_verifier import BiomedicalVerifier  # noqa: E402
from app.verification.models.biomedical_nli_model import BioNLIModel  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
BENCH_DIR = EXP_DIR / "benchmark_v1"
BIONLI_OFFICIAL_DIR = (
    BACKEND_ROOT / "data" / "raw" / "verification" / "biomedical" / "bionli" / "official_data" / "balanced"
)
LABELS = ["INCONSISTENT", "CONSISTENT"]
ENTITY_TAG_RE = re.compile(r"</?(?:el|le|re|er)>")


def _load_split_pmids(csv_path: Path) -> set[str]:
    pmids: set[str] = set()
    with csv_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            pmid = str(row.get("pmid", "")).strip()
            if pmid:
                pmids.add(pmid)
    return pmids


def _roc_auc_binary(y_true_bin: np.ndarray, y_scores: np.ndarray) -> float | None:
    """Compute exact ROC-AUC via Mann-Whitney rank statistic without extra deps."""
    n_pos = int(np.sum(y_true_bin == 1))
    n_neg = int(np.sum(y_true_bin == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_scores, kind="mergesort")
    sorted_scores = y_scores[order]
    sorted_labels = y_true_bin[order]

    # Average ties cleanly
    ranks = np.empty_like(sorted_scores, dtype=float)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    rank_sum_pos = float(np.sum(ranks[sorted_labels == 1]))
    auc = (rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)
    return round(float(auc), 4)


def _compute_metrics_bundle(
    y_true: list[str],
    y_pred: list[str],
    y_prob_pos: list[float] | None = None,
) -> dict[str, Any]:
    """Compute VerificationMetrics plus balanced accuracy and ROC-AUC."""
    vm = VerificationMetrics.compute_classification_metrics(y_true, y_pred, labels=LABELS)
    # Build binary indicators where CONSISTENT = 1
    yt_bin = np.array([1 if y == "CONSISTENT" else 0 for y in y_true], dtype=int)
    yp_bin = np.array([1 if y == "CONSISTENT" else 0 for y in y_pred], dtype=int)

    tp = int(np.sum((yt_bin == 1) & (yp_bin == 1)))
    tn = int(np.sum((yt_bin == 0) & (yp_bin == 0)))
    fp = int(np.sum((yt_bin == 0) & (yp_bin == 1)))
    fn = int(np.sum((yt_bin == 1) & (yp_bin == 0)))

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc = round(0.5 * (tpr + tnr), 4)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = round(((tp * tn) - (fp * fn)) / denom, 4) if denom > 0 else 0.0
    roc_auc = _roc_auc_binary(yt_bin, np.array(y_prob_pos, dtype=float)) if y_prob_pos is not None else None

    return {
        "n": len(y_true),
        "accuracy": round(float(vm["accuracy"]), 4),
        "balanced_accuracy": bal_acc,
        "macro_precision": round(float(vm["macro_precision"]), 4),
        "macro_recall": round(float(vm["macro_recall"]), 4),
        "macro_f1": round(float(vm["macro_f1"]), 4),
        "mcc": mcc,
        "roc_auc": roc_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_class": {
            lbl: {k: round(float(v), 4) if isinstance(v, float) else v for k, v in vals.items()}
            for lbl, vals in vm.get("per_class", {}).items()
        },
    }


def _pmid_bootstrap_ci(
    pmids: list[str],
    y_true: list[str],
    y_pred: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute PMID-clustered bootstrap 95% CIs for macro_f1, accuracy, and balanced_accuracy."""
    rng = np.random.default_rng(seed)
    by_pmid: dict[str, list[int]] = defaultdict(list)
    for idx, pmid in enumerate(pmids):
        by_pmid[pmid].append(idx)

    unique_pmids = sorted(by_pmid.keys())
    pmid_arrays = [np.array(by_pmid[p], dtype=int) for p in unique_pmids]
    yt_arr = np.array([1 if y == "CONSISTENT" else 0 for y in y_true], dtype=int)
    yp_arr = np.array([1 if y == "CONSISTENT" else 0 for y in y_pred], dtype=int)

    accs: list[float] = []
    f1s: list[float] = []
    bals: list[float] = []

    n_clusters = len(pmid_arrays)
    for _ in range(n_boot):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([pmid_arrays[i] for i in sampled])
        yt = yt_arr[idx]
        yp = yp_arr[idx]

        tp = int(np.sum((yt == 1) & (yp == 1)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))

        acc = (tp + tn) / len(yt)
        f1_pos = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1_neg = (2 * tn) / (2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
        macro_f1 = 0.5 * (f1_pos + f1_neg)
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        bal = 0.5 * (tpr + tnr)

        accs.append(acc)
        f1s.append(macro_f1)
        bals.append(bal)

    def _ci(vals: list[float]) -> dict[str, float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"mean": round(float(np.mean(vals)), 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)}

    return {
        "n_clusters_pmids": n_clusters,
        "n_bootstrap": n_boot,
        "seed": seed,
        "accuracy": _ci(accs),
        "macro_f1": _ci(f1s),
        "balanced_accuracy": _ci(bals),
    }


def _run_length_sorted_bionli(model: BioNLIModel, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[dict[str, Any]]:
    """Run deterministic BioNLI inference sorted by char length for faster CPU batching."""
    indexed = sorted(
        enumerate(pairs),
        key=lambda item: len(item[1][0]) + len(item[1][1]),
    )
    out: list[dict[str, Any] | None] = [None] * len(pairs)
    t0 = time.perf_counter()
    done = 0
    for start in range(0, len(indexed), batch_size * 8):
        chunk_items = indexed[start : start + batch_size * 8]
        chunk_pairs = [item[1] for item in chunk_items]
        preds = model.predict_batch(chunk_pairs)
        for (orig_idx, _), pred in zip(chunk_items, preds, strict=True):
            out[orig_idx] = pred
        done += len(chunk_items)
        elapsed = time.perf_counter() - t0
        rate = done / elapsed if elapsed > 0 else 0.0
        print(f"BioNLI held-out progress: {done}/{len(pairs)} ({elapsed:.1f}s, {rate:.2f} pairs/s)", flush=True)

    return [item for item in out if item is not None]


def main() -> None:
    heldout_path = BENCH_DIR / "bionli_heldout_disjoint_test_v1.jsonl"
    rows = [json.loads(line) for line in heldout_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    train_pmids = _load_split_pmids(BIONLI_OFFICIAL_DIR / "train_balanced.csv")
    dev_pmids = _load_split_pmids(BIONLI_OFFICIAL_DIR / "dev_balanced.csv")
    test_pmids = {str(r["pmid"]) for r in rows}

    assert len(test_pmids & train_pmids) == 0, "Train PMID leakage detected!"
    assert len(test_pmids & dev_pmids) == 0, "Dev PMID leakage detected!"

    y_true = [str(r["label_name"]) for r in rows]
    pmids = [str(r["pmid"]) for r in rows]
    subgroups = [str(r.get("perturbation_category", "unknown")) for r in rows]

    # 1. Majority-Class Baseline
    majority_label = Counter(y_true).most_common(1)[0][0]
    maj_preds = [majority_label] * len(rows)
    maj_metrics = _compute_metrics_bundle(y_true, maj_preds, y_prob_pos=[0.0] * len(rows))
    maj_ci = _pmid_bootstrap_ci(pmids, y_true, maj_preds)

    # 2. Rule-Based Heuristic Baseline
    t_heur = time.perf_counter()
    heuristic = BiomedicalVerifier(backend="heuristic")
    heur_preds: list[str] = []
    heur_probs: list[float] = []
    for r in rows:
        clean_claim = ENTITY_TAG_RE.sub("", str(r["hypothesis"])).strip()
        clean_ev = ENTITY_TAG_RE.sub("", str(r["premise"])).strip()
        res = heuristic.verify_biomedical_claim(claim=clean_claim, evidence=clean_ev, source_id=str(r["pmid"]))
        # Canonical entailment -> CONSISTENT, contradiction/neutral -> INCONSISTENT
        if res.label == "entailment":
            heur_preds.append("CONSISTENT")
            heur_probs.append(float(res.probabilities.get("entailment", 1.0)))
        else:
            heur_preds.append("INCONSISTENT")
            heur_probs.append(float(res.probabilities.get("entailment", 0.0)))
    heur_elapsed = round(time.perf_counter() - t_heur, 2)
    heur_metrics = _compute_metrics_bundle(y_true, heur_preds, y_prob_pos=heur_probs)
    heur_ci = _pmid_bootstrap_ci(pmids, y_true, heur_preds)

    # 3. BioNLI-BiomedBERT (CPU)
    t_bionli = time.perf_counter()
    bionli_model = BioNLIModel(batch_size=32, device="cpu")
    pairs = [(str(r["premise"]), str(r["hypothesis"])) for r in rows]
    raw_preds = _run_length_sorted_bionli(bionli_model, pairs, batch_size=32)
    bionli_elapsed = round(time.perf_counter() - t_bionli, 2)

    bio_preds = [str(p["label"]) for p in raw_preds]
    bio_probs = [float(p["class_probabilities"]["consistent"]) for p in raw_preds]
    bio_metrics = _compute_metrics_bundle(y_true, bio_preds, y_prob_pos=bio_probs)
    bio_ci = _pmid_bootstrap_ci(pmids, y_true, bio_preds)

    # Subgroup accuracy breakdown
    by_sub: dict[str, list[int]] = defaultdict(list)
    for idx, sg in enumerate(subgroups):
        by_sub[sg].append(idx)

    subgroup_breakdown: dict[str, Any] = {}
    for sg, idxs in sorted(by_sub.items()):
        sg_true = [y_true[i] for i in idxs]
        sg_bio = [bio_preds[i] for i in idxs]
        sg_heur = [heur_preds[i] for i in idxs]
        bio_acc = sum(1 for a, b in zip(sg_true, sg_bio, strict=True) if a == b) / len(idxs)
        heur_acc = sum(1 for a, b in zip(sg_true, sg_heur, strict=True) if a == b) / len(idxs)
        subgroup_breakdown[sg] = {
            "count": len(idxs),
            "true_distribution": dict(Counter(sg_true)),
            "bionli_biomedbert_accuracy": round(bio_acc, 4),
            "heuristic_accuracy": round(heur_acc, 4),
        }

    # Include Step 4 diagnostic probes + explicit Medical MedNLI NOT EVALUATED block
    step4_path = EXP_DIR / "step4_verification_diagnostics.json"
    step4_diag = json.loads(step4_path.read_text(encoding="utf-8")) if step4_path.is_file() else {}

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "path": str(heldout_path.relative_to(REPO_ROOT)),
            "total_rows": len(rows),
            "unique_pmids": len(test_pmids),
            "train_pmid_overlap": 0,
            "dev_pmid_overlap": 0,
            "class_distribution": dict(Counter(y_true)),
        },
        "biomedical_nli_comparison": {
            "majority_class_baseline": {
                "majority_label": majority_label,
                "metrics": maj_metrics,
                "pmid_bootstrap_ci": maj_ci,
            },
            "rule_based_heuristic_baseline": {
                "backend": "heuristic",
                "runtime_seconds": heur_elapsed,
                "metrics": heur_metrics,
                "pmid_bootstrap_ci": heur_ci,
            },
            "bionli_biomedbert": {
                "backend": "bionli_biomedbert",
                "device": "cpu",
                "runtime_seconds": bionli_elapsed,
                "calibrated": False,
                "calibration_status": "not_calibrated",
                "metrics": bio_metrics,
                "pmid_bootstrap_ci": bio_ci,
            },
        },
        "biomedical_subgroup_breakdown": subgroup_breakdown,
        "medical_nli_heldout_status": {
            "status": "NOT EVALUATED",
            "reason": (
                "Official PhysioNet MedNLI held-out test split (mli_test_v1.jsonl) is access-restricted "
                "and absent locally; end-to-end clinical human verification has 0/400 annotations received."
            ),
            "curated_diagnostic_probe_summary": step4_diag.get("medical_nli_probes", {}).get("summary"),
        },
        "biomedical_diagnostic_probe_summary": step4_diag.get("biomedical_nli_probes", {}).get("summary"),
    }

    out_path = EXP_DIR / "nli_performance_comparison.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("BioNLI held-out metrics:", json.dumps(bio_metrics, indent=2))
    print("Heuristic held-out metrics:", json.dumps(heur_metrics, indent=2))
    print("Majority held-out metrics:", json.dumps(maj_metrics, indent=2))


if __name__ == "__main__":
    main()
