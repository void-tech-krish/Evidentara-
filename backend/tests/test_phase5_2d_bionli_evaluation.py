"""Unit and regression tests for Phase 5.2D BioNLI evaluation, heuristic comparison, and error analysis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.schemas import CanonicalNLIOutput
from app.verification.training.bionli_evaluator import (
    CALIBRATION_STATUS,
    compute_binary_classification_metrics,
    compute_majority_baseline_metrics,
    compute_perturbation_subgroups,
    evaluate_heuristic_verifier,
    export_jsonl_records,
    grouped_bootstrap_ci,
    verify_checkpoint_integrity,
)

CHECKPOINT_DIR = Path("backend/storage/models/biomedical/bionli/biomedbert-bionli")
TRAIN_MANIFEST = Path("backend/research/dataset_reports/bionli_phase5_2c_training_manifest.json")
EVAL_MANIFEST = Path("backend/research/dataset_reports/bionli_phase5_2d_evaluation_manifest.json")
EVAL_REPORT = Path("backend/research/documentation/phase5_2d_bionli_evaluation_report.md")
RESULTS_DIR = Path("backend/research/experiments/results/phase5_2d")


# ---------------------------------------------------------------------------
# 1. Checkpoint Audit & Label Mapping
# ---------------------------------------------------------------------------


def test_verify_checkpoint_integrity_real_checkpoint() -> None:
    """Saved BioNLI-BiomedBERT checkpoint passes SHA-256 and label-config audit."""
    if not CHECKPOINT_DIR.is_dir():
        pytest.skip("Saved checkpoint directory not available")

    audit = verify_checkpoint_integrity(CHECKPOINT_DIR, TRAIN_MANIFEST)
    assert audit["integrity_status"] == "verified"
    assert audit["config"]["num_labels"] == 2
    assert audit["config"]["id2label"] == {"0": "INCONSISTENT", "1": "CONSISTENT"}
    assert audit["config"]["label2id"] == {"INCONSISTENT": 0, "CONSISTENT": 1}
    assert audit["files"]["model.safetensors"]["verified"] is True


def test_verify_checkpoint_integrity_detects_corruption(tmp_path: Path) -> None:
    """Corrupted checkpoint checksum raises ValueError."""
    bad_ckpt = tmp_path / "ckpt"
    bad_ckpt.mkdir()
    for fname in [
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
        "training_meta.json",
    ]:
        (bad_ckpt / fname).write_text("{}", encoding="utf-8")

    (bad_ckpt / "checksums.json").write_text(
        json.dumps({"model.safetensors": "0" * 64}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint_integrity(bad_ckpt)


# ---------------------------------------------------------------------------
# 2. Confusion Matrix Orientation & Primary Metrics
# ---------------------------------------------------------------------------


def test_confusion_matrix_orientation_and_macro_f1() -> None:
    """Confusion matrix follows [[TN, FP], [FN, TP]] with CONSISTENT=1 as positive class."""
    # Ground truth: three 0s, two 1s
    # Preds:        two 0s + one FP (pred=1 on true=0), one FN (pred=0 on true=1) + one TP
    y_true = [0, 0, 0, 1, 1]
    y_pred = [0, 0, 1, 0, 1]
    y_prob = [0.1, 0.2, 0.8, 0.3, 0.9]

    metrics = compute_binary_classification_metrics(y_true, y_pred, y_prob, dev_loss=0.45)
    cm = metrics["confusion_matrix"]
    assert cm["tn"] == 2
    assert cm["fp"] == 1
    assert cm["fn"] == 1
    assert cm["tp"] == 1
    assert cm["matrix"] == [[2, 1], [1, 1]]

    # Class 0: P=2/3, R=2/3, F1=2/3; Class 1: P=1/2, R=1/2, F1=1/2 -> Macro-F1 = 0.5833
    assert metrics["per_class"]["inconsistent_0"]["f1"] == pytest.approx(0.6667, abs=1e-4)
    assert metrics["per_class"]["consistent_1"]["f1"] == pytest.approx(0.5, abs=1e-4)
    assert metrics["macro_f1"] == pytest.approx(0.5833, abs=1e-4)
    assert metrics["balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2) / 2, abs=1e-4)
    assert metrics["calibration_status"] == "not_calibrated"
    assert metrics["dev_loss"] == 0.45


def test_majority_baseline_metrics() -> None:
    """Majority baseline always predicts INCONSISTENT=0."""
    y_true = [0, 0, 0, 0, 1]
    res = compute_majority_baseline_metrics(y_true)

    assert res["accuracy"] == pytest.approx(0.8, abs=1e-4)
    assert res["balanced_accuracy"] == pytest.approx(0.5, abs=1e-4)
    assert res["mcc"] == 0.0
    assert res["confusion_matrix"]["matrix"] == [[4, 0], [1, 0]]
    assert res["per_class"]["consistent_1"]["recall"] == 0.0


# ---------------------------------------------------------------------------
# 3. Heuristic Abstention Handling & Identical Inputs
# ---------------------------------------------------------------------------


def test_heuristic_verifier_abstention_handling() -> None:
    """Neutral and non-evaluated outputs are counted as abstentions, never forced into binary classes."""

    class StubVerifier(BiomedicalVerifier):
        def verify_biomedical_claim(
            self,
            claim: str,
            evidence: str,
            source_id: str = "[S1]",
        ) -> CanonicalNLIOutput:
            if "entail" in claim:
                return CanonicalNLIOutput(
                    source_id=source_id,
                    domain="biomedical",
                    label="entailment",
                    raw_score=3.5,
                    model_name="stub",
                    status="evaluated",
                )
            if "contra" in claim:
                return CanonicalNLIOutput(
                    source_id=source_id,
                    domain="biomedical",
                    label="contradiction",
                    raw_score=-4.0,
                    model_name="stub",
                    status="evaluated",
                )
            return CanonicalNLIOutput(
                source_id=source_id,
                domain="biomedical",
                label="neutral",
                raw_score=0.0,
                model_name="stub",
                status="evaluated",
                details={"bionli_task": "inconsistent"},
            )

    pairs = [
        {
            "example_id": "e1",
            "premise": "p1",
            "hypothesis": "entail claim",
            "label": 1,
            "perturbation_category": "pos",
        },
        {
            "example_id": "e2",
            "premise": "p2",
            "hypothesis": "contra claim",
            "label": 0,
            "perturbation_category": "posToNeg",
        },
        {
            "example_id": "e3",
            "premise": "p3",
            "hypothesis": "ambiguous claim",
            "label": 0,
            "perturbation_category": "SEN",
        },
        {
            "example_id": "e4",
            "premise": "p4",
            "hypothesis": "ambiguous pos",
            "label": 1,
            "perturbation_category": "pos",
        },
    ]

    res = evaluate_heuristic_verifier(StubVerifier(), pairs)
    assert res["total_examples"] == 4
    assert res["evaluated_predictions"] == 2
    assert res["abstentions"] == 2
    assert res["coverage"] == pytest.approx(0.5, abs=1e-4)
    assert res["covered_metrics"]["selective_accuracy"] == pytest.approx(1.0, abs=1e-4)
    assert res["abstention_by_true_label"] == {"inconsistent_0": 1, "consistent_1": 1}
    assert res["calibration_status"] == CALIBRATION_STATUS


# ---------------------------------------------------------------------------
# 4. Perturbation Subgroups, Grouped Bootstrap & Export
# ---------------------------------------------------------------------------


def test_perturbation_subgroups_support_and_small_sample_flag() -> None:
    """Subgroup helper preserves exact support counts and flags N < 100 as exploratory."""
    records = [
        {"perturbation_category": "pos", "true_label": 1, "predicted_label": 1},
        {"perturbation_category": "pos", "true_label": 1, "predicted_label": 0},
        {"perturbation_category": "SRE", "true_label": 0, "predicted_label": 0},
    ]
    subgroups = compute_perturbation_subgroups(records, small_sample_threshold=3)

    assert subgroups["pos"]["support"] == 2
    assert subgroups["pos"]["correct"] == 1
    assert subgroups["pos"]["incorrect"] == 1
    assert subgroups["pos"]["exploratory_small_sample"] is True
    assert subgroups["pos"]["precision"] == 1.0
    assert subgroups["SRE"]["support"] == 1
    assert subgroups["SRE"]["precision"] is None


def test_grouped_bootstrap_ci_reproducibility() -> None:
    """PMID-grouped bootstrap produces deterministic 95% CIs across PMID clusters."""
    records = []
    for pmid in range(1, 21):
        records.append({"pmid": pmid, "true_label": 1, "predicted_label": 1 if pmid % 5 != 0 else 0})
        records.append({"pmid": pmid, "true_label": 0, "predicted_label": 0 if pmid % 4 != 0 else 1})

    ci_a = grouped_bootstrap_ci(records, n_bootstrap=50, seed=42)
    ci_b = grouped_bootstrap_ci(records, n_bootstrap=50, seed=42)

    assert ci_a == ci_b
    assert ci_a["unique_pmids"] == 20
    assert ci_a["macro_f1"]["ci_lower"] <= ci_a["macro_f1"]["mean"] <= ci_a["macro_f1"]["ci_upper"]
    assert (
        ci_a["balanced_accuracy"]["ci_lower"]
        <= ci_a["balanced_accuracy"]["mean"]
        <= ci_a["balanced_accuracy"]["ci_upper"]
    )


def test_export_jsonl_records_checksum(tmp_path: Path) -> None:
    """Exported JSONL returns exact file size and SHA-256 checksum."""
    out = tmp_path / "preds.jsonl"
    size, digest = export_jsonl_records(
        [{"example_id": "ex1", "calibration_status": CALIBRATION_STATUS}],
        out,
    )
    assert size == out.stat().st_size
    assert digest == hashlib.sha256(out.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 5. Phase 5.2D Artifact & Manifest Verification
# ---------------------------------------------------------------------------


def test_phase5_2d_manifest_and_exported_artifacts() -> None:
    """Phase 5.2D evaluation manifest, report, and exported JSONL files exist and reconcile."""
    assert EVAL_MANIFEST.is_file(), f"Missing {EVAL_MANIFEST}"
    assert EVAL_REPORT.is_file(), f"Missing {EVAL_REPORT}"

    manifest = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["phase"] == "5.2D"
    assert manifest["calibration_status"] == "not_calibrated"
    assert manifest["dataset_provenance"]["public_test_csv_excluded"] is True
    assert manifest["dataset_provenance"]["record_count"] == 12806

    reconcile = manifest["reconciliation_with_phase5_2c"]
    assert reconcile["exact_confusion_matrix_match"] is True
    assert manifest["biomedbert_metrics"]["confusion_matrix"]["matrix"] == [[8617, 1369], [257, 2563]]
    assert manifest["biomedbert_metrics"]["macro_f1"] == 0.8365
    assert manifest["biomedbert_metrics"]["balanced_accuracy"] == 0.8859

    # Verify exported JSONL checksums and line counts
    for key, expected_count in [
        ("prediction_results.jsonl", 12806),
        ("false_positives.jsonl", 1369),
        ("false_negatives.jsonl", 257),
    ]:
        info = manifest["exported_artifacts"][key]
        fpath = Path(info["path"])
        assert fpath.is_file(), f"Missing {fpath}"
        assert info["records"] == expected_count
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == info["sha256"]

    report_text = EVAL_REPORT.read_text(encoding="utf-8")
    assert "development-set results from a split already used for model selection" in report_text
    assert "calibration_status = not_calibrated" in report_text
