"""Unit and fail-closed safety tests for Phase 5.5 Calibration Infrastructure & Readiness.

Every calibration fitting and metric fixture in this test module is explicitly marked
`synthetic_fixture=True` and isolated inside temporary test directories; synthetic data
must never enter real readiness reports or production storage.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.calibration import (
    CalibrationConfig,
    CalibrationStatus,
    LabelMappingContract,
    TemperatureScaler,
    default_task_config,
    evaluate_calibration_metrics,
    evaluate_calibration_readiness,
    inspect_calibration_artifact_status,
    serialize_calibration_artifact,
    validate_calibration_dataset,
)
from app.verification.medical_verifier import MedicalVerifier

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PHASE5_5_REAL_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_5_calibration"
MED_SHA = "865233d4f74e5039c91b07e17d685384671c11b031d1174a03b1a184791b384f"
BIO_SHA = "4a9fdcc81e70428e3919f9d25c2b19f27246cea1418b717658214a28dab67bd4"


def _synthetic_record(
    idx: int,
    *,
    task_name: str = "biomedical_nli",
    partition: str = "calibration_fit",
    source_group_id: str | None = None,
    gold_label: str | None = None,
    pool_provenance: str = "independent_rag_corpus",
    adjudication_status: str = "human_adjudicated",
    independent_annotation_status: str = "completed_dual_independent",
    gold_label_source: str = "human_expert_adjudicated",
    synthetic_fixture: bool = False,
    probs: list[float] | None = None,
    logits: list[float] | None = None,
    checkpoint_sha: str | None = None,
    duplicate_audit_passed: bool = True,
    overlap_audit_passed: bool = True,
) -> dict:
    is_med = task_name == "medical_nli"
    return {
        "sample_id": f"samp_{idx}",
        "pair_id": f"pair_{idx}",
        "claim_id": f"claim_{idx}",
        "evidence_id": f"ev_{idx}",
        "source_group_id": source_group_id or f"pmid_{idx}",
        "task_name": task_name,
        "model_backend": "modernbert_mednli" if is_med else "bionli_biomedbert",
        "model_id": "ygivenx/modernbert-base-mednli" if is_med else "BioNLI-BiomedBERT",
        "checkpoint_sha256": checkpoint_sha or (MED_SHA if is_med else BIO_SHA),
        "raw_logits": logits if logits is not None else ([2.0, 0.2, -1.0] if is_med else [-1.2, 1.8]),
        "predicted_probabilities": probs if probs is not None else ([0.75, 0.20, 0.05] if is_med else [0.15, 0.85]),
        "gold_label": gold_label if gold_label is not None else ("entailment" if is_med else "CONSISTENT"),
        "gold_label_schema_version": "1.0.0",
        "gold_label_source": gold_label_source,
        "label_mapping_contract_id": None,
        "independent_annotation_status": independent_annotation_status,
        "adjudication_status": adjudication_status,
        "pool_provenance": pool_provenance,
        "partition": partition,
        "duplicate_audit_passed": duplicate_audit_passed,
        "overlap_audit_passed": overlap_audit_passed,
        "synthetic_fixture": synthetic_fixture,
    }


def test_binary_and_multiclass_validation_contracts() -> None:
    """Valid binary and multiclass calibration records validate cleanly under separate tasks."""
    bio_rows = [
        _synthetic_record(1, task_name="biomedical_nli", partition="calibration_fit", gold_label="INCONSISTENT"),
        _synthetic_record(2, task_name="biomedical_nli", partition="calibration_eval", gold_label="CONSISTENT"),
    ]
    res_bio = validate_calibration_dataset(bio_rows, task_name="biomedical_nli", expected_checkpoint_sha256=BIO_SHA)
    assert res_bio["eligible_count"] == 2
    assert res_bio["quarantined_count"] == 0

    med_rows = [
        _synthetic_record(10, task_name="medical_nli", partition="calibration_fit", gold_label="entailment"),
        _synthetic_record(11, task_name="medical_nli", partition="calibration_fit", gold_label="neutral"),
        _synthetic_record(12, task_name="medical_nli", partition="calibration_eval", gold_label="contradiction"),
    ]
    res_med = validate_calibration_dataset(med_rows, task_name="medical_nli", expected_checkpoint_sha256=MED_SHA)
    assert res_med["eligible_count"] == 3
    assert res_med["quarantined_count"] == 0


@pytest.mark.parametrize(
    "mutator,expected_bucket",
    [
        (lambda r: r.update({"predicted_probabilities": [0.4, 0.4]}), "missing_or_invalid_errors"),  # sum != 1.0
        (lambda r: r.update({"predicted_probabilities": [-0.1, 1.1]}), "missing_or_invalid_errors"),  # out of [0,1]
        (lambda r: r.update({"predicted_probabilities": [0.3, 0.3, 0.4]}), "missing_or_invalid_errors"),  # wrong length
        (lambda r: r.update({"raw_logits": None, "predicted_probabilities": None}), "missing_or_invalid_errors"),
        (lambda r: r.update({"gold_label": ""}), "missing_or_invalid_errors"),  # missing label
        (lambda r: r.update({"checkpoint_sha256": "deadbeef" * 8}), "missing_or_invalid_errors"),  # provenance mismatch
        (lambda r: r.update({"adjudication_status": "PENDING_ADJUDICATION"}), "unadjudicated_errors"),
        (lambda r: r.update({"independent_annotation_status": "pending"}), "unadjudicated_errors"),
        (lambda r: r.update({"gold_label": "INSUFFICIENT"}), "schema_incompatibilities"),  # no auto-coercion
        (lambda r: r.update({"gold_label": "neutral"}), "schema_incompatibilities"),  # fake neutral rejected
        (lambda r: r.update({"gold_label_source": "qwen3_4b_auto"}), "schema_incompatibilities"),
        (lambda r: r.update({"pool_provenance": "phase5_2d_dev_audit"}), "leakage_errors"),  # Pool B rejected
        (lambda r: r.update({"partition": "dev"}), "leakage_errors"),  # forbidden partition
        (lambda r: r.update({"duplicate_audit_passed": False}), "leakage_errors"),
    ],
)
def test_validation_quarantines_invalid_and_leaked_records(mutator, expected_bucket: str) -> None:
    """Invalid probabilities, missing provenance, unadjudicated rows, schema drift, and Pool B are quarantined."""
    rec = _synthetic_record(1, task_name="biomedical_nli")
    mutator(rec)
    res = validate_calibration_dataset([rec], task_name="biomedical_nli", expected_checkpoint_sha256=BIO_SHA)
    assert res["eligible_count"] == 0
    assert res["quarantined_count"] == 1
    assert len(res[expected_bucket]) >= 1


def test_duplicate_pair_and_pmid_leakage_and_cross_task_isolation() -> None:
    """Duplicate pairs, forbidden PMIDs, fit/eval PMID overlaps, and cross-task mixing are blocked."""
    # Duplicate pair_id
    dup_rows = [
        _synthetic_record(1, source_group_id="p10"),
        {**_synthetic_record(2, source_group_id="p20"), "pair_id": "pair_1"},
    ]
    res_dup = validate_calibration_dataset(dup_rows, task_name="biomedical_nli", expected_checkpoint_sha256=BIO_SHA)
    assert res_dup["eligible_count"] == 1
    assert len(res_dup["duplicate_errors"]) == 1

    # Forbidden BioNLI train/dev PMID leakage
    leak_rows = [_synthetic_record(3, source_group_id="12345678")]
    res_leak = validate_calibration_dataset(
        leak_rows,
        task_name="biomedical_nli",
        expected_checkpoint_sha256=BIO_SHA,
        forbidden_pmids={"12345678"},
    )
    assert len(res_leak["leakage_errors"]) == 1

    # Fit vs eval PMID overlap
    split_overlap = [
        _synthetic_record(4, partition="calibration_fit", source_group_id="shared_pmid"),
        _synthetic_record(5, partition="calibration_eval", source_group_id="shared_pmid"),
    ]
    res_split = validate_calibration_dataset(split_overlap, task_name="biomedical_nli", expected_checkpoint_sha256=BIO_SHA)
    assert res_split["eligible_count"] == 1
    assert len(res_split["leakage_errors"]) == 1

    # Cross-task isolation (medical record injected into biomedical validator)
    cross_task = [_synthetic_record(6, task_name="medical_nli", gold_label="entailment")]
    res_cross = validate_calibration_dataset(cross_task, task_name="biomedical_nli", expected_checkpoint_sha256=BIO_SHA)
    assert res_cross["quarantined_count"] == 1
    assert len(res_cross["schema_incompatibilities"]) >= 1


def test_synthetic_fixtures_blocked_from_real_readiness_and_reviewed_mapping_contract() -> None:
    """Synthetic fixtures must always be blocked from real readiness; mapping requires reviewed contract."""
    syn_row = _synthetic_record(1, synthetic_fixture=True)
    readiness = evaluate_calibration_readiness(
        "biomedical_nli",
        [syn_row],
        default_task_config("biomedical_nli", BIO_SHA),
    )
    assert readiness["readiness_status"] == CalibrationStatus.BLOCKED_NO_GOLD_LABELS.value
    assert readiness["calibration_ready"] is False
    assert readiness["calibrated"] is False

    # Approved LabelMappingContract maps CONSISTENT/INCONSISTENT cleanly while still rejecting INSUFFICIENT
    contract = LabelMappingContract(
        contract_id="c1",
        contract_version="1.0.0",
        target_task="biomedical_nli",
        reviewed_and_approved=True,
        mapping={"CONSISTENT": "CONSISTENT", "INCONSISTENT": "INCONSISTENT", "INSUFFICIENT": None},
    )
    res_contract = validate_calibration_dataset(
        [
            _synthetic_record(1, gold_label="CONSISTENT"),
            _synthetic_record(2, gold_label="INSUFFICIENT"),
        ],
        task_name="biomedical_nli",
        expected_checkpoint_sha256=BIO_SHA,
        mapping_contract=contract,
    )
    assert res_contract["eligible_count"] == 1
    assert res_contract["quarantined_count"] == 1


def test_temperature_scaling_metrics_and_artifact_integrity_synthetic_only(tmp_path: Path) -> None:
    """Verify binary & multiclass TemperatureScaler, NLL/Brier/ECE, and fail-closed artifact loader."""
    # Overconfident synthetic binary logits (for unit testing algorithm only)
    fit_logits = [[3.5, -3.5], [-3.5, 3.5], [2.5, -2.5], [2.0, -2.0], [-2.5, 2.5], [1.8, -1.8]]
    fit_labels = [0, 1, 0, 1, 1, 0]  # includes miscalibration so optimal T softens logits

    scaler = TemperatureScaler("biomedical_nli")
    fit_summary = scaler.fit(fit_logits, fit_labels)
    assert fit_summary["converged"] is True
    assert fit_summary["temperature"] > 1.0
    assert fit_summary["nll_after"] <= fit_summary["nll_before"]

    before = evaluate_calibration_metrics(fit_logits, fit_labels, ("INCONSISTENT", "CONSISTENT"), temperature=1.0, num_bins=5)
    after = evaluate_calibration_metrics(fit_logits, fit_labels, ("INCONSISTENT", "CONSISTENT"), temperature=scaler.temperature, num_bins=5)
    assert after["nll"] <= before["nll"]
    assert "CONSISTENT" in after["per_class_diagnostics"]
    assert len(after["reliability_bins"]) == 5

    # Multiclass temperature scaling check
    med_scaler = TemperatureScaler("medical_nli")
    med_fit = med_scaler.fit(
        [[3.0, -1.0, -2.0], [-1.0, 3.0, -2.0], [-2.0, -1.0, 3.0], [1.5, 1.0, -2.0]],
        [0, 1, 2, 1],
    )
    assert med_fit["converged"] is True
    probs = med_scaler.transform_logits([2.0, 0.5, -1.0])
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-6

    # Missing calibration artifact -> fail-closed
    missing_status = inspect_calibration_artifact_status(
        tmp_path / "missing.json",
        expected_task="biomedical_nli",
        expected_checkpoint_sha256=BIO_SHA,
    )
    assert missing_status["calibrated"] is False
    assert missing_status["calibration_status"] == "not_calibrated"
    assert missing_status["confidence"] is None

    # Synthetic artifact serialized for test must STILL be rejected by runtime loader!
    cfg = CalibrationConfig(
        task_name="biomedical_nli",
        model_backend="bionli_biomedbert",
        model_id="BioNLI-BiomedBERT",
        checkpoint_sha256=BIO_SHA,
        namespace="biomedical_bionli_biomedbert",
        allow_synthetic_fit=True,
    )
    syn_artifact = serialize_calibration_artifact(
        tmp_path / "syn_cal.json",
        config=cfg,
        temperature=scaler.temperature,
        fit_summary=fit_summary,
        eval_comparison={"before": before["ece"], "after": after["ece"]},
        synthetic_fixture=True,
    )
    syn_status = inspect_calibration_artifact_status(syn_artifact, expected_task="biomedical_nli", expected_checkpoint_sha256=BIO_SHA)
    assert syn_status["calibrated"] is False
    assert syn_status["artifact_state"] == "calibration_artifact_invalid"

    # Tampered SHA-256 artifact -> rejected
    prod_artifact = serialize_calibration_artifact(
        tmp_path / "prod_sim_cal.json",
        config=cfg,
        temperature=scaler.temperature,
        fit_summary=fit_summary,
        eval_comparison={"before": before["ece"], "after": after["ece"]},
        synthetic_fixture=False,
    )
    tampered = json.loads(prod_artifact.read_text(encoding="utf-8"))
    tampered["temperature"] = 0.1
    (tmp_path / "tampered_cal.json").write_text(json.dumps(tampered), encoding="utf-8")
    tampered_status = inspect_calibration_artifact_status(
        tmp_path / "tampered_cal.json",
        expected_task="biomedical_nli",
        expected_checkpoint_sha256=BIO_SHA,
    )
    assert tampered_status["calibrated"] is False
    assert tampered_status["artifact_state"] == "calibration_artifact_invalid"


def test_real_workspace_calibration_not_ready_and_existing_verifiers_unchanged() -> None:
    """Real Phase 5.5 reports must reflect CALIBRATION_NOT_READY and verifiers remain uncalibrated with no silent fallback."""
    readiness = json.loads((PHASE5_5_REAL_DIR / "phase5_5_calibration_readiness_report.json").read_text(encoding="utf-8"))
    assert readiness["phase5_5_implementation_status"] == "COMPLETED"
    assert readiness["calibration_status"] == "not_calibrated"
    assert readiness["calibrated"] is False
    assert readiness["confidence"] is None
    assert readiness["calibration_readiness"] == "CALIBRATION_NOT_READY"
    assert readiness["real_calibration_performed"] is False
    assert readiness["medical_nli_readiness"]["readiness_status"] == "BLOCKED_NO_GOLD_LABELS"
    assert readiness["biomedical_nli_readiness"]["readiness_status"] == "BLOCKED_NO_GOLD_LABELS"

    manifest = json.loads((PHASE5_5_REAL_DIR / "phase5_5_artifact_manifest.json").read_text(encoding="utf-8"))
    assert manifest["production_calibration_artifacts_created"] == 0

    # Existing verifiers keep uncalibrated behavior & strict no silent fallback
    med_v = MedicalVerifier(backend="heuristic")
    med_out = med_v.verify_claim("Patient has fever.", "Patient has fever.", "[S1]")
    assert med_out.calibrated is False
    assert med_out.calibration_status == "not_calibrated"
    assert med_out.confidence is None

    bio_v = BiomedicalVerifier(backend="heuristic")
    bio_out = bio_v.verify_claim("USP7 inhibits MDM2.", "USP7 inhibits MDM2.", "[S1]")
    assert bio_out.calibrated is False
    assert bio_out.calibration_status == "not_calibrated"
    assert bio_out.confidence is None
