"""Phase 5.5 Calibration Readiness & Dataset Validation CLI.

Evaluates calibration dataset validity, provenance, label-space compatibility,
PMID/group leakage, and fail-closed readiness separately for:
- medical_nli (ModernBERT-MedNLI, 3-class)
- biomedical_nli (BioNLI-BiomedBERT, binary)

Never fits real calibration parameters or synthesizes research metrics.
Exits 2 when calibration readiness is blocked (unless --allow-blocked is passed).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.verification.calibration import (  # noqa: E402
    CALIBRATION_SCHEMA_VERSION,
    TASK_SPECS,
    CalibrationRecord,
    default_task_config,
    evaluate_calibration_readiness,
    inspect_calibration_artifact_status,
    validate_calibration_dataset,
)
from app.verification.human_annotation import load_annotation_records  # noqa: E402

DEFAULT_PHASE5_3_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_3_human_annotation"
DEFAULT_PHASE5_4_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_4_inter_annotator_agreement"
DEFAULT_OUT_DIR = BACKEND_ROOT / "research" / "experiments" / "phase5_5_calibration"


def _sha256_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _load_checkpoint_sha256s() -> dict[str, str]:
    med_manifest = BACKEND_ROOT / "storage" / "models" / "medical" / "modernbert-base-mednli" / "model_manifest.json"
    bio_checksums = BACKEND_ROOT / "storage" / "models" / "biomedical" / "bionli" / "biomedbert-bionli" / "checksums.json"

    med_sha = json.loads(med_manifest.read_text(encoding="utf-8"))["files"]["model.safetensors"]["sha256"]
    bio_sha = json.loads(bio_checksums.read_text(encoding="utf-8"))["model.safetensors"]
    return {"medical_nli": med_sha, "biomedical_nli": bio_sha}


def _collect_forbidden_bionli_pmids(phase5_3_dir: Path) -> tuple[set[str], dict[str, int]]:
    bionli_dir = BACKEND_ROOT / "data" / "raw" / "verification" / "biomedical" / "bionli" / "official_data" / "balanced"
    counts: dict[str, int] = {}
    forbidden: set[str] = set()

    for fname in ("train_balanced.csv", "dev_balanced.csv", "test.csv"):
        fpath = bionli_dir / fname
        if not fpath.is_file():
            counts[fname] = 0
            continue
        pmids: set[str] = set()
        with open(fpath, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pid = str(row.get("pmid", "") or "").strip()
                if pid:
                    pmids.add(pid)
        counts[fname] = len(pmids)
        forbidden |= pmids

    # Also record Pool B (phase5_2d_dev_audit) PMIDs from Phase 5.3 catalog
    catalog_path = phase5_3_dir / "eligible_pairs_catalog.jsonl"
    pool_b_pmids: set[str] = set()
    if catalog_path.is_file():
        for row in load_annotation_records(catalog_path):
            if row.get("corpus_pool") == "phase5_2d_dev_audit":
                pid = str(row.get("pmid", "") or "").strip()
                if pid:
                    pool_b_pmids.add(pid)
    counts["phase5_3_pool_b_pmids"] = len(pool_b_pmids)
    forbidden |= pool_b_pmids
    return forbidden, counts


def _write_import_template(out_path: Path, checkpoint_shas: dict[str, str]) -> None:
    """Write self-documenting JSONL import templates for both NLI tasks (marked non-gold placeholders)."""
    rows = [
        {
            "sample_id": "TEMPLATE_ONLY_MEDICAL_001",
            "pair_id": "TEMPLATE_PAIR_MED_001",
            "claim_id": "TEMPLATE_CLAIM_MED_001",
            "evidence_id": "TEMPLATE_EVIDENCE_MED_001",
            "source_group_id": "TEMPLATE_PMID_00000001",
            "task_name": "medical_nli",
            "model_backend": "modernbert_mednli",
            "model_id": TASK_SPECS["medical_nli"]["model_id"],
            "checkpoint_sha256": checkpoint_shas["medical_nli"],
            "raw_logits": None,
            "predicted_probabilities": None,
            "gold_label": "entailment",
            "gold_label_schema_version": CALIBRATION_SCHEMA_VERSION,
            "gold_label_source": "TEMPLATE_PLACEHOLDER_UNANNOTATED",
            "label_mapping_contract_id": None,
            "independent_annotation_status": "pending",
            "adjudication_status": "pending",
            "pool_provenance": "independent_medical_gold_required",
            "partition": "calibration_fit",
            "duplicate_audit_passed": False,
            "overlap_audit_passed": False,
            "synthetic_fixture": False,
        },
        {
            "sample_id": "TEMPLATE_ONLY_BIOMEDICAL_001",
            "pair_id": "TEMPLATE_PAIR_BIO_001",
            "claim_id": "TEMPLATE_CLAIM_BIO_001",
            "evidence_id": "TEMPLATE_EVIDENCE_BIO_001",
            "source_group_id": "TEMPLATE_PMID_00000002",
            "task_name": "biomedical_nli",
            "model_backend": "bionli_biomedbert",
            "model_id": TASK_SPECS["biomedical_nli"]["model_id"],
            "checkpoint_sha256": checkpoint_shas["biomedical_nli"],
            "raw_logits": None,
            "predicted_probabilities": None,
            "gold_label": "CONSISTENT",
            "gold_label_schema_version": CALIBRATION_SCHEMA_VERSION,
            "gold_label_source": "TEMPLATE_PLACEHOLDER_UNANNOTATED",
            "label_mapping_contract_id": "REQUIRED_VERSIONED_HUMAN_TO_BIONLI_CONTRACT",
            "independent_annotation_status": "pending",
            "adjudication_status": "pending",
            "pool_provenance": "independent_rag_corpus",
            "partition": "calibration_fit",
            "duplicate_audit_passed": False,
            "overlap_audit_passed": False,
            "synthetic_fixture": False,
        },
    ]
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def run_phase5_5_readiness(
    *,
    phase5_3_dir: Path = DEFAULT_PHASE5_3_DIR,
    phase5_4_dir: Path = DEFAULT_PHASE5_4_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    medical_records_path: Path | None = None,
    biomedical_records_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Phase 5.5 dataset validation and fail-closed readiness assessment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_shas = _load_checkpoint_sha256s()
    forbidden_bio_pmids, pmid_counts = _collect_forbidden_bionli_pmids(phase5_3_dir)

    p53_status_path = phase5_3_dir / "reviewer_collection" / "annotation_collection_status.json"
    p54_manifest_path = phase5_4_dir / "phase5_4_dataset_manifest.json"
    p53_status = json.loads(p53_status_path.read_text(encoding="utf-8")) if p53_status_path.is_file() else {}
    p54_manifest = json.loads(p54_manifest_path.read_text(encoding="utf-8")) if p54_manifest_path.is_file() else {}

    med_records = load_annotation_records(medical_records_path) if (medical_records_path and medical_records_path.is_file()) else []
    bio_records = load_annotation_records(biomedical_records_path) if (biomedical_records_path and biomedical_records_path.is_file()) else []

    med_cfg = default_task_config("medical_nli", checkpoint_shas["medical_nli"])
    bio_cfg = default_task_config("biomedical_nli", checkpoint_shas["biomedical_nli"])

    med_val = validate_calibration_dataset(
        med_records,
        task_name="medical_nli",
        expected_checkpoint_sha256=checkpoint_shas["medical_nli"],
        allow_synthetic=False,
    )
    bio_val = validate_calibration_dataset(
        bio_records,
        task_name="biomedical_nli",
        expected_checkpoint_sha256=checkpoint_shas["biomedical_nli"],
        forbidden_pmids=forbidden_bio_pmids,
        allow_synthetic=False,
    )

    med_readiness = evaluate_calibration_readiness(
        "medical_nli",
        med_records,
        med_cfg,
        phase5_3_status=None,  # Medical calibration uses independent Medical gold labels, not Phase 5.3 biomedical annotations
        phase5_4_manifest=None,
    )
    bio_readiness = evaluate_calibration_readiness(
        "biomedical_nli",
        bio_records,
        bio_cfg,
        forbidden_pmids=forbidden_bio_pmids,
        phase5_3_status=p53_status,
        phase5_4_manifest=p54_manifest,
    )

    # Verify no production calibration parameter artifact is present on disk
    med_artifact_path = BACKEND_ROOT / "storage" / "calibration" / "medical_modernbert_mednli" / "calibration_params.json"
    bio_artifact_path = BACKEND_ROOT / "storage" / "calibration" / "biomedical_bionli_biomedbert" / "calibration_params.json"
    med_runtime = inspect_calibration_artifact_status(
        med_artifact_path,
        expected_task="medical_nli",
        expected_checkpoint_sha256=checkpoint_shas["medical_nli"],
    )
    bio_runtime = inspect_calibration_artifact_status(
        bio_artifact_path,
        expected_task="biomedical_nli",
        expected_checkpoint_sha256=checkpoint_shas["biomedical_nli"],
    )

    schema_path = out_dir / "phase5_5_calibration_data_schema.json"
    schema_payload = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        **CalibrationRecord.model_json_schema(),
    }
    schema_path.write_text(json.dumps(schema_payload, indent=2) + "\n", encoding="utf-8")

    template_path = out_dir / "phase5_5_calibration_import_template.jsonl"
    _write_import_template(template_path, checkpoint_shas)

    dataset_val_report = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "real_calibration_performed": False,
        "calibration_status": "not_calibrated",
        "calibrated": False,
        "confidence": None,
        "forbidden_pmid_audit": pmid_counts,
        "medical_nli_validation": {k: v for k, v in med_val.items() if k != "eligible_records"},
        "biomedical_nli_validation": {k: v for k, v in bio_val.items() if k != "eligible_records"},
        "runtime_artifact_status": {
            "medical_nli": med_runtime,
            "biomedical_nli": bio_runtime,
        },
    }
    val_report_path = out_dir / "phase5_5_dataset_validation_report.json"
    val_report_path.write_text(json.dumps(dataset_val_report, indent=2) + "\n", encoding="utf-8")

    overall_ready = med_readiness["calibration_ready"] and bio_readiness["calibration_ready"]
    readiness_report = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "phase": "5.5",
        "phase5_5_implementation_status": "COMPLETED",
        "generated_at": datetime.now(UTC).isoformat(),
        "calibration_status": "not_calibrated",
        "calibrated": False,
        "confidence": None,
        "calibration_readiness": "CALIBRATION_READY" if overall_ready else "CALIBRATION_NOT_READY",
        "real_calibration_performed": False,
        "phase5_3_prerequisites": {
            "human_annotation_status": p53_status.get("human_annotation_status"),
            "annotations_received_count": p53_status.get("annotations_received_count", 0),
            "fully_annotated_pairs": p53_status.get("fully_annotated_pairs", 0),
            "qualified_experts_assigned": p53_status.get("qualified_experts_assigned", False),
        },
        "phase5_4_prerequisites": {
            "phase5_4_status": p54_manifest.get("phase5_4_status"),
            "phase5_4_complete": p54_manifest.get("phase5_4_complete", False),
        },
        "medical_nli_readiness": med_readiness,
        "biomedical_nli_readiness": bio_readiness,
    }
    readiness_json_path = out_dir / "phase5_5_calibration_readiness_report.json"
    readiness_json_path.write_text(json.dumps(readiness_report, indent=2) + "\n", encoding="utf-8")

    manifest_path = out_dir / "phase5_5_artifact_manifest.json"
    manifest_payload = {
        "phase": "5.5",
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "phase5_5_implementation_status": "COMPLETED",
        "calibration_status": "not_calibrated",
        "calibrated": False,
        "calibration_readiness": readiness_report["calibration_readiness"],
        "real_calibration_performed": False,
        "production_calibration_artifacts_created": 0,
        "preserved_model_checkpoints": {
            "medical_modernbert_mednli_safetensors_sha256": checkpoint_shas["medical_nli"],
            "biomedical_bionli_biomedbert_safetensors_sha256": checkpoint_shas["biomedical_nli"],
        },
        "artifacts": {
            "phase5_5_calibration_data_schema.json": _sha256_file(schema_path),
            "phase5_5_calibration_import_template.jsonl": _sha256_file(template_path),
            "phase5_5_dataset_validation_report.json": _sha256_file(val_report_path),
            "phase5_5_calibration_readiness_report.json": _sha256_file(readiness_json_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "readiness_report": readiness_report,
        "dataset_validation_report": dataset_val_report,
        "manifest": manifest_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidentara Phase 5.5 Calibration Readiness & Validation CLI")
    parser.add_argument("--phase5-3-dir", type=Path, default=DEFAULT_PHASE5_3_DIR)
    parser.add_argument("--phase5-4-dir", type=Path, default=DEFAULT_PHASE5_4_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--medical-records", type=Path, default=None)
    parser.add_argument("--biomedical-records", type=Path, default=None)
    parser.add_argument("--allow-blocked", action="store_true", help="Exit 0 even when calibration readiness is blocked.")
    args = parser.parse_args()

    res = run_phase5_5_readiness(
        phase5_3_dir=args.phase5_3_dir,
        phase5_4_dir=args.phase5_4_dir,
        out_dir=args.out_dir,
        medical_records_path=args.medical_records,
        biomedical_records_path=args.biomedical_records,
    )
    rep = res["readiness_report"]
    print(
        json.dumps(
            {
                "phase5_5_implementation_status": rep["phase5_5_implementation_status"],
                "calibration_status": rep["calibration_status"],
                "calibrated": rep["calibrated"],
                "calibration_readiness": rep["calibration_readiness"],
                "medical_nli_status": rep["medical_nli_readiness"]["readiness_status"],
                "biomedical_nli_status": rep["biomedical_nli_readiness"]["readiness_status"],
                "real_calibration_performed": rep["real_calibration_performed"],
            },
            indent=2,
        )
    )
    if rep["calibration_readiness"] != "CALIBRATION_READY" and not args.allow_blocked:
        sys.exit(2)


if __name__ == "__main__":
    main()
