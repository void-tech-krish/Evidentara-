"""Dataset Ingestion, Parsing, and Split Management for MedNLI and BioNLI.

Provides:
- Configurable loader for MedNLI clinical data (PhysioNet credentialed access).
- Configurable loader for BioNLI biomedical mechanistic data (CC BY 4.0).
- Explicit label mapping and preservation of original splits without synthetic fabrication.
- Manifest generation under backend/research/dataset_reports/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.core.logger import app_logger
from app.verification.schemas import BioNLILabel, CanonicalNLIPremiseHypothesis, NLILabel

MEDNLI_LABELS = {
    "entailment": NLILabel.ENTAILMENT,
    "contradiction": NLILabel.CONTRADICTION,
    "neutral": NLILabel.NEUTRAL,
}

BIONLI_LABELS = {
    "pos": BioNLILabel.CONSISTENT,
    "consistent": BioNLILabel.CONSISTENT,
    "entailment": BioNLILabel.CONSISTENT,
    "neg": BioNLILabel.INCONSISTENT,
    "inconsistent": BioNLILabel.INCONSISTENT,
    "contradiction": BioNLILabel.INCONSISTENT,
}


def compute_file_sha256(filepath: Path | str) -> str:
    """Compute SHA-256 checksum of a file on disk."""
    p = Path(filepath)
    if not p.exists() or not p.is_file():
        return ""
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class MedNLILoader:
    """Loader for the credentialed MedNLI dataset distributed via PhysioNet."""

    def __init__(self, backend_root: Path | str | None = None) -> None:
        """Initialize MedNLILoader with raw and processed paths."""
        self.root = (
            Path(backend_root).resolve()
            if backend_root
            else Path(__file__).resolve().parent.parent.parent
        )
        self.raw_dir = self.root / "data" / "raw" / "verification" / "medical" / "mednli"
        self.processed_dir = self.root / "data" / "processed" / "verification" / "medical"
        self.report_dir = self.root / "research" / "dataset_reports"

    def get_status(self) -> dict[str, Any]:
        """Check availability of official MedNLI JSONL files."""
        train_file = self.raw_dir / "mli_train_v1.jsonl"
        dev_file = self.raw_dir / "mli_dev_v1.jsonl"
        test_file = self.raw_dir / "mli_test_v1.jsonl"

        available = train_file.exists() and dev_file.exists() and test_file.exists()
        splits_status = {
            "train": train_file.exists(),
            "dev": dev_file.exists(),
            "test": test_file.exists(),
        }

        return {
            "dataset": "MedNLI",
            "version": "1.0.0",
            "source": "PhysioNet (https://physionet.org/content/mednli/1.0.0/)",
            "license": "PhysioNet Credentialed Access (Restricted Data Use Agreement)",
            "status": "ready" if available else "pending_authorization",
            "access_mode": "physionet_credentialed",
            "splits": splits_status,
            "splits_available": splits_status,
            "raw_directory": str(self.raw_dir),
            "access_requirements": (
                "Credentialed PhysioNet account, CITI training completion, "
                "and signed Data Use Agreement required. Do not bypass access."
            ),
        }

    def get_manifest(self) -> dict[str, Any]:
        """Return manifest metadata."""
        return self.get_status()

    def load_split(self, split: str = "dev") -> list[CanonicalNLIPremiseHypothesis]:
        """Load an official MedNLI split if available.

        Args:
            split: 'train', 'dev', or 'test'.

        Returns:
            List of parsed canonical premise-hypothesis objects.
        """
        filename = f"mli_{split}_v1.jsonl"
        filepath = self.raw_dir / filename

        if not filepath.exists():
            app_logger.warning(
                "MedNLI {split} split requested but not found at {path}. Status: pending authorization.",
                split=split,
                path=filepath,
            )
            return []

        records: list[CanonicalNLIPremiseHypothesis] = []
        with open(filepath, encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                premise = data.get("sentence1", "").strip()
                hypothesis = data.get("sentence2", "").strip()
                _label = data.get("gold_label", "").strip().lower()

                if premise and hypothesis:
                    records.append(
                        CanonicalNLIPremiseHypothesis(
                            premise=premise,
                            hypothesis=hypothesis,
                            domain="medical",
                            source_id=f"mednli_{split}_{idx}",
                        )
                    )
        return records

    def export_manifest(self) -> dict[str, Any]:
        """Generate and save formal MedNLI dataset status manifest."""
        status = self.get_status()
        self.report_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.report_dir / "mednli_manifest.json"

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)

        return status


class BioNLILoader:
    """Loader for the Stony Brook BioNLI mechanistic dataset (CC BY 4.0)."""

    def __init__(self, backend_root: Path | str | None = None) -> None:
        """Initialize BioNLILoader with raw and processed paths."""
        self.root = (
            Path(backend_root).resolve()
            if backend_root
            else Path(__file__).resolve().parent.parent.parent
        )
        self.raw_dir = self.root / "data" / "raw" / "verification" / "biomedical" / "bionli"
        self.processed_dir = self.root / "data" / "processed" / "verification" / "biomedical"
        self.report_dir = self.root / "research" / "dataset_reports"

    def get_status(self) -> dict[str, Any]:
        """Inspect BioNLI repository structure and dataset availability."""
        repo_dir = self.raw_dir / "repo"
        repo_available = repo_dir.exists()
        csv_file = self.raw_dir / "entailment_data.csv"

        return {
            "dataset": "BioNLI",
            "version": "EMNLP 2022 Findings",
            "source": "https://github.com/StonyBrookNLP/BioNLI",
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "task_type": "Binary Mechanistic Consistency (consistent vs inconsistent)",
            "label_format": "binary",
            "labels": ["consistent", "inconsistent"],
            "label_schema": {
                "class_1": "consistent (original abstract conclusion)",
                "class_0": "inconsistent (adversarial mechanistic perturbations: swap_number, posToNeg, negToPos, etc.)",
            },
            "status": "repository_cloned" if repo_available else "pending_download",
            "repository_path": str(repo_dir),
            "csv_available": csv_file.exists(),
            "note": (
                "BioNLI is natively a binary mechanistic consistency dataset. "
                "Inconsistent examples do not map to classical 3-class contradiction without semantic audit."
            ),
        }

    def get_manifest(self) -> dict[str, Any]:
        """Return manifest metadata."""
        return self.get_status()

    def load_canonical_sample(self, limit: int = 100) -> list[dict[str, Any]]:
        """Load sample BioNLI premise-hypothesis pairs if available."""
        csv_file = self.raw_dir / "entailment_data.csv"
        if not csv_file.exists():
            return []

        # If CSV is downloaded, read and convert to canonical schema
        import pandas as pd

        df = pd.read_csv(csv_file, nrows=limit)
        results = []
        for idx, row in df.iterrows():
            premise = str(row.get("premise", "")).strip()
            hypothesis = str(row.get("hypothesis", "")).strip()
            label_cat = str(row.get("label_cat", "inconsistent")).strip()
            label = "consistent" if label_cat == "pos" else "inconsistent"

            if premise and hypothesis:
                results.append(
                    {
                        "premise": premise,
                        "hypothesis": hypothesis,
                        "domain": "biomedical",
                        "label": label,
                        "label_cat": label_cat,
                        "source_id": f"bionli_sample_{idx}",
                    }
                )
        return results

    def export_manifest(self) -> dict[str, Any]:
        """Generate and save formal BioNLI dataset status manifest."""
        status = self.get_status()
        self.report_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.report_dir / "bionli_manifest.json"

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)

        return status

