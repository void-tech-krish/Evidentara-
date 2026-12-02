"""Unit tests for dataset quality audit, leakage prevention, and reproducible splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.evaluation.leakage_checker import (
    audit_evaluation_leakage,
    generate_reproducible_splits,
    verify_split_isolation,
)


@pytest.fixture
def clean_sample_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Provide clean mock documents and QA pairs with zero overlap."""
    docs = [
        {
            "record_id": "doc_med_001",
            "domain": "medical",
            "content": "Hypertension is a chronic condition characterized by persistently elevated blood pressure in arterial vessels.",
        },
        {
            "record_id": "doc_med_002",
            "domain": "medical",
            "content": "Type 2 diabetes involves insulin resistance in peripheral tissues coupled with progressive beta cell failure.",
        },
        {
            "record_id": "doc_bio_001",
            "domain": "biomedical",
            "content": "CRISPR-Cas9 enables targeted double-strand breaks in genomic DNA repaired via non-homologous end joining.",
        },
    ]

    qas = [
        {
            "record_id": "qa_med_001",
            "domain": "medical",
            "question": "What are the common clinical signs of essential hypertension?",
            "answer": "Common symptoms include headaches, shortness of breath, and nosebleeds, although it is often asymptomatic.",
        },
        {
            "record_id": "qa_bio_001",
            "domain": "biomedical",
            "question": "Which cellular repair pathway resolves Cas9 double strand breaks?",
            "ideal_answer": "Non-homologous end joining or homology-directed repair resolves Cas9-induced breaks.",
        },
    ]
    return docs, qas


def test_audit_evaluation_leakage_clean(clean_sample_data: tuple[list[dict[str, Any]], list[dict[str, Any]]]) -> None:
    """Test that clean data reports zero leakage and passes audit."""
    docs, qas = clean_sample_data
    report = audit_evaluation_leakage(docs, qas)

    assert report["is_leak_free"] is True
    assert report["id_collision_count"] == 0
    assert report["verbatim_answer_leak_count"] == 0
    assert report["question_in_content_leak_count"] == 0
    assert "PASS" in report["status"]


def test_audit_evaluation_leakage_detects_id_collision(
    clean_sample_data: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    """Test that shared record IDs between docs and QA are flagged."""
    docs, qas = clean_sample_data
    # Inject ID collision
    qas[0]["record_id"] = docs[0]["record_id"]

    report = audit_evaluation_leakage(docs, qas)
    assert report["is_leak_free"] is False
    assert report["id_collision_count"] == 1
    assert docs[0]["record_id"] in report["id_collisions"]


def test_audit_evaluation_leakage_detects_verbatim_answer(
    clean_sample_data: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    """Test that verbatim reference answer in corpus content is flagged as leakage."""
    docs, qas = clean_sample_data
    # Inject exact answer into a document
    docs[0]["content"] = qas[0]["answer"]

    report = audit_evaluation_leakage(docs, qas)
    assert report["is_leak_free"] is False
    assert report["verbatim_answer_leak_count"] == 1
    assert report["verbatim_answer_leaks"][0]["qa_id"] == qas[0]["record_id"]


def test_audit_evaluation_leakage_detects_question_in_content(
    clean_sample_data: tuple[list[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    """Test that verbatim question appearing as document content is flagged."""
    docs, qas = clean_sample_data
    docs[1]["content"] = qas[0]["question"]

    report = audit_evaluation_leakage(docs, qas)
    assert report["is_leak_free"] is False
    assert report["question_in_content_leak_count"] == 1


def test_generate_reproducible_splits() -> None:
    """Test deterministic train/val/test splitting with fixed seed."""
    records = [{"record_id": f"rec_{i:03d}", "question": f"Question number {i}?"} for i in range(100)]

    split_a = generate_reproducible_splits(records, train_pct=0.7, val_pct=0.15, test_pct=0.15, seed=42)
    split_b = generate_reproducible_splits(records, train_pct=0.7, val_pct=0.15, test_pct=0.15, seed=42)

    # Identical across calls with same seed
    assert [r["record_id"] for r in split_a["train"]] == [r["record_id"] for r in split_b["train"]]
    assert [r["record_id"] for r in split_a["val"]] == [r["record_id"] for r in split_b["val"]]
    assert [r["record_id"] for r in split_a["test"]] == [r["record_id"] for r in split_b["test"]]

    # Verify counts
    assert len(split_a["train"]) == 70
    assert len(split_a["val"]) == 15
    assert len(split_a["test"]) == 15

    # Verify complete isolation
    isolation = verify_split_isolation(split_a["train"], split_a["val"], split_a["test"])
    assert isolation["is_isolated"] is True


def test_generate_reproducible_splits_invalid_percentages() -> None:
    """Test error on invalid percentage allocations."""
    records = [{"record_id": "r1", "question": "Q1?"}]
    with pytest.raises(ValueError, match="must sum to 1.0"):
        generate_reproducible_splits(records, train_pct=0.5, val_pct=0.1, test_pct=0.1)


def test_verify_split_isolation_detects_overlap() -> None:
    """Test that verify_split_isolation flags overlapping IDs."""
    train = [{"record_id": "id_1", "question": "Query A"}]
    val = [{"record_id": "id_2", "question": "Query B"}]
    test = [{"record_id": "id_1", "question": "Query C"}]  # Overlap with train!

    isolation = verify_split_isolation(train, val, test)
    assert isolation["is_isolated"] is False
    assert "id_1" in isolation["train_test_id_overlap"]


def test_live_processed_datasets_leakage(tmp_path: Path) -> None:
    """Audit actual processed datasets to guarantee zero evaluation leakage."""
    backend_root = Path(__file__).resolve().parent.parent
    bio_doc_path = backend_root / "data" / "processed" / "biomedical" / "biomedical_documents.jsonl"
    bio_qa_path = backend_root / "data" / "processed" / "biomedical" / "biomedical_qa.jsonl"

    if bio_doc_path.exists() and bio_qa_path.exists():
        bio_audit = audit_evaluation_leakage(bio_doc_path, bio_qa_path)
        assert bio_audit["is_leak_free"] is True
        assert bio_audit["id_collision_count"] == 0
        assert bio_audit["verbatim_answer_leak_count"] == 0

    med_doc_path = backend_root / "data" / "processed" / "medical" / "medical_documents.jsonl"
    med_qa_path = backend_root / "data" / "processed" / "medical" / "medical_qa.jsonl"

    if med_doc_path.exists() and med_qa_path.exists():
        med_audit = audit_evaluation_leakage(med_doc_path, med_qa_path)
        assert med_audit["is_leak_free"] is True
        assert med_audit["id_collision_count"] == 0
        assert med_audit["verbatim_answer_leak_count"] == 0
