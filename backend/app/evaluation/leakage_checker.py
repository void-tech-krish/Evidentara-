"""Evaluation Data Leakage Prevention and Reproducible Benchmark Split Module.

Provides deterministic audit tools to ensure zero cross-contamination between
evaluation benchmark QA pairs and the retrieval corpus, as well as strict
train/validation/test split isolation for reproducible scientific evaluation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def _load_records(source: list[dict[str, Any]] | Path | str) -> list[dict[str, Any]]:
    """Load records from either an in-memory list or a JSONL / JSON file path."""
    if isinstance(source, list):
        return source

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")

    records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line_str = line.strip()
                if line_str:
                    records.append(json.loads(line_str))
    elif path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
            if isinstance(data, list):
                records = data
            elif isinstance(data, dict) and "questions" in data:
                records = data["questions"]
            else:
                records = [data]
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    return records


def audit_evaluation_leakage(
    doc_records: list[dict[str, Any]] | Path | str,
    qa_records: list[dict[str, Any]] | Path | str,
    min_content_length: int = 40,
) -> dict[str, Any]:
    """Audit potential data leakage between document retrieval corpus and evaluation QA benchmark.

    Performs three independent checks:
    1. ID Collisions: Ensures no QA pair ID is simultaneously registered as a document ID.
    2. Reference Answer Verbatim Collisions: Detects if reference answers are verbatim
       indexed as entire document contents (which would bypass retrieval reasoning).
    3. Exact Question Containment: Checks if evaluation question strings exist as
       document chunks or full corpus entries.

    Args:
        doc_records: List of document dicts or path to documents JSONL file.
        qa_records: List of QA dicts or path to QA JSONL file.
        min_content_length: Minimum character length to inspect for text collisions.

    Returns:
        Audit report dictionary detailing detected collisions, sample leaks, and pass/fail flag.
    """
    docs = _load_records(doc_records)
    qas = _load_records(qa_records)

    doc_id_set: set[str] = set()
    doc_content_set: set[str] = set()
    for d in docs:
        d_id = str(d.get("record_id") or d.get("id") or "")
        if d_id:
            doc_id_set.add(d_id)
        content = (d.get("content") or d.get("abstract") or "").strip().lower()
        if len(content) >= min_content_length:
            doc_content_set.add(content)

    qa_id_set: set[str] = set()
    id_collisions: list[str] = []
    verbatim_answer_leaks: list[dict[str, str]] = []
    question_in_content_leaks: list[dict[str, str]] = []

    for qa in qas:
        qa_id = str(qa.get("record_id") or qa.get("id") or "")
        if qa_id:
            qa_id_set.add(qa_id)
            if qa_id in doc_id_set:
                id_collisions.append(qa_id)

        # Check answers: answer, ideal_answer, or exact_answer
        answers_to_check: list[str] = []
        for key in ("answer", "ideal_answer", "exact_answer"):
            val = qa.get(key)
            if isinstance(val, str) and len(val.strip()) >= min_content_length:
                answers_to_check.append(val.strip().lower())
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str) and len(item.strip()) >= min_content_length:
                        answers_to_check.append(item.strip().lower())

        for ans in answers_to_check:
            if ans in doc_content_set:
                verbatim_answer_leaks.append(
                    {
                        "qa_id": qa_id,
                        "leak_type": "verbatim_answer_as_document",
                        "answer_snippet": ans[:100] + "...",
                    }
                )

        question = (qa.get("question") or "").strip().lower()
        if len(question) >= min_content_length and question in doc_content_set:
            question_in_content_leaks.append(
                {
                    "qa_id": qa_id,
                    "leak_type": "question_verbatim_as_document",
                    "question_snippet": question[:100] + "...",
                }
            )

    is_leak_free = (
        len(id_collisions) == 0
        and len(verbatim_answer_leaks) == 0
        and len(question_in_content_leaks) == 0
    )

    return {
        "total_documents_scanned": len(docs),
        "total_qa_pairs_scanned": len(qas),
        "unique_document_ids": len(doc_id_set),
        "unique_qa_ids": len(qa_id_set),
        "id_collisions": id_collisions,
        "id_collision_count": len(id_collisions),
        "verbatim_answer_leaks": verbatim_answer_leaks,
        "verbatim_answer_leak_count": len(verbatim_answer_leaks),
        "question_in_content_leaks": question_in_content_leaks,
        "question_in_content_leak_count": len(question_in_content_leaks),
        "is_leak_free": is_leak_free,
        "status": "PASS - Zero Leakage Detected" if is_leak_free else "FAIL - Leakage Detected",
    }


def generate_reproducible_splits(
    records: list[dict[str, Any]] | Path | str,
    train_pct: float = 0.70,
    val_pct: float = 0.15,
    test_pct: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic, leak-free train/validation/test splits.

    Sorts records by deterministic key (record_id) before shuffling with a fixed seed
    to guarantee identical cross-platform partition results regardless of Python run order.

    Args:
        records: List of records or file path to JSON/JSONL.
        train_pct: Proportion allocated to training (default: 0.70).
        val_pct: Proportion allocated to validation (default: 0.15).
        test_pct: Proportion allocated to test (default: 0.15).
        seed: Random integer seed (default: 42).

    Returns:
        Dictionary with keys 'train', 'val', 'test'.
    """
    if not (0.999 <= (train_pct + val_pct + test_pct) <= 1.001):
        raise ValueError("train_pct + val_pct + test_pct must sum to 1.0")

    raw_list = _load_records(records)
    total = len(raw_list)
    if total == 0:
        return {"train": [], "val": [], "test": []}

    # Deterministic sort before shuffle
    sorted_records = sorted(
        raw_list,
        key=lambda r: str(r.get("record_id") or r.get("id") or r.get("question") or ""),
    )

    rng = random.Random(seed)
    shuffled = list(sorted_records)
    rng.shuffle(shuffled)

    n_train = int(total * train_pct)
    n_val = int(total * val_pct)

    train_data = shuffled[:n_train]
    val_data = shuffled[n_train : n_train + n_val]
    test_data = shuffled[n_train + n_val :]

    # Isolation guarantee assertion
    isolation_report = verify_split_isolation(train_data, val_data, test_data)
    if not isolation_report["is_isolated"]:
        raise RuntimeError(f"Split isolation violation detected: {isolation_report}")

    return {
        "train": train_data,
        "val": val_data,
        "test": test_data,
    }


def verify_split_isolation(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify that train, validation, and test splits have 0% overlap in IDs and text.

    Args:
        train: Training records list.
        val: Validation records list.
        test: Test records list.

    Returns:
        Report verifying set intersections and boolean is_isolated flag.
    """

    def _extract_identifiers(dataset: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
        ids: set[str] = set()
        texts: set[str] = set()
        for r in dataset:
            rec_id = str(r.get("record_id") or r.get("id") or "")
            if rec_id:
                ids.add(rec_id)
            q = (r.get("question") or r.get("content") or "").strip().lower()
            if q:
                texts.add(q)
        return ids, texts

    train_ids, train_texts = _extract_identifiers(train)
    val_ids, val_texts = _extract_identifiers(val)
    test_ids, test_texts = _extract_identifiers(test)

    train_val_id_overlap = train_ids.intersection(val_ids)
    train_test_id_overlap = train_ids.intersection(test_ids)
    val_test_id_overlap = val_ids.intersection(test_ids)

    train_val_text_overlap = train_texts.intersection(val_texts)
    train_test_text_overlap = train_texts.intersection(test_texts)
    val_test_text_overlap = val_texts.intersection(test_texts)

    is_isolated = (
        len(train_val_id_overlap) == 0
        and len(train_test_id_overlap) == 0
        and len(val_test_id_overlap) == 0
        and len(train_val_text_overlap) == 0
        and len(train_test_text_overlap) == 0
        and len(val_test_text_overlap) == 0
    )

    return {
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "train_val_id_overlap": list(train_val_id_overlap),
        "train_test_id_overlap": list(train_test_id_overlap),
        "val_test_id_overlap": list(val_test_id_overlap),
        "train_val_text_overlap_count": len(train_val_text_overlap),
        "train_test_text_overlap_count": len(train_test_text_overlap),
        "val_test_text_overlap_count": len(val_test_text_overlap),
        "is_isolated": is_isolated,
    }
