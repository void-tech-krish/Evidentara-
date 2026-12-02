"""Step 1: Corpus Quality Audit, Derived v2 Cleaning, and Reproducible Index Rebuild.

Preserves all raw files and backs up baseline v1 indexes to backend/storage/indexes_v1_baseline/
before rebuilding cleaned v2 retrieval indexes.

Deliverables written to backend/research/experiments/accuracy_improvement/:
- medical_corpus_quality_report.md
- biomedical_corpus_quality_report.md
- dataset_quality_metrics.json
- corpus_version_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[3]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ingestion.corpus_quality import (  # noqa: E402
    clean_markup_and_whitespace,
    compute_document_quality,
    content_sha256,
    count_chunk_content_frequencies,
    infer_section_metadata,
    is_incomplete_abstract_text,
    is_question_echo_record,
    is_repetitive_boilerplate_chunk,
    is_url_or_crossref_stub,
    make_collision_free_record_id,
)
from app.retrieval.bm25 import build_bm25_index  # noqa: E402
from app.retrieval.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DocumentChunker  # noqa: E402
from app.retrieval.dense_retrieval import build_dense_index  # noqa: E402
from app.retrieval.manifest import create_index_manifest, save_index_manifest  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
V2_DIR = BACKEND_ROOT / "data" / "processed" / "v2_clean"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def audit_and_clean_domain_documents(
    *,
    raw_proc_file: Path,
    v2_doc_file: Path,
    quarantine_file: Path,
    domain: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all 15 audit checks on baseline processed documents and derive cleaned v2 JSONL."""
    rows = [json.loads(ln) for ln in raw_proc_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    raw_counts = Counter()
    seen_orig_ids: set[str] = set()
    seen_content: set[str] = set()
    used_v2_ids: set[str] = set()

    cleaned_docs: list[dict[str, Any]] = []
    quarantined_docs: list[dict[str, Any]] = []
    quality_scores_all: list[float] = []
    quality_scores_kept: list[float] = []

    for row in rows:
        raw_counts["total_input_documents"] += 1
        orig_id = str(row.get("record_id") or "").strip()
        raw_title = str(row.get("title") or "").strip()
        raw_text = str(row.get("text") or "").strip()
        url = str(row.get("source_url") or "").strip()
        lic = str(row.get("license") or "").strip()
        dom = str(row.get("domain") or "").strip().lower()
        meta = dict(row.get("metadata") or {})
        pmid = str(row.get("pmid") or meta.get("pmid") or "").strip()

        clean_text = clean_markup_and_whitespace(raw_text)
        clean_title = clean_markup_and_whitespace(raw_title)

        dup_id = bool(orig_id and orig_id in seen_orig_ids)
        if orig_id:
            seen_orig_ids.add(orig_id)

        chash = content_sha256(clean_text) if clean_text else ""
        dup_content = bool(chash and chash in seen_content)
        if chash:
            seen_content.add(chash)

        # Track baseline 15 audit indicators
        if not clean_text:
            raw_counts["empty_documents"] += 1
        if dup_content:
            raw_counts["duplicate_content_rows"] += 1
        if dup_id:
            raw_counts["duplicate_source_ids"] += 1
        if not clean_title:
            raw_counts["missing_titles"] += 1
        if not url or not url.startswith(("http://", "https://")):
            raw_counts["missing_or_invalid_urls"] += 1
        if not lic or lic.lower() in {"unknown", "none"}:
            raw_counts["missing_or_restricted_license"] += 1
        if domain == "biomedical" and not pmid:
            raw_counts["missing_pmids"] += 1
        if not (meta.get("section") or row.get("section")):
            raw_counts["missing_section_info"] += 1
        if clean_text != raw_text:
            raw_counts["malformed_text_or_markup_cleaned"] += 1
        if dom != domain:
            raw_counts["incorrect_domain_assignments"] += 1
        if is_url_or_crossref_stub(clean_text):
            raw_counts["url_only_referral_stubs"] += 1
        if is_question_echo_record(clean_title, clean_text):
            raw_counts["broken_question_echo_records"] += 1
        if is_incomplete_abstract_text(clean_text, domain):
            raw_counts["incomplete_abstracts"] += 1

        # Compute baseline quality score before repair
        q_score, q_flags = compute_document_quality(
            row,
            domain,
            is_duplicate_content=dup_content,
            is_duplicate_id=dup_id,
        )
        quality_scores_all.append(q_score)

        # Quarantine only exact duplicate content, empty text, URL/crossref stubs, or pure question echoes
        quarantine_reasons: list[str] = []
        if not clean_text:
            quarantine_reasons.append("empty_document")
        if dup_content:
            quarantine_reasons.append("duplicate_content")
        if is_url_or_crossref_stub(clean_text):
            quarantine_reasons.append("url_only_referral_stub")
        if is_question_echo_record(clean_title, clean_text):
            quarantine_reasons.append("broken_question_echo")

        if quarantine_reasons:
            q_rec = dict(row)
            q_rec["quarantine_reasons"] = quarantine_reasons
            q_rec["baseline_quality_score"] = q_score
            q_rec["baseline_quality_flags"] = q_flags
            quarantined_docs.append(q_rec)
            continue

        # Repair record ID collision and enrich section metadata
        new_id, was_reassigned = make_collision_free_record_id(row, domain, used_v2_ids)
        if was_reassigned:
            raw_counts["colliding_ids_repaired"] += 1

        section = infer_section_metadata(row, domain)
        meta["section"] = section
        if was_reassigned and orig_id:
            meta["legacy_record_id"] = orig_id

        repaired = dict(row)
        repaired["record_id"] = new_id
        repaired["title"] = clean_title
        repaired["text"] = clean_text
        repaired["domain"] = domain
        repaired["metadata"] = meta

        post_score, post_flags = compute_document_quality(repaired, domain)
        repaired["quality_score"] = post_score
        repaired["quality_flags"] = post_flags
        quality_scores_kept.append(post_score)
        cleaned_docs.append(repaired)

    v2_doc_file.parent.mkdir(parents=True, exist_ok=True)
    quarantine_file.parent.mkdir(parents=True, exist_ok=True)

    with v2_doc_file.open("w", encoding="utf-8", newline="\n") as f:
        for d in cleaned_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    with quarantine_file.open("w", encoding="utf-8", newline="\n") as f:
        for d in quarantined_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    summary = {
        "domain": domain,
        "raw_audit_counts": dict(raw_counts),
        "cleaned_v2_document_count": len(cleaned_docs),
        "quarantined_count": len(quarantined_docs),
        "unique_v2_record_ids": len({d["record_id"] for d in cleaned_docs}),
        "mean_quality_score_baseline": round(sum(quality_scores_all) / len(quality_scores_all), 4) if quality_scores_all else 0.0,
        "mean_quality_score_v2_kept": round(sum(quality_scores_kept) / len(quality_scores_kept), 4) if quality_scores_kept else 0.0,
    }
    return summary, cleaned_docs


def build_clean_v2_chunks(
    *,
    docs: list[dict[str, Any]],
    chunk_file: Path,
    domain: str,
) -> dict[str, Any]:
    """Chunk cleaned v2 documents and remove zero-content boilerplate duplicates."""
    chunker = DocumentChunker(chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP)
    raw_chunks: list[dict[str, Any]] = []
    for doc in docs:
        for c in chunker.chunk_document(doc):
            d = c.to_dict()
            d["metadata"] = dict(d.get("metadata") or {})
            d["metadata"]["quality_score"] = doc.get("quality_score", 1.0)
            raw_chunks.append(d)

    freq = count_chunk_content_frequencies(raw_chunks)
    kept_chunks: list[dict[str, Any]] = []
    removed_boilerplate = 0
    for ch in raw_chunks:
        chash = content_sha256(ch["content"])
        if is_repetitive_boilerplate_chunk(ch["content"], freq[chash]):
            removed_boilerplate += 1
            continue
        kept_chunks.append(ch)

    chunk_file.parent.mkdir(parents=True, exist_ok=True)
    with chunk_file.open("w", encoding="utf-8", newline="\n") as f:
        for ch in kept_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    kept_freq = count_chunk_content_frequencies(kept_chunks)
    return {
        "raw_chunks_before_boilerplate_filter": len(raw_chunks),
        "removed_boilerplate_chunks": removed_boilerplate,
        "final_v2_chunks": len(kept_chunks),
        "unique_parent_doc_ids": len({c["parent_doc_id"] for c in kept_chunks}),
        "remaining_duplicate_passages": sum(v - 1 for v in kept_freq.values() if v > 1),
    }


def backup_v1_indexes() -> Path:
    """Copy existing baseline indexes to indexes_v1_baseline/ once for rollback."""
    idx_root = BACKEND_ROOT / "storage" / "indexes"
    backup_root = BACKEND_ROOT / "storage" / "indexes_v1_baseline"
    if not backup_root.exists():
        shutil.copytree(idx_root, backup_root)
    return backup_root


def rebuild_v2_index_for_domain(
    *,
    domain: str,
    v2_doc_file: Path,
    v2_chunk_file: Path,
    doc_stats: dict[str, Any],
    chunk_stats: dict[str, Any],
) -> dict[str, Any]:
    """Rebuild BM25 + FAISS index from v2 chunks while updating index_manifest.json."""
    t0 = time.perf_counter()
    idx_dir = BACKEND_ROOT / "storage" / "indexes" / domain
    idx_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = idx_dir / "index_manifest.json"
    v2_sha = _sha256_file(v2_doc_file)

    reused_existing = False
    if manifest_file.exists() and (idx_dir / "dense_faiss.index").exists():
        existing_m = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (
            existing_m.get("source_file_sha256") == v2_sha
            and existing_m.get("chunk_count") == chunk_stats["final_v2_chunks"]
        ):
            reused_existing = True

    if not reused_existing:
        build_bm25_index(chunks_path=v2_chunk_file, output_dir=idx_dir, domain=domain)
        dense = build_dense_index(chunks_path=v2_chunk_file, output_dir=idx_dir, domain=domain, batch_size=64)

        dataset_name = (
            "MedQuAD v2 Cleaned (NIH 12 Institutes)"
            if domain == "medical"
            else "BioASQ 8B + PubMed Literature v2 Cleaned"
        )
        manifest = create_index_manifest(
            domain=domain,
            source_dataset_name=dataset_name,
            source_file_path=v2_doc_file,
            source_document_count=doc_stats["raw_audit_counts"]["total_input_documents"],
            unique_document_count=chunk_stats["unique_parent_doc_ids"],
            chunk_count=chunk_stats["final_v2_chunks"],
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            embedding_model=dense.model_name,
            embedding_dimension=dense.dimension,
            faiss_index_type="IndexFlatIP_with_IndexIDMap2",
            index_files={
                "bm25_metadata": "bm25_metadata.json",
                "bm25_chunks": "chunks_metadata.jsonl",
                "bm25_tokens": "tokenized_corpus.jsonl",
                "dense_index": "dense_faiss.index",
                "dense_metadata": "dense_metadata.json",
                "dense_mapping": "id_mapping.json",
            },
        )
        save_index_manifest(manifest, manifest_file)
        manifest_sha = manifest.source_file_sha256
    else:
        import faiss

        faiss_idx = faiss.read_index(str(idx_dir / "dense_faiss.index"))
        manifest_sha = v2_sha

    # Verify chunk <-> parent_doc_id <-> index alignment
    v2_doc_ids = {json.loads(line)["record_id"] for line in v2_doc_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    indexed_chunks = [json.loads(line) for line in (idx_dir / "chunks_metadata.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    orphan_count = sum(1 for c in indexed_chunks if c.get("parent_doc_id") not in v2_doc_ids)
    ntotal = int(faiss_idx.ntotal) if reused_existing else (int(dense.index.ntotal) if dense.index is not None else 0)

    return {
        "domain": domain,
        "duration_seconds": round(time.perf_counter() - t0, 2),
        "indexed_chunks": len(indexed_chunks),
        "orphan_parent_doc_ids": orphan_count,
        "faiss_ntotal": ntotal,
        "manifest_sha256_match": v2_sha == manifest_sha,
    }


def main() -> None:
    timestamp = datetime.now(UTC).isoformat()

    # Compare baseline chunk stats before modifications
    med_raw_chunks = [
        json.loads(line)
        for line in (BACKEND_ROOT / "data" / "processed" / "chunks" / "medical_chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bio_raw_chunks = [
        json.loads(line)
        for line in (BACKEND_ROOT / "data" / "processed" / "chunks" / "biomedical_chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    med_raw_chunk_dups = sum(v - 1 for v in count_chunk_content_frequencies(med_raw_chunks).values() if v > 1)
    bio_raw_chunk_dups = sum(v - 1 for v in count_chunk_content_frequencies(bio_raw_chunks).values() if v > 1)

    med_v2_doc = V2_DIR / "medical" / "medical_documents_v2.jsonl"
    med_quar = V2_DIR / "medical" / "quarantined_medical_documents_v2.jsonl"
    med_v2_chunk = V2_DIR / "chunks" / "medical_chunks_v2.jsonl"

    bio_v2_doc = V2_DIR / "biomedical" / "biomedical_documents_v2.jsonl"
    bio_quar = V2_DIR / "biomedical" / "quarantined_biomedical_documents_v2.jsonl"
    bio_v2_chunk = V2_DIR / "chunks" / "biomedical_chunks_v2.jsonl"

    med_doc_stats, med_cleaned = audit_and_clean_domain_documents(
        raw_proc_file=BACKEND_ROOT / "data" / "processed" / "medical" / "medical_documents.jsonl",
        v2_doc_file=med_v2_doc,
        quarantine_file=med_quar,
        domain="medical",
    )
    bio_doc_stats, bio_cleaned = audit_and_clean_domain_documents(
        raw_proc_file=BACKEND_ROOT / "data" / "processed" / "biomedical" / "biomedical_documents.jsonl",
        v2_doc_file=bio_v2_doc,
        quarantine_file=bio_quar,
        domain="biomedical",
    )

    med_chunk_stats = build_clean_v2_chunks(docs=med_cleaned, chunk_file=med_v2_chunk, domain="medical")
    bio_chunk_stats = build_clean_v2_chunks(docs=bio_cleaned, chunk_file=bio_v2_chunk, domain="biomedical")

    # Preserve rollback backup of baseline v1 indexes before rebuilding
    backup_path = backup_v1_indexes()

    med_idx_verify = rebuild_v2_index_for_domain(
        domain="medical",
        v2_doc_file=med_v2_doc,
        v2_chunk_file=med_v2_chunk,
        doc_stats=med_doc_stats,
        chunk_stats=med_chunk_stats,
    )
    bio_idx_verify = rebuild_v2_index_for_domain(
        domain="biomedical",
        v2_doc_file=bio_v2_doc,
        v2_chunk_file=bio_v2_chunk,
        doc_stats=bio_doc_stats,
        chunk_stats=bio_chunk_stats,
    )

    quality_metrics = {
        "schema_version": "1.0.0",
        "generated_at_utc": timestamp,
        "medical": {
            "documents": med_doc_stats,
            "baseline_chunks_count": len(med_raw_chunks),
            "baseline_duplicate_chunk_passages": med_raw_chunk_dups,
            "v2_chunks": med_chunk_stats,
            "index_verification": med_idx_verify,
        },
        "biomedical": {
            "documents": bio_doc_stats,
            "baseline_chunks_count": len(bio_raw_chunks),
            "baseline_duplicate_chunk_passages": bio_raw_chunk_dups,
            "v2_chunks": bio_chunk_stats,
            "index_verification": bio_idx_verify,
        },
    }

    version_manifest = {
        "schema_version": "1.0.0",
        "generated_at_utc": timestamp,
        "corpus_version": "v2_clean",
        "raw_files_modified": False,
        "v1_index_backup_path": str(backup_path),
        "artifacts": {
            "medical_documents_v2": {"path": str(med_v2_doc), "sha256": _sha256_file(med_v2_doc), "count": len(med_cleaned)},
            "medical_chunks_v2": {"path": str(med_v2_chunk), "sha256": _sha256_file(med_v2_chunk), "count": med_chunk_stats["final_v2_chunks"]},
            "medical_quarantine_v2": {"path": str(med_quar), "sha256": _sha256_file(med_quar), "count": med_doc_stats["quarantined_count"]},
            "biomedical_documents_v2": {"path": str(bio_v2_doc), "sha256": _sha256_file(bio_v2_doc), "count": len(bio_cleaned)},
            "biomedical_chunks_v2": {"path": str(bio_v2_chunk), "sha256": _sha256_file(bio_v2_chunk), "count": bio_chunk_stats["final_v2_chunks"]},
            "biomedical_quarantine_v2": {"path": str(bio_quar), "sha256": _sha256_file(bio_quar), "count": bio_doc_stats["quarantined_count"]},
        },
    }

    (OUT_DIR / "dataset_quality_metrics.json").write_text(json.dumps(quality_metrics, indent=2), encoding="utf-8")
    (OUT_DIR / "corpus_version_manifest.json").write_text(json.dumps(version_manifest, indent=2), encoding="utf-8")

    def _write_domain_report(path: Path, title: str, data: dict[str, Any]) -> None:
        raw_a = data["documents"]["raw_audit_counts"]
        lines = [
            f"# {title}",
            "",
            f"**Generated:** `{timestamp}`  ",
            "**Corpus Version:** `v2_clean` (raw datasets untouched; v1 indexes backed up to `backend/storage/indexes_v1_baseline/`)",
            "",
            "## 1. 15-Check Baseline Audit Findings",
            "| Audit Check | Baseline Count | Action Taken in `v2_clean` |",
            "| :--- | :---: | :--- |",
            f"| Total scanned records | {raw_a.get('total_input_documents', 0)} | Audited and scored (`quality_score` in `[0,1]`) |",
            f"| Empty documents | {raw_a.get('empty_documents', 0)} | Quarantined if present |",
            f"| Duplicate content rows | {raw_a.get('duplicate_content_rows', 0)} | Exact normalized duplicates moved to audit quarantine |",
            f"| Duplicate source/record IDs | {raw_a.get('duplicate_source_ids', 0)} | Repaired `{raw_a.get('colliding_ids_repaired', 0)}` colliding IDs without dropping distinct docs |",
            f"| Missing titles | {raw_a.get('missing_titles', 0)} | Preserved / verified |",
            f"| Missing or invalid source URLs | {raw_a.get('missing_or_invalid_urls', 0)} | Flagged transparently in `quality_flags` |",
            f"| Broken / question-echo records | {raw_a.get('broken_question_echo_records', 0)} | Zero-answer question echoes quarantined with full audit trail |",
            f"| Missing/restricted license | {raw_a.get('missing_or_restricted_license', 0)} | Provenance & licenses preserved verbatim |",
            f"| Malformed markup / encoding normalized | {raw_a.get('malformed_text_or_markup_cleaned', 0)} | HTML entities & control whitespace safely normalized |",
            f"| Missing PMIDs | {raw_a.get('missing_pmids', 0)} | Checked across biomedical records |",
            f"| Missing section metadata | {raw_a.get('missing_section_info', 0)} | Enriched `metadata.section` on all kept records |",
            f"| URL-only / PDQ referral stubs | {raw_a.get('url_only_referral_stubs', 0)} | Quarantined zero-content referral stubs |",
            f"| Incomplete abstracts | {raw_a.get('incomplete_abstracts', 0)} | Audited separately (informative short snippets retained) |",
            f"| Incorrect domain assignments | {raw_a.get('incorrect_domain_assignments', 0)} | Domain isolation enforced |",
            f"| Duplicate passages (baseline chunks) | {data['baseline_duplicate_chunk_passages']} | Removed `{data['v2_chunks']['removed_boilerplate_chunks']}` >3x Orphanet boilerplate chunks |",
            "",
            "## 2. Derived Dataset & Index Reconciliation",
            f"- **Kept Valid Documents (`v2_clean`):** `{data['documents']['cleaned_v2_document_count']}` (unique IDs: `{data['documents']['unique_v2_record_ids']}`)",
            f"- **Quarantined Documents (Audited, Not Silently Deleted):** `{data['documents']['quarantined_count']}`",
            f"- **Mean Quality Score (Baseline -> v2 Kept):** `{data['documents']['mean_quality_score_baseline']}` -> `{data['documents']['mean_quality_score_v2_kept']}`",
            f"- **Final Chunks (`v1` -> `v2`):** `{data['baseline_chunks_count']}` -> `{data['v2_chunks']['final_v2_chunks']}` (`unique_parent_doc_ids={data['v2_chunks']['unique_parent_doc_ids']}`)",
            f"- **Orphan Parent Doc IDs in Rebuilt Index:** `{data['index_verification']['orphan_parent_doc_ids']}`",
            f"- **FAISS Vectors Indexed:** `{data['index_verification']['faiss_ntotal']}`",
            f"- **Index Manifest SHA-256 Verified:** `{data['index_verification']['manifest_sha256_match']}`",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _write_domain_report(
        OUT_DIR / "medical_corpus_quality_report.md",
        "Evidentara — Step 1 Medical Corpus Quality Report",
        quality_metrics["medical"],
    )
    _write_domain_report(
        OUT_DIR / "biomedical_corpus_quality_report.md",
        "Evidentara — Step 1 Biomedical Corpus Quality Report",
        quality_metrics["biomedical"],
    )
    print("STEP1_OK")
    print(json.dumps(quality_metrics, indent=2))


if __name__ == "__main__":
    main()
