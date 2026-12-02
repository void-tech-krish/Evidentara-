"""Phase 0: Reproducible Initial System Audit and Baseline Measurement for Evidentara.

Read-only baseline capture: does NOT modify datasets, indexes, checkpoints, or prompts.
Outputs:
- baseline_report.json
- baseline_report.md
- evaluation_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[3]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.evaluation.retrieval_metrics import (  # noqa: E402
    calculate_mrr,
    calculate_ndcg_at_k,
    calculate_precision_at_k,
    calculate_recall_at_k,
    get_medical_evaluation_status,
    load_bioasq_ground_truth,
    run_biomedical_retrieval_benchmark,
)
from app.pipelines.biomedical_pipeline import BiomedicalPipeline  # noqa: E402
from app.pipelines.medical_pipeline import MedicalPipeline  # noqa: E402
from app.retrieval.comparative import decompose_comparative_query, is_stub_link_chunk  # noqa: E402
from app.retrieval.reranker import rerank_biomedical  # noqa: E402
from app.services.llm.generation_service import (  # noqa: E402
    BIOMEDICAL_RAG_SYSTEM_PROMPT,
    MEDICAL_RAG_SYSTEM_PROMPT,
    MIXED_RAG_SYSTEM_PROMPT,
    build_grounded_user_prompt,
)
from app.services.llm.provider_manager import get_provider_manager  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_biomedical_with_reranker_and_pubmed_only() -> dict[str, Any]:
    """Evaluate BioASQ with Hybrid+Reranker and separate PubMed-only track."""
    pipe = BiomedicalPipeline(backend_root=BACKEND_ROOT)
    pipe.load_indexes()
    qa_set = load_bioasq_ground_truth(backend_root=BACKEND_ROOT)

    # Identify BioASQ snippet chunk IDs directly from chunks metadata
    bio_chunks_file = BACKEND_ROOT / "data" / "processed" / "chunks" / "biomedical_chunks.jsonl"
    bioasq_snippet_chunk_ids: set[str] = set()
    pubmed_pmids_in_corpus: set[str] = set()
    with bio_chunks_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source_dataset") == "BioASQ-14b" or str(row.get("chunk_id", "")).startswith("bioasq_"):
                bioasq_snippet_chunk_ids.add(str(row.get("chunk_id")))
            else:
                pm = str(row.get("pmid") or "").strip()
                if pm:
                    pubmed_pmids_in_corpus.add(pm)

    tracks: dict[str, list[dict[str, float]]] = {
        "hybrid_crossencoder_full_corpus_WITH_SNIPPETS": [],
        "hybrid_pubmed_only_INDEPENDENT": [],
        "hybrid_crossencoder_pubmed_only_INDEPENDENT": [],
    }

    for item in qa_set:
        q = item["question"]
        gt = set(item["ground_truth_pmids"])

        # Track 1: Hybrid + MedCPT CrossEncoder on full corpus (includes BioASQ snippets)
        reranked_full = pipe.retrieve_and_rerank(query=q, method="hybrid", retrieve_k=20, rerank_top_k=10)
        pmids_full = _dedup_pmids(reranked_full)
        tracks["hybrid_crossencoder_full_corpus_WITH_SNIPPETS"].append(_score_pmids(pmids_full, gt))

        # Track 2 & 3: Strict PubMed-only (filter out BioASQ-14b snippet chunks)
        raw_cands = pipe.retrieve(query=q, method="hybrid", top_k=50)
        pubmed_cands = [
            c for c in raw_cands
            if str(c.get("chunk_id", "")) not in bioasq_snippet_chunk_ids
            and not str(c.get("chunk_id", "")).startswith("bioasq_")
        ]
        pmids_pub_hybrid = _dedup_pmids(pubmed_cands[:10])
        tracks["hybrid_pubmed_only_INDEPENDENT"].append(_score_pmids(pmids_pub_hybrid, gt))

        pubmed_reranked = rerank_biomedical(query=q, candidates=pubmed_cands[:20], top_k=10) if pubmed_cands else []
        pmids_pub_rerank = _dedup_pmids(pubmed_reranked)
        tracks["hybrid_crossencoder_pubmed_only_INDEPENDENT"].append(_score_pmids(pmids_pub_rerank, gt))

    summary: dict[str, Any] = {}
    for name, rows in tracks.items():
        n = len(rows)
        keys = rows[0].keys() if rows else []
        summary[name] = {k: round(sum(r[k] for r in rows) / n, 4) for k in keys} if n > 0 else {}

    all_gt_pmids = {p for item in qa_set for p in item["ground_truth_pmids"]}
    return {
        "evaluated_queries": len(qa_set),
        "total_unique_gt_pmids": len(all_gt_pmids),
        "gt_pmids_present_in_pubmed_only_corpus": len(all_gt_pmids & pubmed_pmids_in_corpus),
        "metrics": summary,
    }


def _dedup_pmids(chunks: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for c in chunks:
        ident = str(c.get("pmid") or c.get("document_id") or "").strip()
        if ident and ident not in seen:
            seen.add(ident)
            out.append(ident)
    return out


def _score_pmids(retrieved: list[str], gt: set[str]) -> dict[str, float]:
    return {
        "recall@5": calculate_recall_at_k(retrieved, gt, k=5),
        "recall@10": calculate_recall_at_k(retrieved, gt, k=10),
        "precision@5": calculate_precision_at_k(retrieved, gt, k=5),
        "precision@10": calculate_precision_at_k(retrieved, gt, k=10),
        "mrr": calculate_mrr(retrieved, gt, max_k=10),
        "ndcg@5": calculate_ndcg_at_k(retrieved, gt, k=5),
        "ndcg@10": calculate_ndcg_at_k(retrieved, gt, k=10),
    }


def probe_medical_comparative_baseline() -> list[dict[str, Any]]:
    """Run baseline MedicalPipeline.get_evidence on representative clinical & comparative queries."""
    pipe = MedicalPipeline(backend_root=BACKEND_ROOT)
    pipe.load_indexes()
    queries = [
        ("What is the difference between heart failure and cardiac arrest?", "heart failure", "cardiac arrest"),
        ("Compare type 1 diabetes and type 2 diabetes", "type 1 diabetes", "type 2 diabetes"),
        ("How does stroke differ from transient ischemic attack?", "stroke", "transient ischemic attack"),
    ]
    results: list[dict[str, Any]] = []
    for q, e1, e2 in queries:
        is_comp, dec_e1, dec_e2, sub_qs = decompose_comparative_query(q)
        ev = pipe.get_evidence(query=q, method="hybrid", retrieve_k=20, rerank_top_k=5)
        e1_hits = 0
        e2_hits = 0
        stub_hits = 0
        titles: list[str] = []
        for c in ev:
            txt = (str(c.get("title", "")) + " " + str(c.get("snippet", ""))).lower()
            titles.append(str(c.get("title", "")))
            if e1.lower() in txt:
                e1_hits += 1
            if e2.lower() in txt:
                e2_hits += 1
            if is_stub_link_chunk(str(c.get("snippet", ""))):
                stub_hits += 1
        results.append(
            {
                "query": q,
                "decomposed": is_comp,
                "detected_entities": [dec_e1, dec_e2],
                "sub_query_count": len(sub_qs),
                "evidence_count": len(ev),
                "entity1_coverage_passages": e1_hits,
                "entity2_coverage_passages": e2_hits,
                "stub_passages_selected": stub_hits,
                "top_titles": titles,
            }
        )
    return results


def main() -> None:
    t0 = time.perf_counter()
    settings = get_settings()

    # Load existing manifests safely
    med_idx_manifest = json.loads(
        (BACKEND_ROOT / "storage" / "indexes" / "medical" / "index_manifest.json").read_text(encoding="utf-8")
    )
    bio_idx_manifest = json.loads(
        (BACKEND_ROOT / "storage" / "indexes" / "biomedical" / "index_manifest.json").read_text(encoding="utf-8")
    )
    med_doc_manifest = json.loads(
        (BACKEND_ROOT / "data" / "processed" / "medical" / "medical_manifest.json").read_text(encoding="utf-8")
    )
    bio_doc_manifest = json.loads(
        (BACKEND_ROOT / "data" / "processed" / "biomedical" / "biomedical_manifest.json").read_text(encoding="utf-8")
    )
    mednli_manifest = json.loads(
        (BACKEND_ROOT / "storage" / "models" / "medical" / "modernbert-base-mednli" / "model_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    bionli_meta = json.loads(
        (BACKEND_ROOT / "storage" / "models" / "biomedical" / "bionli" / "biomedbert-bionli" / "training_meta.json").read_text(
            encoding="utf-8"
        )
    )
    human_status = json.loads(
        (
            BACKEND_ROOT
            / "research"
            / "experiments"
            / "phase5_3_human_annotation"
            / "reviewer_collection"
            / "annotation_collection_status.json"
        ).read_text(encoding="utf-8")
    )
    calib_status = json.loads(
        (
            BACKEND_ROOT
            / "research"
            / "experiments"
            / "phase5_5_calibration"
            / "phase5_5_calibration_readiness_report.json"
        ).read_text(encoding="utf-8")
    )

    # Provider summary (sanitized: no secrets)
    llm_summary = get_provider_manager(settings).get_llm_generation_summary()

    # Run retrieval baselines
    bio_bm25_dense_hybrid = run_biomedical_retrieval_benchmark(backend_root=BACKEND_ROOT, top_k_eval=10)
    bio_rerank_and_pubmed = evaluate_biomedical_with_reranker_and_pubmed_only()
    med_eval_status = get_medical_evaluation_status()
    med_comparative_probes = probe_medical_comparative_baseline()

    # Check MedNLI raw files availability
    mednli_raw_dir = BACKEND_ROOT / "data" / "raw" / "verification" / "medical" / "mednli"
    mednli_files_present = [
        f for f in ["mli_train_v1.jsonl", "mli_dev_v1.jsonl", "mli_test_v1.jsonl"] if (mednli_raw_dir / f).exists()
    ]

    prompt_hashes = {
        "MEDICAL_RAG_SYSTEM_PROMPT_sha256": _sha256_text(MEDICAL_RAG_SYSTEM_PROMPT),
        "BIOMEDICAL_RAG_SYSTEM_PROMPT_sha256": _sha256_text(BIOMEDICAL_RAG_SYSTEM_PROMPT),
        "MIXED_RAG_SYSTEM_PROMPT_sha256": _sha256_text(MIXED_RAG_SYSTEM_PROMPT),
        "build_grounded_user_prompt_sample_sha256": _sha256_text(
            build_grounded_user_prompt("[S1] sample", "sample question")
        ),
    }

    timestamp = datetime.now(UTC).isoformat()

    evaluation_manifest = {
        "schema_version": "1.0.0",
        "phase": "step_0_baseline",
        "generated_at_utc": timestamp,
        "models": {
            "medical_embedding": med_idx_manifest["embedding_model"],
            "biomedical_embedding": bio_idx_manifest["embedding_model"],
            "medical_reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "biomedical_reranker": "ncbi/MedCPT-Cross-Encoder",
            "medical_nli": {
                "model_id": mednli_manifest["model_id"],
                "backend": settings.MEDICAL_NLI_BACKEND,
                "device": settings.MEDICAL_NLI_DEVICE,
                "checkpoint_sha256": mednli_manifest["files"]["model.safetensors"]["sha256"],
                "calibrated": False,
            },
            "biomedical_nli": {
                "model_id": settings.BIOMEDICAL_NLI_MODEL_ID,
                "base_model_id": bionli_meta["model_id"],
                "backend": settings.BIOMEDICAL_NLI_BACKEND,
                "device": settings.BIOMEDICAL_NLI_DEVICE,
                "checkpoint_sha256": _sha256_file(
                    BACKEND_ROOT / "storage" / "models" / "biomedical" / "bionli" / "biomedbert-bionli" / "model.safetensors"
                ),
                "calibrated": False,
            },
        },
        "datasets": {
            "medical_documents": {
                "path": "data/processed/medical/medical_documents.jsonl",
                "count": med_doc_manifest["details"]["doc_count"],
                "unique_documents": med_idx_manifest["unique_document_count"],
                "chunks": med_idx_manifest["chunk_count"],
                "sha256": med_doc_manifest["sha256_checksum"],
            },
            "biomedical_documents": {
                "path": "data/processed/biomedical/biomedical_documents.jsonl",
                "count": bio_doc_manifest["details"]["doc_count"],
                "unique_documents": bio_idx_manifest["unique_document_count"],
                "chunks": bio_idx_manifest["chunk_count"],
                "sha256": bio_doc_manifest["sha256_checksum"],
            },
            "mednli_raw_files_present": mednli_files_present,
        },
        "retrieval_settings": {
            "rrf_k": 60,
            "hybrid_candidate_multiplier": 4,
            "default_retrieve_k": 20,
            "default_rerank_top_k": 5,
            "chunk_size": med_idx_manifest["chunk_size"],
            "chunk_overlap": med_idx_manifest["chunk_overlap"],
            "evidence_token_budget_single": 1500,
            "evidence_token_budget_mixed": 2000,
        },
        "llm_provider_config_sanitized": {
            "primary_provider": llm_summary["primary_provider"],
            "external_generation_enabled": llm_summary["external_generation_enabled"],
            "fallback_enabled": llm_summary["fallback_enabled"],
            "fallback_order": llm_summary["fallback_order"],
            "configured_providers": llm_summary["configured_providers"],
            "provider_models": {p["provider"]: p["model"] for p in llm_summary["providers"]},
        },
        "prompt_hashes": prompt_hashes,
    }

    baseline_report = {
        "schema_version": "1.0.0",
        "phase": "step_0_baseline",
        "generated_at_utc": timestamp,
        "duration_seconds": round(time.perf_counter() - t0, 2),
        "architecture_audit": {
            "medical_pipeline": "MedicalPipeline (BM25 + FAISS MiniLM-L6-v2 + RRF k=60 + ms-marco-MiniLM-L-6-v2 + comparative decomposition + evidence selector)",
            "biomedical_pipeline": "BiomedicalPipeline (BM25 + FAISS MiniLM-L6-v2 + RRF k=60 + ncbi/MedCPT-Cross-Encoder + evidence selector)",
            "mixed_pipeline": "MixedPipeline (parallel domain-isolated pipelines + interleaved evidence + dual verification routing)",
            "llm_providers_supported": [p["provider"] for p in llm_summary["providers"]],
            "llm_providers_configured": llm_summary["configured_providers"],
            "primary_provider": llm_summary["primary_provider"],
            "fallback_order": llm_summary["fallback_order"],
            "verification_architecture": {
                "evidence_meta_filter": "Rule-based evidence-coverage vs factual claim separation -> NOT_EVALUATED",
                "medical_nli": "ModernBERT-MedNLI (3-class: entailment, neutral, contradiction), CPU",
                "biomedical_nli": "BioNLI-BiomedBERT (binary: 0=INCONSISTENT, 1=CONSISTENT), CPU + Phase 5.2F 6-category applicability & parent aggregation",
                "calibration_policy": {"calibrated": False, "calibration_status": "not_calibrated", "confidence": None},
            },
        },
        "retrieval_baseline": {
            "medical": med_eval_status,
            "medical_comparative_probes": med_comparative_probes,
            "biomedical_with_bioasq_snippets_NON_INDEPENDENT": bio_bm25_dense_hybrid["summary_metrics"],
            "biomedical_additional_tracks": bio_rerank_and_pubmed,
        },
        "nli_baseline": {
            "biomedical_bionli_dev_balanced_N12806": {
                "note": "Dev split used for Phase 5.2C checkpoint selection; not an independent held-out test set.",
                "macro_f1": bionli_meta["metrics"]["macro_f1"],
                "balanced_accuracy": bionli_meta["metrics"]["balanced_accuracy"],
                "accuracy": bionli_meta["metrics"]["accuracy"],
                "mcc": bionli_meta["metrics"]["mcc"],
                "roc_auc": bionli_meta["metrics"]["roc_auc"],
                "pr_auc": bionli_meta["metrics"]["pr_auc"],
                "confusion_matrix": bionli_meta["metrics"]["confusion_matrix"],
                "weak_subgroups": {
                    k: v
                    for k, v in bionli_meta["metrics"]["subgroups"].items()
                    if v["accuracy_pct"] < 75.0
                },
            },
            "medical_mednli_heldout": {
                "status": "NOT EVALUATED" if not mednli_files_present else "AVAILABLE",
                "reason": "Credentialed PhysioNet MedNLI raw files are absent locally (access-restricted).",
            },
        },
        "human_annotation_and_calibration_baseline": {
            "human_annotation_status": human_status["human_annotation_status"],
            "annotations_received": human_status["annotations_received_count"],
            "total_expected": human_status["total_expected_annotations"],
            "inter_annotator_agreement_status": human_status["inter_annotator_agreement_status"],
            "calibration_readiness": calib_status["calibration_readiness"],
            "calibrated": calib_status["calibrated"],
            "confidence": calib_status["confidence"],
        },
        "identified_improvement_targets": [
            "Corpus audit: 16,407 Medical docs (only 11,721 unique) indicate ~4,686 duplicate/repeated records and MedQuAD URL-only referral stubs entering chunks.",
            "Independent PubMed-only Biomedical Retrieval Recall@10 is 0.0000 because none of the 116 BioASQ ground-truth PMIDs are present in PubMed-NCBI abstracts (only self-referential BioASQ snippets exist).",
            "BiomedicalPipeline lacks comparative/multi-part query decomposition, biomedical abbreviation/synonym normalization, and entity-balanced evidence selection.",
            "MedQuAD has no multi-document qrels; need an independent clinical & biomedical retrieval/answer benchmark with verifiable relevance judgments without fabricating labels.",
            "Generation prompts and comparative synthesis need structured multi-passage comparative checks without altering provider chain or citation rules.",
            "Claim-level verification needs explicit error analysis on sentence boundaries, citation inheritance, numeric/negation sensitivity, and parent-document truncation."
        ],
    }

    (OUT_DIR / "evaluation_manifest.json").write_text(json.dumps(evaluation_manifest, indent=2), encoding="utf-8")
    (OUT_DIR / "baseline_report.json").write_text(json.dumps(baseline_report, indent=2), encoding="utf-8")

    # Build Markdown baseline report
    bio_sum = bio_bm25_dense_hybrid["summary_metrics"]
    bio_extra = bio_rerank_and_pubmed["metrics"]
    md = [
        "# Evidentara — Step 0 Initial System Audit & Reproducible Baseline",
        "",
        f"**Generated:** `{timestamp}`  ",
        f"**Runtime Audit Duration:** `{baseline_report['duration_seconds']}s`  ",
        "**Checkpoints/Datasets Modified:** None (strict read-only baseline)",
        "",
        "## 1. Architecture & Configuration Inventory",
        f"- **Medical Retrieval Pipeline:** {baseline_report['architecture_audit']['medical_pipeline']}",
        f"- **Biomedical Retrieval Pipeline:** {baseline_report['architecture_audit']['biomedical_pipeline']}",
        f"- **Mixed-Domain Orchestration:** {baseline_report['architecture_audit']['mixed_pipeline']}",
        f"- **External LLM Providers Supported (7):** `{', '.join(llm_summary['providers'][i]['provider'] for i in range(len(llm_summary['providers'])))}`",
        f"- **Providers Currently Configured ({len(llm_summary['configured_providers'])}/7):** `{', '.join(llm_summary['configured_providers'])}`",
        f"- **Primary Provider & Model:** `{llm_summary['primary_provider']}` (`{evaluation_manifest['llm_provider_config_sanitized']['provider_models'][llm_summary['primary_provider']]}`)",
        f"- **Fallback Chain:** `{' -> '.join(llm_summary['fallback_order'])}` (`fallback_enabled={llm_summary['fallback_enabled']}`)",
        f"- **Medical NLI:** `{settings.MEDICAL_NLI_MODEL_ID}` (`backend={settings.MEDICAL_NLI_BACKEND}`, `device={settings.MEDICAL_NLI_DEVICE}`, `calibrated=False`)",
        f"- **Biomedical NLI:** `{settings.BIOMEDICAL_NLI_MODEL_ID}` (`backend={settings.BIOMEDICAL_NLI_BACKEND}`, `device={settings.BIOMEDICAL_NLI_DEVICE}`, `calibrated=False`)",
        "",
        "## 2. Corpus & Index Baseline",
        f"- **Medical Processed Documents:** `{med_doc_manifest['details']['doc_count']}` rows (`{med_idx_manifest['unique_document_count']}` unique, `{med_idx_manifest['chunk_count']}` chunks)",
        f"- **Biomedical Processed Documents:** `{bio_doc_manifest['details']['doc_count']}` rows (`{bio_idx_manifest['unique_document_count']}` unique, `{bio_idx_manifest['chunk_count']}` chunks: 93 BioASQ-14b snippets + 495 PubMed-NCBI abstracts)",
        f"- **Chunking Config:** `chunk_size={med_idx_manifest['chunk_size']}`, `chunk_overlap={med_idx_manifest['chunk_overlap']}`",
        "",
        "## 3. Baseline Retrieval Metrics",
        "### A. Biomedical Retrieval — Self-Referential Full Corpus (INCLUDES BioASQ Snippets, N=8 queries)",
        "> [!WARNING]",
        "> Because the 93 BioASQ snippet chunks already reside in the index, scores below reflect snippet self-retrieval rather than independent literature retrieval.",
        "",
        "| Method | Recall@5 | Recall@10 | Precision@5 | MRR | nDCG@5 | nDCG@10 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ["bm25", "dense", "hybrid"]:
        s = bio_sum[m]
        md.append(f"| `{m}` | {s['recall@5']:.4f} | {s['recall@10']:.4f} | {s['precision@5']:.4f} | {s['mrr']:.4f} | {s['ndcg@5']:.4f} | {s['ndcg@10']:.4f} |")
    s_ce = bio_extra["hybrid_crossencoder_full_corpus_WITH_SNIPPETS"]
    md.append(f"| `hybrid + MedCPT` | {s_ce['recall@5']:.4f} | {s_ce['recall@10']:.4f} | {s_ce['precision@5']:.4f} | {s_ce['mrr']:.4f} | {s_ce['ndcg@5']:.4f} | {s_ce['ndcg@10']:.4f} |")

    s_pub_h = bio_extra["hybrid_pubmed_only_INDEPENDENT"]
    s_pub_ce = bio_extra["hybrid_crossencoder_pubmed_only_INDEPENDENT"]
    md.extend([
        "",
        "### B. Biomedical Retrieval — Independent PubMed-Only Track (BioASQ Snippets Excluded, N=8 queries)",
        f"- Ground-truth BioASQ PMIDs present in `PubMed-NCBI` abstracts: **{bio_rerank_and_pubmed['gt_pmids_present_in_pubmed_only_corpus']} / {bio_rerank_and_pubmed['total_unique_gt_pmids']}**",
        "",
        "| Method | Recall@5 | Recall@10 | Precision@5 | MRR | nDCG@5 | nDCG@10 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `hybrid (PubMed-only)` | {s_pub_h['recall@5']:.4f} | {s_pub_h['recall@10']:.4f} | {s_pub_h['precision@5']:.4f} | {s_pub_h['mrr']:.4f} | {s_pub_h['ndcg@5']:.4f} | {s_pub_h['ndcg@10']:.4f} |",
        f"| `hybrid + MedCPT (PubMed-only)` | {s_pub_ce['recall@5']:.4f} | {s_pub_ce['recall@10']:.4f} | {s_pub_ce['precision@5']:.4f} | {s_pub_ce['mrr']:.4f} | {s_pub_ce['ndcg@5']:.4f} | {s_pub_ce['ndcg@10']:.4f} |",
        "",
        "### C. Medical Retrieval Status & Comparative Probes",
        f"- **Medical Multi-Document Retrieval Benchmark Status:** `{med_eval_status['status']}` — {med_eval_status['reason']}",
        "",
        "| Comparative Probe Query | Decomposed | Entities Covered (E1 / E2) | Stub Chunks |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for cp in med_comparative_probes:
        md.append(f"| {cp['query']} | `{cp['decomposed']}` | {cp['entity1_coverage_passages']} / {cp['entity2_coverage_passages']} | {cp['stub_passages_selected']} |")

    md.extend([
        "",
        "## 4. Verification, Human Annotation & Calibration Baseline",
        f"- **BioNLI-BiomedBERT (Balanced Dev N=12,806, model-selection split):** Macro-F1 `{bionli_meta['metrics']['macro_f1']}`, Balanced Acc `{bionli_meta['metrics']['balanced_accuracy']}`, MCC `{bionli_meta['metrics']['mcc']}`, ROC-AUC `{bionli_meta['metrics']['roc_auc']}`.",
        f"- **BioNLI Known Weak Subgroups (<75% accuracy):** {', '.join(f'`{k}` ({v['accuracy_pct']}%, N={v['support']})' for k, v in baseline_report['nli_baseline']['biomedical_bionli_dev_balanced_N12806']['weak_subgroups'].items())}",
        f"- **ModernBERT-MedNLI Held-Out Eval:** `{baseline_report['nli_baseline']['medical_mednli_heldout']['status']}` ({baseline_report['nli_baseline']['medical_mednli_heldout']['reason']})",
        f"- **Human Annotations:** `{human_status['annotations_received_count']} / {human_status['total_expected_annotations']}` (`{human_status['human_annotation_status']}`)",
        f"- **Calibration Readiness:** `{calib_status['calibration_readiness']}` (`calibrated={calib_status['calibrated']}`, `confidence={calib_status['confidence']}`)",
        "",
        "## 5. Measurable Problems Identified for Steps 1–6",
    ])
    for idx, prob in enumerate(baseline_report["identified_improvement_targets"], start=1):
        md.append(f"{idx}. {prob}")

    (OUT_DIR / "baseline_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("PHASE0_OK", json.dumps(bio_bm25_dense_hybrid["summary_metrics"], indent=2))
    print("PUBMED_ONLY:", json.dumps(bio_rerank_and_pubmed, indent=2))


if __name__ == "__main__":
    main()
