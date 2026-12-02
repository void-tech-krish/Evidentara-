"""Prepare Phase 5.3 Human Expert Annotation Pilot Dataset, Templates & Restricted Sidecar.

Constructs a deterministic, stratified 200-pair pilot dataset from authentic Evidentara
biomedical records:
- Pool A (N=80): Evidentara BiomedicalPipeline (BioASQ-14b + PubMed-NCBI) with 0% overlap
  against BioNLI train and dev PMIDs.
- Pool B (N=120): Phase 5.2D BioNLI dev evaluation audit pairs (1 pair per unique PMID,
  0% BioNLI train PMID overlap) stratified across correct/FP/FN and perturbation strata.

Strictly excludes all model predictions, probabilities, and Phase 5.2D correctness tags
from annotator-facing templates, storing them only in restricted_evaluation_sidecar.jsonl.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.pipelines.biomedical_pipeline import BiomedicalPipeline
from app.verification.biomedical_verifier import BiomedicalVerifier
from app.verification.claim_extractor import ClaimExtractor
from app.verification.human_annotation import (
    ADJUDICATION_TEMPLATE_COLUMNS,
    ANNOTATION_GUIDELINE_VERSION,
    ANNOTATOR_TEMPLATE_COLUMNS,
    EVIDENCE_SUPPORT_LABELS,
    PRIMARY_LABELS,
    build_annotator_package,
    compute_lexical_overlap,
    normalize_ws,
    write_csv_rows,
    write_jsonl_rows,
)
from app.verification.models.biomedical_nli_model import get_biomedical_nli_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("prepare_phase5_3")

SAMPLING_SEED = 42
SHUFFLE_SEED_A = 101
SHUFFLE_SEED_B = 202

TARGET_POOL_A = 80
TARGET_POOL_B = 120

OUT_DIR = Path("backend/research/experiments/phase5_3_human_annotation")
RAW_BIONLI_DIR = Path("backend/data/raw/verification/biomedical/bionli/official_data/balanced")
BIOMED_DOCS_PATH = Path("backend/data/processed/biomedical/biomedical_documents.jsonl")
BIOMED_QA_PATH = Path("backend/data/processed/biomedical/biomedical_qa.jsonl")
PHASE5_2D_PREDS_PATH = Path("backend/research/experiments/results/phase5_2d/prediction_results.jsonl")


def _score_bucket(prob_consistent: float) -> str:
    if prob_consistent < 0.3:
        return "low_score_lt_0.3"
    if prob_consistent <= 0.7:
        return "borderline_0.3_to_0.7"
    return "high_score_gt_0.7"


def _overlap_bucket(overlap: float) -> str:
    return "high_overlap_ge_0.35" if overlap >= 0.35 else "low_overlap_lt_0.35"


def _make_pair_id(pool_tag: str, pmid: str, evidence_id: str, claim_text: str) -> str:
    digest = hashlib.sha256(f"{pool_tag}|{pmid}|{evidence_id}|{claim_text}".encode()).hexdigest()[:10]
    return f"hum_{pool_tag}_{pmid}_{digest}"


def build_pool_a_candidates(
    bionli_train_pmids: set[str],
    bionli_dev_pmids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Generate authentic Evidentara RAG (evidence, claim) candidates from BioASQ + PubMed corpus."""
    logger.info("Building Pool A candidates from BiomedicalPipeline + BioASQ QA...")
    docs = [json.loads(line) for line in open(BIOMED_DOCS_PATH, encoding="utf-8")]
    doc_by_text: dict[str, dict[str, Any]] = {}
    for d in docs:
        doc_by_text[normalize_ws(d["text"])] = d

    qas = [json.loads(line) for line in open(BIOMED_QA_PATH, encoding="utf-8")]
    extractor = ClaimExtractor()
    pipeline = BiomedicalPipeline()
    bionli_model = get_biomedical_nli_model()
    heuristic = BiomedicalVerifier(backend="heuristic")

    bionli_all_pmids = bionli_train_pmids | bionli_dev_pmids

    raw_candidates: list[dict[str, Any]] = []
    seen_pair_keys: set[tuple[str, str]] = set()
    exclusion_counts = {
        "excluded_missing_pmid_or_text": 0,
        "excluded_bionli_overlap": 0,
        "excluded_duplicate_pair": 0,
    }

    for q_idx, qa in enumerate(qas, start=1):
        claims = extractor.extract_claims(qa["ideal_answer"], domain="biomedical")
        retrieved = pipeline.retrieve_and_rerank(
            query=qa["question"],
            method="hybrid",
            retrieve_k=40,
            rerank_top_k=20,
            device="cpu",
        )
        for c_idx, claim in enumerate(claims, start=1):
            claim_text = normalize_ws(claim.claim_text)
            if not claim_text:
                continue
            claim_id = f"{qa['record_id']}_c{c_idx}"

            for r_rank, ret in enumerate(retrieved, start=1):
                ev_text = normalize_ws(ret.get("text") or ret.get("snippet") or "")
                pmid = str(ret.get("pmid") or "").strip()
                if not ev_text or not pmid:
                    exclusion_counts["excluded_missing_pmid_or_text"] += 1
                    continue

                if pmid in bionli_all_pmids:
                    exclusion_counts["excluded_bionli_overlap"] += 1
                    continue

                dedup_key = (ev_text, claim_text)
                if dedup_key in seen_pair_keys:
                    exclusion_counts["excluded_duplicate_pair"] += 1
                    continue
                seen_pair_keys.add(dedup_key)

                doc_meta = doc_by_text.get(ev_text, {})
                ev_id = str(ret.get("chunk_id") or doc_meta.get("record_id") or f"chunk_{q_idx}_{r_rank}")
                src_ds = str(doc_meta.get("source_dataset") or ret.get("source_dataset") or "BioASQ-PubMed")
                overlap = compute_lexical_overlap(ev_text, claim_text)

                raw_candidates.append(
                    {
                        "pair_id": _make_pair_id("rag", pmid, ev_id, claim_text),
                        "corpus_pool": "independent_rag_corpus",
                        "source_dataset": src_ds,
                        "pmid": pmid,
                        "evidence_id": ev_id,
                        "claim_id": claim_id,
                        "evidence_text": ev_text,
                        "atomic_claim": claim_text,
                        "domain": "biomedical",
                        "question_type": qa.get("question_type", "unknown"),
                        "subject_area": qa["question"][:90],
                        "claim_word_count": len(claim_text.split()),
                        "lexical_overlap": overlap,
                        "overlap_bucket": _overlap_bucket(overlap),
                        "retrieval_metadata": {
                            "bioasq_question_id": qa.get("metadata", {}).get("bioasq_question_id"),
                            "query": qa["question"],
                            "retrieval_method": "hybrid",
                            "rerank_rank": r_rank,
                            "reranker_score": ret.get("reranker_score"),
                            "source_url": ret.get("source_url") or doc_meta.get("source_url", ""),
                        },
                        "bionli_train_overlap": False,
                        "bionli_dev_overlap": False,
                        "eligibility_status": "eligible",
                        "exclusion_reason": None,
                    }
                )

    # Batch score Pool A with BioNLIModel strictly for stratification and restricted sidecar
    logger.info("Scoring %d Pool A candidates offline for sidecar stratification...", len(raw_candidates))
    batch_inputs = [(c["evidence_text"], c["atomic_claim"]) for c in raw_candidates]
    preds = bionli_model.predict_batch(batch_inputs)

    for cand, pred in zip(raw_candidates, preds, strict=False):
        heur_out = heuristic.verify_biomedical_claim(
            claim=cand["atomic_claim"],
            evidence=cand["evidence_text"],
            source_id=cand["pair_id"],
        )
        prob_cons = float(pred["class_probabilities"]["consistent"])
        cand["_sidecar"] = {
            "pair_id": cand["pair_id"],
            "corpus_pool": cand["corpus_pool"],
            "bionli_label": pred["label"],
            "bionli_probabilities": pred["class_probabilities"],
            "bionli_raw_logits": pred["raw_logits"],
            "bionli_score_bucket": _score_bucket(prob_cons),
            "heuristic_label": heur_out.label,
            "heuristic_status": heur_out.status,
            "phase5_2d_is_correct": None,
            "bionli_true_label": None,
            "perturbation_category": None,
        }
        cand["sampling_stratum"] = f"rag_{cand['question_type']}_{cand['overlap_bucket']}"

    return raw_candidates, exclusion_counts


def sample_pool_a(candidates: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    """Deterministically sample Pool A ensuring claim coverage, overlap diversity, and <=2 pairs/PMID."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        key = f"{c['overlap_bucket']}_{c['_sidecar']['bionli_label']}"
        by_stratum.setdefault(key, []).append(c)

    for items in by_stratum.values():
        items.sort(key=lambda x: x["pair_id"])
        rng.shuffle(items)

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    pmid_counts: dict[str, int] = {}

    # Round-robin across strata with strict max 2 per PMID
    stratum_keys = sorted(by_stratum.keys())
    idx_map = dict.fromkeys(stratum_keys, 0)

    while len(selected) < target:
        progressed = False
        for k in stratum_keys:
            if len(selected) >= target:
                break
            items = by_stratum[k]
            while idx_map[k] < len(items):
                cand = items[idx_map[k]]
                idx_map[k] += 1
                pid = cand["pair_id"]
                pmid = cand["pmid"]
                if pid in selected_ids or pmid_counts.get(pmid, 0) >= 2:
                    continue
                cand["sampling_seed"] = seed
                selected.append(cand)
                selected_ids.add(pid)
                pmid_counts[pmid] = pmid_counts.get(pmid, 0) + 1
                progressed = True
                break
        if not progressed:
            break

    return selected


def sample_pool_b(
    bionli_train_pmids: set[str],
    target: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample diverse Phase 5.2D dev audit records with strictly 1 pair per unique PMID."""
    logger.info("Building Pool B stratified audit sample from Phase 5.2D predictions + full dev CSV...")
    dev_df = pd.read_csv(RAW_BIONLI_DIR / "dev_balanced.csv")
    preds = [json.loads(line) for line in open(PHASE5_2D_PREDS_PATH, encoding="utf-8")]
    assert len(dev_df) == len(preds), "dev_balanced.csv and Phase 5.2D predictions count mismatch!"

    heuristic = BiomedicalVerifier(backend="heuristic")
    rng = random.Random(seed)

    buckets: dict[str, list[dict[str, Any]]] = {
        "audit_correct_consistent": [],
        "audit_correct_inconsistent": [],
        "audit_false_positive": [],
        "audit_false_negative": [],
    }
    exclusion_counts = {"excluded_train_pmid_overlap": 0, "excluded_empty": 0}

    for idx, ((_, row), pred_rec) in enumerate(zip(dev_df.iterrows(), preds, strict=False)):
        pmid = str(row["pmid"]).strip()
        if pmid in bionli_train_pmids:
            exclusion_counts["excluded_train_pmid_overlap"] += 1
            continue

        ev_text = normalize_ws(str(row["supp_set"]))
        claim_text = normalize_ws(str(row["conclusion"]))
        if not ev_text or not claim_text:
            exclusion_counts["excluded_empty"] += 1
            continue

        true_label = int(pred_rec["true_label"])
        pred_label = int(pred_rec["predicted_label"])
        is_correct = bool(pred_rec["is_correct"])
        cat = str(pred_rec["perturbation_category"])
        prob_cons = float(pred_rec["uncalibrated_probabilities"][1])
        overlap = compute_lexical_overlap(ev_text, claim_text)

        if is_correct and true_label == 1:
            stratum = "audit_correct_consistent"
        elif is_correct and true_label == 0:
            stratum = "audit_correct_inconsistent"
        elif not is_correct and true_label == 0:
            stratum = "audit_false_positive"
        else:
            stratum = "audit_false_negative"

        buckets[stratum].append(
            {
                "row_idx": idx,
                "pmid": pmid,
                "example_id": str(pred_rec["example_id"]),
                "evidence_text": ev_text,
                "atomic_claim": claim_text,
                "lexical_overlap": overlap,
                "overlap_bucket": _overlap_bucket(overlap),
                "stratum": stratum,
                "cat": cat,
                "true_label": true_label,
                "pred_label": pred_label,
                "is_correct": is_correct,
                "prob_cons": prob_cons,
                "probs": pred_rec["uncalibrated_probabilities"],
                "raw_logits": pred_rec["raw_logits"],
                "token_count": int(pred_rec.get("token_count", 0)),
                "is_truncated": bool(pred_rec.get("is_truncated", False)),
            }
        )

    quotas = {
        "audit_correct_consistent": 25,
        "audit_correct_inconsistent": 35,
        "audit_false_positive": 35,
        "audit_false_negative": 25,
    }
    assert sum(quotas.values()) == target

    selected_pairs: list[dict[str, Any]] = []
    used_pmids: set[str] = set()

    for stratum_name, quota in quotas.items():
        items = buckets[stratum_name]
        # Sub-stratify by (perturbation_category, score_bucket) for broad diversity
        sub_groups: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            sub_key = f"{item['cat']}|{_score_bucket(item['prob_cons'])}"
            sub_groups.setdefault(sub_key, []).append(item)

        for sub_list in sub_groups.values():
            sub_list.sort(key=lambda x: x["example_id"])
            rng.shuffle(sub_list)

        sub_keys = sorted(sub_groups.keys())
        rng.shuffle(sub_keys)
        sub_idx = dict.fromkeys(sub_keys, 0)

        taken = 0
        while taken < quota:
            progressed = False
            for k in sub_keys:
                if taken >= quota:
                    break
                sub_list = sub_groups[k]
                while sub_idx[k] < len(sub_list):
                    item = sub_list[sub_idx[k]]
                    sub_idx[k] += 1
                    if item["pmid"] in used_pmids:
                        continue
                    used_pmids.add(item["pmid"])
                    pair_id = _make_pair_id("bionli", item["pmid"], item["example_id"], item["atomic_claim"])
                    heur_out = heuristic.verify_biomedical_claim(
                        claim=item["atomic_claim"],
                        evidence=item["evidence_text"],
                        source_id=pair_id,
                    )
                    pair_rec = {
                        "pair_id": pair_id,
                        "corpus_pool": "phase5_2d_dev_audit",
                        "source_dataset": "BioNLI-Balanced-Dev",
                        "pmid": item["pmid"],
                        "evidence_id": f"bionli_dev_pmid_{item['pmid']}",
                        "claim_id": item["example_id"],
                        "evidence_text": item["evidence_text"],
                        "atomic_claim": item["atomic_claim"],
                        "domain": "biomedical",
                        "question_type": "mechanistic_conclusion",
                        "subject_area": "biomedical_literature_abstract",
                        "claim_word_count": len(item["atomic_claim"].split()),
                        "lexical_overlap": item["lexical_overlap"],
                        "overlap_bucket": item["overlap_bucket"],
                        "retrieval_metadata": {
                            "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{item['pmid']}/",
                            "token_count": item["token_count"],
                            "is_truncated_at_512": item["is_truncated"],
                        },
                        "sampling_stratum": stratum_name,
                        "sampling_seed": seed,
                        "bionli_train_overlap": False,
                        "bionli_dev_overlap": True,
                        "eligibility_status": "eligible",
                        "exclusion_reason": None,
                        "_sidecar": {
                            "pair_id": pair_id,
                            "corpus_pool": "phase5_2d_dev_audit",
                            "bionli_label": "CONSISTENT" if item["pred_label"] == 1 else "INCONSISTENT",
                            "bionli_probabilities": {
                                "inconsistent": item["probs"][0],
                                "consistent": item["probs"][1],
                            },
                            "bionli_raw_logits": item["raw_logits"],
                            "bionli_score_bucket": _score_bucket(item["prob_cons"]),
                            "heuristic_label": heur_out.label,
                            "heuristic_status": heur_out.status,
                            "phase5_2d_is_correct": item["is_correct"],
                            "bionli_true_label": "CONSISTENT" if item["true_label"] == 1 else "INCONSISTENT",
                            "perturbation_category": item["cat"],
                        },
                    }
                    selected_pairs.append(pair_rec)
                    taken += 1
                    progressed = True
                    break
            if not progressed:
                break

    return selected_pairs, exclusion_counts


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_pmids = set(pd.read_csv(RAW_BIONLI_DIR / "train_balanced.csv")["pmid"].astype(str))
    dev_pmids = set(pd.read_csv(RAW_BIONLI_DIR / "dev_balanced.csv")["pmid"].astype(str))

    pool_a_all, excl_a = build_pool_a_candidates(train_pmids, dev_pmids)
    pool_a_selected = sample_pool_a(pool_a_all, target=TARGET_POOL_A, seed=SAMPLING_SEED)

    pool_b_selected, excl_b = sample_pool_b(train_pmids, target=TARGET_POOL_B, seed=SAMPLING_SEED)

    all_selected = pool_a_selected + pool_b_selected
    logger.info("Sampled %d Pool A + %d Pool B = %d total eligible pairs.", len(pool_a_selected), len(pool_b_selected), len(all_selected))

    # Separate sidecar records before building annotator templates
    sidecar_rows: list[dict[str, Any]] = []
    catalog_rows: list[dict[str, Any]] = []
    for rec in all_selected:
        sidecar_rows.append(rec.pop("_sidecar"))
        catalog_rows.append(rec)

    # Write eligible_pairs_catalog.jsonl & restricted_evaluation_sidecar.jsonl
    cat_size, cat_sha = write_jsonl_rows(catalog_rows, OUT_DIR / "eligible_pairs_catalog.jsonl")
    sc_size, sc_sha = write_jsonl_rows(sidecar_rows, OUT_DIR / "restricted_evaluation_sidecar.jsonl")

    # Build independent blind packages for Annotator A & Annotator B
    pkg_a = build_annotator_package(catalog_rows, annotator_id="ANNOTATOR_A", shuffle_seed=SHUFFLE_SEED_A)
    pkg_b = build_annotator_package(catalog_rows, annotator_id="ANNOTATOR_B", shuffle_seed=SHUFFLE_SEED_B)

    a_csv_sz, a_csv_sha = write_csv_rows(pkg_a, ANNOTATOR_TEMPLATE_COLUMNS, OUT_DIR / "annotator_A_template.csv")
    a_jsonl_sz, a_jsonl_sha = write_jsonl_rows(pkg_a, OUT_DIR / "annotator_A_template.jsonl")
    b_csv_sz, b_csv_sha = write_csv_rows(pkg_b, ANNOTATOR_TEMPLATE_COLUMNS, OUT_DIR / "annotator_B_template.csv")
    b_jsonl_sz, b_jsonl_sha = write_jsonl_rows(pkg_b, OUT_DIR / "annotator_B_template.jsonl")

    # Blank adjudication template
    adj_rows = [
        {
            "pair_id": p["pair_id"],
            "pmid": p["pmid"],
            "evidence_text": p["evidence_text"],
            "atomic_claim": p["atomic_claim"],
            "annotator_a_id": "ANNOTATOR_A",
            "annotator_a_primary_label": "",
            "annotator_a_evidence_support": "",
            "annotator_a_rationale": "",
            "annotator_b_id": "ANNOTATOR_B",
            "annotator_b_primary_label": "",
            "annotator_b_evidence_support": "",
            "annotator_b_rationale": "",
            "adjudicator_id": "",
            "final_adjudicated_label": "",
            "final_evidence_support": "",
            "adjudication_rationale": "",
            "adjudicated_at": "",
            "adjudication_status": "pending_human_annotation",
        }
        for p in catalog_rows
    ]
    adj_csv_sz, adj_csv_sha = write_csv_rows(adj_rows, ADJUDICATION_TEMPLATE_COLUMNS, OUT_DIR / "adjudication_template.csv")
    adj_jsonl_sz, adj_jsonl_sha = write_jsonl_rows(adj_rows, OUT_DIR / "adjudication_template.jsonl")

    # Annotator qualification registry template (zero fabricated experts)
    registry_template = {
        "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "registry_status": "pending_expert_assignment",
        "note": "Populate only with verified real human experts prior to Phase 5.4 IAA analysis. Do not claim expert status without credential verification.",
        "annotators": [
            {
                "annotator_id": "ANNOTATOR_A",
                "academic_qualification": None,
                "biomedical_subject_expertise": None,
                "years_relevant_experience": None,
                "qualification_verified": False,
                "assigned_date": None,
                "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            },
            {
                "annotator_id": "ANNOTATOR_B",
                "academic_qualification": None,
                "biomedical_subject_expertise": None,
                "years_relevant_experience": None,
                "qualification_verified": False,
                "assigned_date": None,
                "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            },
            {
                "annotator_id": "ADJUDICATOR_1",
                "role": "senior_adjudicator",
                "academic_qualification": None,
                "biomedical_subject_expertise": None,
                "years_relevant_experience": None,
                "qualification_verified": False,
                "assigned_date": None,
                "annotation_guideline_version": ANNOTATION_GUIDELINE_VERSION,
            },
        ],
    }
    reg_path = OUT_DIR / "annotator_registry_template.json"
    reg_path.write_text(json.dumps(registry_template, indent=2), encoding="utf-8")

    # Formal JSON Schema
    schema_doc = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Evidentara Phase 5.3 Human Expert Annotation Record",
        "version": ANNOTATION_GUIDELINE_VERSION,
        "type": "object",
        "required": [
            "pair_id",
            "annotator_id",
            "annotation_guideline_version",
            "primary_label",
            "evidence_support",
            "rationale",
            "supporting_quote",
            "conflicting_quote",
            "uncertainty_reason",
            "annotated_at",
            "review_status",
        ],
        "properties": {
            "pair_id": {"type": "string", "minLength": 1},
            "annotator_id": {"type": "string", "minLength": 1},
            "annotation_guideline_version": {"const": ANNOTATION_GUIDELINE_VERSION},
            "primary_label": {"type": "string", "enum": list(PRIMARY_LABELS)},
            "evidence_support": {"type": "string", "enum": list(EVIDENCE_SUPPORT_LABELS)},
            "rationale": {"type": "string", "minLength": 10},
            "supporting_quote": {"type": "string"},
            "conflicting_quote": {"type": "string"},
            "uncertainty_reason": {"type": "string"},
            "annotated_at": {"type": "string", "format": "date-time"},
            "review_status": {"type": "string", "enum": ["pending", "completed", "needs_adjudication", "flagged"]},
        },
        "binary_evaluation_mapping_spec": {
            "CONSISTENT": "CONSISTENT",
            "INCONSISTENT": "INCONSISTENT",
            "INSUFFICIENT": "RETAIN_SEPARATE_EXCLUDE_FROM_BINARY",
            "MIXED": "RETAIN_SEPARATE_EXCLUDE_FROM_BINARY",
            "UNASSESSABLE": "RETAIN_SEPARATE_EXCLUDE_FROM_BINARY",
        },
    }
    (OUT_DIR / "annotation_schema.json").write_text(json.dumps(schema_doc, indent=2), encoding="utf-8")

    # Compute sampling statistics for manifest
    stratum_counts: dict[str, int] = {}
    pool_counts: dict[str, int] = {}
    sidecar_label_counts: dict[str, int] = {}
    sidecar_score_counts: dict[str, int] = {}
    overlap_counts: dict[str, int] = {}
    unique_pmids = {r["pmid"] for r in catalog_rows}

    for rec, sc in zip(catalog_rows, sidecar_rows, strict=False):
        stratum_counts[rec["sampling_stratum"]] = stratum_counts.get(rec["sampling_stratum"], 0) + 1
        pool_counts[rec["corpus_pool"]] = pool_counts.get(rec["corpus_pool"], 0) + 1
        overlap_counts[rec["overlap_bucket"]] = overlap_counts.get(rec["overlap_bucket"], 0) + 1
        sidecar_label_counts[sc["bionli_label"]] = sidecar_label_counts.get(sc["bionli_label"], 0) + 1
        sidecar_score_counts[sc["bionli_score_bucket"]] = sidecar_score_counts.get(sc["bionli_score_bucket"], 0) + 1

    manifest = {
        "phase": "5.3",
        "title": "Human Expert Annotation Pilot Dataset & Protocol Manifest",
        "timestamp": datetime.now(UTC).isoformat(),
        "guideline_version": ANNOTATION_GUIDELINE_VERSION,
        "human_annotation_status": "pending_human_annotation",
        "annotations_received_count": 0,
        "independently_annotated_pairs": 0,
        "missing_annotations": len(catalog_rows),
        "disagreements": 0,
        "adjudicated_pairs": 0,
        "qualified_experts_assigned": False,
        "sampling": {
            "sampling_seed": SAMPLING_SEED,
            "shuffle_seed_annotator_a": SHUFFLE_SEED_A,
            "shuffle_seed_annotator_b": SHUFFLE_SEED_B,
            "total_eligible_pairs": len(catalog_rows),
            "unique_pmids": len(unique_pmids),
            "pool_counts": pool_counts,
            "stratum_counts": dict(sorted(stratum_counts.items())),
            "lexical_overlap_counts": overlap_counts,
            "bionli_train_overlap_pairs": sum(1 for r in catalog_rows if r["bionli_train_overlap"]),
            "bionli_dev_overlap_pairs": sum(1 for r in catalog_rows if r["bionli_dev_overlap"]),
            "pool_a_candidate_pool_size": len(pool_a_all),
            "pool_a_exclusions": excl_a,
            "pool_b_exclusions": excl_b,
            "restricted_sidecar_summary": {
                "bionli_prediction_counts": sidecar_label_counts,
                "bionli_score_bucket_counts": sidecar_score_counts,
                "note": "Stored strictly in restricted_evaluation_sidecar.jsonl; excluded from annotator templates.",
            },
        },
        "artifacts": {
            "eligible_pairs_catalog.jsonl": {"size_bytes": cat_size, "sha256": cat_sha},
            "restricted_evaluation_sidecar.jsonl": {"size_bytes": sc_size, "sha256": sc_sha},
            "annotator_A_template.csv": {"size_bytes": a_csv_sz, "sha256": a_csv_sha},
            "annotator_A_template.jsonl": {"size_bytes": a_jsonl_sz, "sha256": a_jsonl_sha},
            "annotator_B_template.csv": {"size_bytes": b_csv_sz, "sha256": b_csv_sha},
            "annotator_B_template.jsonl": {"size_bytes": b_jsonl_sz, "sha256": b_jsonl_sha},
            "adjudication_template.csv": {"size_bytes": adj_csv_sz, "sha256": adj_csv_sha},
            "adjudication_template.jsonl": {"size_bytes": adj_jsonl_sz, "sha256": adj_jsonl_sha},
        },
    }
    (OUT_DIR / "annotation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Phase 5.3 manifest and templates written to %s", OUT_DIR)


if __name__ == "__main__":
    main()
