"""Claim-to-Evidence Verification Engine and Decision Policy for Evidentara Phase 5, 5.1, and 5.2E.

Orchestrates:
1. Atomic claim extraction with citation binding.
2. Citation validation against Phase 4 retrieved evidence sources.
3. Domain-specific NLI inference (MedicalVerifier vs BiomedicalVerifier).
4. Multi-source evidence aggregation, contradiction detection, and conflict identification.
5. Strict verification decision policy preserving native BioNLI binary semantics separately from 3-way MedNLI.
6. Uncalibrated-result safety guard: uncalibrated BioNLI predictions never certify evidence_verified=True.
"""

from __future__ import annotations

import time
from typing import Any

from app.core.logger import app_logger
from app.verification.applicability import (
    aggregate_parent_document_context,
    assess_context_adequacy,
    classify_biomedical_claim_applicability,
    get_biomedical_parent_chunk_map,
)
from app.verification.biomedical_verifier import BiomedicalVerifier, load_biomedical_verifier
from app.verification.claim_extractor import ClaimExtractor
from app.verification.medical_verifier import MedicalVerifier, load_medical_verifier
from app.verification.schemas import (
    ClaimItem,
    ClaimVerificationStatus,
    EvidenceSourceEvaluation,
    VerificationResponse,
)


class VerificationEngine:
    """Core verification orchestrator evaluating generated claims against cited evidence."""

    def __init__(
        self,
        medical_verifier: MedicalVerifier | None = None,
        biomedical_verifier: BiomedicalVerifier | None = None,
        parent_chunk_lookup: dict[str, list[dict[str, Any]]] | None = None,
        enable_parent_aggregation: bool = True,
    ) -> None:
        """Initialize VerificationEngine with extractor and domain verifiers."""
        self.claim_extractor = ClaimExtractor()
        self.medical_verifier = medical_verifier or load_medical_verifier()
        self.biomedical_verifier = biomedical_verifier or load_biomedical_verifier()
        self.parent_chunk_lookup = parent_chunk_lookup
        self.enable_parent_aggregation = enable_parent_aggregation

    def build_source_map(self, sources: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Index retrieved sources by explicit source_id ([S1], S1), positional fallback, and chunk_id."""
        source_map: dict[str, dict[str, Any]] = {}
        # First pass: register explicit source_ids and chunk_ids so sparse subsets never overwrite tags
        for src in sources:
            s_dict = dict(src)
            sid = str(s_dict.get("source_id") or "").strip()
            if sid:
                source_map[sid] = s_dict
                if not sid.startswith("[") and not sid.endswith("]"):
                    source_map[f"[{sid}]"] = s_dict
                else:
                    source_map[sid.strip("[]")] = s_dict
            if "chunk_id" in s_dict and s_dict["chunk_id"]:
                source_map[str(s_dict["chunk_id"])] = s_dict

        # Second pass: positional fallback only for records without an explicit source_id
        for idx, src in enumerate(sources, start=1):
            s_dict = dict(src)
            sid = str(s_dict.get("source_id") or "").strip()
            if not sid:
                num_tag = f"[S{idx}]"
                bare_tag = f"S{idx}"
                source_map.setdefault(num_tag, s_dict)
                source_map.setdefault(bare_tag, s_dict)

        return source_map

    def verify_answer_claims(
        self,
        answer: str,
        sources: list[dict[str, Any]] | str | None = None,
        domain: str = "medical",
        **kwargs: Any,
    ) -> VerificationResponse:
        """Execute end-to-end evidence verification over a generated answer.

        Supports both (answer, sources, domain) and (answer, domain, sources) call patterns.
        """
        start_time = time.perf_counter()
        clean_answer = answer.strip()

        if isinstance(sources, str):
            effective_domain = sources
            effective_sources = kwargs.get("sources") or []
        else:
            effective_domain = kwargs.get("domain", domain)
            effective_sources = sources if sources is not None else kwargs.get("sources", [])

        evidence_sources = effective_sources or []
        source_map = self.build_source_map(evidence_sources)

        extracted_claims = self.claim_extractor.extract_claims(clean_answer, domain=effective_domain)
        audit_records: list[dict[str, Any]] = []

        bio_enabled = self.biomedical_verifier.backend == "bionli_biomedbert"
        default_research_models = {
            "bionli_biomedbert": {
                "enabled": bio_enabled,
                "model_name": self.biomedical_verifier.model_name if bio_enabled else "BioNLI-BiomedBERT",
                "native_task": "binary_mechanistic_consistency",
                "label": "NOT_EVALUATED",
                "raw_logits": [],
                "uncalibrated_probabilities": {},
                "calibrated": False,
                "calibration_status": "not_calibrated",
                "status": "no_claims_evaluated" if bio_enabled else "inactive_heuristic_selected",
            }
        }

        if not extracted_claims:
            duration = round(time.perf_counter() - start_time, 4)
            return VerificationResponse(
                evidence_verified=False,
                verification_status="completed",
                claims=[],
                total_claims=0,
                supported_claim_count=0,
                unsupported_claim_count=0,
                contradicted_claim_count=0,
                conflicting_claim_count=0,
                not_evaluated_count=0,
                decision_reason="No verifiable factual claims were extracted from answer.",
                audit_trail=[],
                research_models=default_research_models,
                duration_seconds=duration,
            )

        evaluated_claims: list[ClaimItem] = []
        supported_count = 0
        unsupported_count = 0
        contradicted_count = 0
        conflicting_count = 0
        not_evaluated_count = 0
        invalid_citation_count = 0
        bionli_inconsistent_claim_count = 0
        out_of_scope_claim_count = 0
        evidence_meta_claim_count = 0
        inadequate_context_claim_count = 0
        parent_aggregation_claim_count = 0
        applicability_category_counts: dict[str, int] = {}
        used_uncalibrated_bionli = False
        bionli_per_claim_results: list[dict[str, Any]] = []

        def _process_nli_outcome(
            *,
            claim_obj: ClaimItem,
            nli_out: Any,
            sid: str,
            source_domain: str,
            source_meta: dict[str, Any],
            evidence_text: str,
            provenance_extra: dict[str, Any] | None = None,
            source_evals_list: list[EvidenceSourceEvaluation],
            contradicting_list: list[str],
            entailing_list: list[str],
            bio_cons_list: list[str],
            bio_incon_list: list[str],
            neutral_list: list[str],
            unavailable_list: list[str],
            claim_bio_list: list[dict[str, Any]],
        ) -> bool:
            nonlocal used_uncalibrated_bionli
            bionli_res = nli_out.details.get("bionli_result")
            if bionli_res and provenance_extra:
                bionli_res = {**bionli_res, **provenance_extra}
            src_research_models = {"bionli_biomedbert": bionli_res} if bionli_res else {}
            native_task = nli_out.details.get("native_task")
            latency_ms = nli_out.details.get("latency_ms")

            source_eval = EvidenceSourceEvaluation(
                source_id=sid,
                domain=source_domain,
                title=str(source_meta.get("title", "")),
                pmid=source_meta.get("pmid"),
                label=nli_out.label,
                raw_score=nli_out.raw_score,
                confidence=nli_out.confidence,
                probabilities=nli_out.probabilities,
                raw_logits=nli_out.raw_logits,
                calibrated=nli_out.calibrated,
                calibration_status=nli_out.calibration_status,
                model_name=nli_out.model_name,
                native_task=native_task,
                latency_ms=latency_ms,
                status=nli_out.status,
                snippet=evidence_text[:200] + "..." if len(evidence_text) > 200 else evidence_text,
                research_models=src_research_models,
            )
            source_evals_list.append(source_eval)

            if nli_out.status == "insufficient_input":
                neutral_list.append(sid)
            elif nli_out.status == "model_unavailable" or nli_out.label in {"model_unavailable", "not_evaluated"}:
                unavailable_list.append(sid)
                if bionli_res:
                    used_uncalibrated_bionli = True
                    claim_bio_list.append(
                        {
                            "claim_id": claim_obj.claim_id,
                            "source_id": sid,
                            "pmid": source_meta.get("pmid"),
                            **bionli_res,
                        }
                    )
            elif native_task == "binary_mechanistic_consistency":
                used_uncalibrated_bionli = True
                overlap_ratio = float(nli_out.details.get("overlap_ratio", 0.0))
                shared_entities = nli_out.details.get("shared_entities", [])
                if bionli_res:
                    claim_bio_list.append(
                        {
                            "claim_id": claim_obj.claim_id,
                            "source_id": sid,
                            "pmid": source_meta.get("pmid"),
                            **bionli_res,
                        }
                    )
                if nli_out.label == "CONSISTENT":
                    if overlap_ratio == 0.0 and not shared_entities:
                        neutral_list.append(sid)
                    else:
                        bio_cons_list.append(sid)
                elif nli_out.label == "INCONSISTENT":
                    bio_incon_list.append(sid)
                else:
                    neutral_list.append(sid)
            elif nli_out.label == "contradiction":
                contradicting_list.append(sid)
            elif nli_out.label in {"entailment", "consistent"}:
                entailing_list.append(sid)
            else:
                neutral_list.append(sid)
            return True

        for claim in extracted_claims:
            claim_citations = claim.source_ids
            source_evals: list[EvidenceSourceEvaluation] = []
            contradicting_sids: list[str] = []
            entailing_sids: list[str] = []
            bionli_consistent_sids: list[str] = []
            bionli_inconsistent_sids: list[str] = []
            neutral_sids: list[str] = []
            missing_sids: list[str] = []
            model_unavailable_sids: list[str] = []
            claim_bionli_records: list[dict[str, Any]] = []
            out_of_scope_bio = False
            inadequate_context_bio = False

            # Evidence-meta statement handling: distinguish coverage/retrieval limitation commentary
            # from testable clinical/biomedical factual claims.
            from app.verification.evidence_meta import is_evidence_meta_statement

            is_meta, meta_reason = is_evidence_meta_statement(claim.claim_text)
            if is_meta:
                claim.status = ClaimVerificationStatus.NOT_EVALUATED
                claim.label = "not_evaluated"
                claim.applicability_category = "evidence_meta"
                claim.applicability_status = "evidence_meta"
                claim.applicability_reason = meta_reason
                claim.model_name = "N/A (Evidence-Meta Statement)"
                claim.raw_score = None
                claim.raw_logits = None
                claim.confidence = None
                claim.calibrated = False
                claim.calibration_status = "not_calibrated"
                not_evaluated_count += 1
                evidence_meta_claim_count += 1
                applicability_category_counts["evidence_meta"] = (
                    applicability_category_counts.get("evidence_meta", 0) + 1
                )

                provenance_items: list[dict[str, Any]] = []
                for raw_sid in claim_citations:
                    sid = raw_sid.strip()
                    if sid not in source_map:
                        missing_sids.append(sid)
                        continue
                    source_meta = source_map[sid]
                    evidence_text = str(source_meta.get("snippet") or source_meta.get("text") or "").strip()
                    source_evals.append(
                        EvidenceSourceEvaluation(
                            source_id=sid,
                            domain=str(source_meta.get("domain", effective_domain)).lower(),
                            title=str(source_meta.get("title", "")),
                            pmid=source_meta.get("pmid"),
                            label="not_evaluated",
                            raw_score=None,
                            confidence=None,
                            probabilities=None,
                            raw_logits=None,
                            calibrated=False,
                            calibration_status="not_calibrated",
                            model_name="N/A (Evidence-Meta Statement)",
                            native_task=None,
                            latency_ms=None,
                            status="not_evaluated",
                            snippet=evidence_text[:200] + "..." if len(evidence_text) > 200 else evidence_text,
                            research_models={},
                        )
                    )
                    provenance_items.append(
                        {
                            "source_id": sid,
                            "chunk_id": source_meta.get("chunk_id", ""),
                            "parent_doc_id": source_meta.get("document_id") or source_meta.get("parent_doc_id") or "",
                            "pmid": source_meta.get("pmid"),
                            "source_url": source_meta.get("source_url", ""),
                            "aggregation_applied": False,
                            "aggregation_mode": "evidence_meta_skipped",
                        }
                    )

                claim.evidence_sources = source_evals
                claim.evidence_provenance = provenance_items
                claim.invalid_source_ids = list(missing_sids)
                if missing_sids:
                    invalid_citation_count += 1
                evaluated_claims.append(claim)
                audit_records.append(
                    {
                        "claim_id": claim.claim_id,
                        "claim_text": claim.claim_text,
                        "citations": claim_citations,
                        "status": "not_evaluated",
                        "applicability_category": "evidence_meta",
                        "applicability_status": "evidence_meta",
                        "reason": meta_reason,
                    }
                )
                continue

            if not claim_citations:
                claim.status = ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
                claim.label = "insufficient_evidence"
                claim.model_name = "N/A (Uncited claim)"
                unsupported_count += 1
                evaluated_claims.append(claim)
                audit_records.append(
                    {
                        "claim_id": claim.claim_id,
                        "claim_text": claim.claim_text,
                        "citations": [],
                        "status": "insufficient_evidence",
                        "reason": "Claim was asserted by model without citation attribution.",
                    }
                )
                continue

            # Resolve cited sources into medical vs biomedical buckets preserving citation order
            med_cited: list[tuple[str, dict[str, Any], str]] = []
            bio_cited_empty: list[tuple[str, dict[str, Any]]] = []
            bio_cited_nonempty: list[dict[str, Any]] = []

            for raw_sid in claim_citations:
                sid = raw_sid.strip()
                if sid not in source_map:
                    missing_sids.append(sid)
                    app_logger.warning("Claim {cid} cited non-existent source {sid}", cid=claim.claim_id, sid=sid)
                    audit_records.append(
                        {
                            "claim_id": claim.claim_id,
                            "cited_source": sid,
                            "error": "Citation does not exist in retrieved evidence pool.",
                        }
                    )
                    continue

                source_meta = source_map[sid]
                source_domain = str(source_meta.get("domain", effective_domain)).lower()
                evidence_text = str(source_meta.get("snippet") or source_meta.get("text") or "").strip()

                if source_domain == "biomedical":
                    if not evidence_text:
                        bio_cited_empty.append((sid, source_meta))
                    else:
                        bio_entry = dict(source_meta)
                        bio_entry["source_id"] = sid
                        bio_entry["snippet"] = evidence_text
                        bio_cited_nonempty.append(bio_entry)
                else:
                    med_cited.append((sid, source_meta, evidence_text))

            # 1. Medical domain routing (ModernBERT-MedNLI, completely untouched)
            for sid, source_meta, evidence_text in med_cited:
                nli_out = self.medical_verifier.verify_medical_claim(
                    claim=claim.claim_text,
                    evidence=evidence_text,
                    source_id=sid,
                )
                _process_nli_outcome(
                    claim_obj=claim,
                    nli_out=nli_out,
                    sid=sid,
                    source_domain=str(source_meta.get("domain", effective_domain)).lower(),
                    source_meta=source_meta,
                    evidence_text=evidence_text,
                    source_evals_list=source_evals,
                    contradicting_list=contradicting_sids,
                    entailing_list=entailing_sids,
                    bio_cons_list=bionli_consistent_sids,
                    bio_incon_list=bionli_inconsistent_sids,
                    neutral_list=neutral_sids,
                    unavailable_list=model_unavailable_sids,
                    claim_bio_list=claim_bionli_records,
                )

            # 2. Empty biomedical passages (preserve insufficient_input semantics)
            for sid, source_meta in bio_cited_empty:
                nli_out = self.biomedical_verifier.verify_biomedical_claim(
                    claim=claim.claim_text,
                    evidence="",
                    source_id=sid,
                )
                _process_nli_outcome(
                    claim_obj=claim,
                    nli_out=nli_out,
                    sid=sid,
                    source_domain="biomedical",
                    source_meta=source_meta,
                    evidence_text="",
                    source_evals_list=source_evals,
                    contradicting_list=contradicting_sids,
                    entailing_list=entailing_sids,
                    bio_cons_list=bionli_consistent_sids,
                    bio_incon_list=bionli_inconsistent_sids,
                    neutral_list=neutral_sids,
                    unavailable_list=model_unavailable_sids,
                    claim_bio_list=claim_bionli_records,
                )

            # 3. Biomedical Phase 5.2F Applicability, Parent Aggregation & Context Adequacy Routing
            if bio_cited_nonempty:
                app_result = classify_biomedical_claim_applicability(
                    claim_text=claim.claim_text,
                    cited_sources=bio_cited_nonempty,
                )
                cat_key = app_result.category.value
                applicability_category_counts[cat_key] = applicability_category_counts.get(cat_key, 0) + 1
                claim.applicability_category = cat_key
                claim.applicability_reason = app_result.reason
                claim.domain = "biomedical"

                if not app_result.applicable_to_bionli:
                    out_of_scope_bio = True
                    out_of_scope_claim_count += 1
                    claim.applicability_status = "out_of_scope"
                    claim.evidence_provenance = [
                        {
                            "source_id": src["source_id"],
                            "chunk_id": src.get("chunk_id", ""),
                            "parent_doc_id": src.get("document_id") or src.get("parent_doc_id") or "",
                            "pmid": src.get("pmid"),
                            "source_url": src.get("source_url", ""),
                            "aggregation_applied": False,
                            "aggregation_mode": "out_of_scope_skipped",
                        }
                        for src in bio_cited_nonempty
                    ]
                    audit_records.append(
                        {
                            "claim_id": claim.claim_id,
                            "claim_text": claim.claim_text,
                            "applicability_category": cat_key,
                            "applicability_status": "out_of_scope",
                            "matched_signals": app_result.matched_signals,
                            "reason": app_result.reason,
                        }
                    )
                else:
                    # Resolve optional parent-document chunk lookup only if a cited chunk has non-empty parent_doc_id
                    has_parent_ids = any(
                        str(s.get("document_id") or s.get("parent_doc_id") or "").strip()
                        for s in bio_cited_nonempty
                    )
                    if self.enable_parent_aggregation:
                        lookup = (
                            self.parent_chunk_lookup
                            if self.parent_chunk_lookup is not None
                            else (get_biomedical_parent_chunk_map() if has_parent_ids else {})
                        )
                        agg_groups, _ = aggregate_parent_document_context(
                            bio_cited_nonempty,
                            parent_chunk_lookup=lookup,
                        )
                    else:
                        agg_groups, _ = aggregate_parent_document_context(
                            [
                                {**s, "document_id": ""}
                                for s in bio_cited_nonempty
                            ],
                            parent_chunk_lookup=None,
                        )

                    if any(g.aggregation_applied for g in agg_groups):
                        parent_aggregation_claim_count += 1

                    claim.evidence_provenance = [
                        {
                            "source_id": g.primary_source_id,
                            "source_ids": g.source_ids,
                            "aggregated_chunk_ids": g.aggregated_chunk_ids,
                            "parent_doc_id": g.parent_doc_id,
                            "pmid": g.pmid,
                            "source_url": g.source_url,
                            "aggregation_applied": g.aggregation_applied,
                            "aggregation_mode": g.aggregation_mode,
                        }
                        for g in agg_groups
                    ]

                    adequacies = []
                    for g in agg_groups:
                        lead_meta = next(
                            (s for s in bio_cited_nonempty if s["source_id"] == g.primary_source_id),
                            bio_cited_nonempty[0],
                        )
                        adequacy = assess_context_adequacy(
                            claim_text=claim.claim_text,
                            evidence_text=g.combined_text,
                            source_meta=lead_meta,
                            aggregated_evidence=g,
                            all_cited_sources=bio_cited_nonempty,
                        )
                        adequacies.append(adequacy)

                        if not adequacy.adequate:
                            inadequate_context_bio = True
                            neutral_sids.append(g.primary_source_id)
                            source_evals.append(
                                EvidenceSourceEvaluation(
                                    source_id=g.primary_source_id,
                                    domain="biomedical",
                                    title=g.title,
                                    pmid=g.pmid,
                                    label="not_evaluated",
                                    raw_score=None,
                                    confidence=None,
                                    probabilities=None,
                                    raw_logits=None,
                                    calibrated=False,
                                    calibration_status="not_calibrated",
                                    model_name=self.biomedical_verifier.model_name,
                                    native_task="binary_mechanistic_consistency" if self.biomedical_verifier.backend == "bionli_biomedbert" else None,
                                    latency_ms=None,
                                    status="insufficient_input",
                                    snippet=g.combined_text[:200] + "..." if len(g.combined_text) > 200 else g.combined_text,
                                    research_models={},
                                )
                            )
                            continue

                        nli_out = self.biomedical_verifier.verify_biomedical_claim(
                            claim=claim.claim_text,
                            evidence=g.combined_text,
                            source_id=g.primary_source_id,
                        )
                        provenance_extra = {
                            "parent_doc_id": g.parent_doc_id,
                            "aggregated_chunk_ids": g.aggregated_chunk_ids,
                            "source_ids": g.source_ids,
                            "source_url": g.source_url,
                            "aggregation_applied": g.aggregation_applied,
                            "aggregation_mode": g.aggregation_mode,
                        }
                        _process_nli_outcome(
                            claim_obj=claim,
                            nli_out=nli_out,
                            sid=g.primary_source_id,
                            source_domain="biomedical",
                            source_meta=lead_meta,
                            evidence_text=g.combined_text,
                            provenance_extra=provenance_extra,
                            source_evals_list=source_evals,
                            contradicting_list=contradicting_sids,
                            entailing_list=entailing_sids,
                            bio_cons_list=bionli_consistent_sids,
                            bio_incon_list=bionli_inconsistent_sids,
                            neutral_list=neutral_sids,
                            unavailable_list=model_unavailable_sids,
                            claim_bio_list=claim_bionli_records,
                        )

                    if adequacies:
                        primary_adq = next((a for a in adequacies if not a.adequate), adequacies[0])
                        claim.context_adequacy = primary_adq.model_dump()
                        if all(not a.adequate for a in adequacies):
                            claim.applicability_status = "insufficient_context"
                            inadequate_context_claim_count += 1
                            claim.applicability_reason = primary_adq.reason
                        else:
                            claim.applicability_status = "applicable"
                            if inadequate_context_bio:
                                inadequate_context_claim_count += 1

            claim.evidence_sources = source_evals
            claim.contradicting_sources = contradicting_sids
            claim.invalid_source_ids = list(missing_sids)
            if missing_sids:
                invalid_citation_count += 1

            all_positive_sids = entailing_sids + bionli_consistent_sids

            # Apply Decision Policy preserving BioNLI binary vs Medical 3-way semantics
            if model_unavailable_sids:
                claim.status = ClaimVerificationStatus.MODEL_UNAVAILABLE
                claim.label = "not_evaluated"
                not_evaluated_count += 1
            elif out_of_scope_bio and not med_cited and not source_evals:
                claim.status = ClaimVerificationStatus.NOT_EVALUATED
                claim.label = "not_evaluated"
                claim.model_name = f"BioNLI-BiomedBERT (Out-of-Scope: {claim.applicability_category})"
                claim.raw_score = None
                claim.raw_logits = None
                claim.confidence = None
                claim.calibrated = False
                claim.calibration_status = "not_calibrated"
                not_evaluated_count += 1
            elif missing_sids and not source_evals:
                claim.status = ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
                claim.label = "neutral"
                claim.model_name = "N/A (Missing Source Tag)"
                unsupported_count += 1
            elif (contradicting_sids or bionli_inconsistent_sids) and all_positive_sids:
                claim.status = ClaimVerificationStatus.CONFLICTING_EVIDENCE
                claim.label = "INCONSISTENT" if (bionli_inconsistent_sids and not contradicting_sids) else "contradiction"
                conflicting_count += 1
            elif contradicting_sids and not all_positive_sids:
                claim.status = ClaimVerificationStatus.CONTRADICTED
                claim.label = "contradiction"
                contradicted_count += 1
            elif bionli_inconsistent_sids and not all_positive_sids:
                # BioNLI INCONSISTENT is model-predicted mechanistic inconsistency,
                # exposed under INSUFFICIENT_EVIDENCE policy rather than clinically established contradiction
                claim.status = ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
                claim.label = "INCONSISTENT"
                unsupported_count += 1
                bionli_inconsistent_claim_count += 1
            elif bionli_consistent_sids and not entailing_sids and not missing_sids and not neutral_sids and not out_of_scope_bio:
                claim.status = ClaimVerificationStatus.SUPPORTED
                claim.label = "CONSISTENT"
                supported_count += 1
            elif all_positive_sids and not missing_sids and not neutral_sids and not out_of_scope_bio:
                claim.status = ClaimVerificationStatus.SUPPORTED
                claim.label = "entailment"
                supported_count += 1
            elif not source_evals:
                claim.status = ClaimVerificationStatus.NOT_EVALUATED
                claim.label = "neutral"
                not_evaluated_count += 1
            else:
                claim.status = ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
                if source_evals and all(
                    se.status == "insufficient_input" and se.label == "not_evaluated"
                    for se in source_evals
                ):
                    claim.label = "not_evaluated" if not inadequate_context_bio else "insufficient_evidence"
                else:
                    claim.label = "neutral"
                unsupported_count += 1

            if source_evals:
                claim.model_name = source_evals[0].model_name
                claim.raw_score = source_evals[0].raw_score
                claim.confidence = source_evals[0].confidence
                claim.probabilities = source_evals[0].probabilities
                claim.raw_logits = source_evals[0].raw_logits
                claim.calibrated = source_evals[0].calibrated
                claim.calibration_status = "calibrated" if source_evals[0].calibrated else "not_calibrated"
                claim.domain = source_evals[0].domain
                claim.native_task = source_evals[0].native_task
                claim.latency_ms = source_evals[0].latency_ms

            if claim_bionli_records:
                primary_bio = claim_bionli_records[0]
                claim.research_models = {
                    "bionli_biomedbert": {
                        "enabled": True,
                        "model_name": primary_bio["model_name"],
                        "native_task": primary_bio["native_task"],
                        "label": claim.label if claim.label in {"CONSISTENT", "INCONSISTENT", "NOT_EVALUATED"} else primary_bio["label"],
                        "raw_logits": primary_bio["raw_logits"],
                        "uncalibrated_probabilities": primary_bio["class_probabilities"] or {},
                        "calibrated": False,
                        "calibration_status": "not_calibrated",
                        "status": primary_bio["status"],
                        "latency_ms": primary_bio.get("latency_ms"),
                        "source_evaluations": claim_bionli_records,
                    }
                }
                bionli_per_claim_results.extend(claim_bionli_records)

            evaluated_claims.append(claim)
            audit_records.append(
                {
                    "claim_id": claim.claim_id,
                    "claim_text": claim.claim_text,
                    "status": claim.status.value,
                    "applicability_category": claim.applicability_category,
                    "applicability_status": claim.applicability_status,
                    "entailing_sources": entailing_sids,
                    "bionli_consistent_sources": bionli_consistent_sids,
                    "bionli_inconsistent_sources": bionli_inconsistent_sids,
                    "contradicting_sources": contradicting_sids,
                    "neutral_sources": neutral_sids,
                    "model_unavailable_sources": model_unavailable_sids,
                }
            )

        # Overall Answer Verification Decision (All 7 Criteria)
        all_claims_supported = (
            len(evaluated_claims) > 0
            and supported_count == len(evaluated_claims)
            and contradicted_count == 0
            and conflicting_count == 0
            and unsupported_count == 0
            and not_evaluated_count == 0
            and invalid_citation_count == 0
        )

        decision_reasons: list[str] = []
        if contradicted_count > 0:
            decision_reasons.append(f"{contradicted_count} claim(s) contradicted by cited evidence")
        if bionli_inconsistent_claim_count > 0:
            decision_reasons.append(
                f"{bionli_inconsistent_claim_count} claim(s) predicted INCONSISTENT by BioNLI-BiomedBERT (uncalibrated mechanistic check)"
            )
        if conflicting_count > 0:
            decision_reasons.append(f"{conflicting_count} claim(s) have conflicting evidence across sources")
        if inadequate_context_claim_count > 0:
            decision_reasons.append(
                f"{inadequate_context_claim_count} biomedical claim(s) lacked adequate context for BioNLI evaluation (INSUFFICIENT_EVIDENCE)"
            )
        if unsupported_count > (bionli_inconsistent_claim_count + inadequate_context_claim_count):
            rem_unsupported = unsupported_count - bionli_inconsistent_claim_count - inadequate_context_claim_count
            decision_reasons.append(
                f"{rem_unsupported} un-cited or unsupported claim(s) lack sufficient supporting evidence"
            )
        if out_of_scope_claim_count > 0:
            decision_reasons.append(
                f"{out_of_scope_claim_count} biomedical claim(s) out-of-scope for BioNLI mechanistic consistency (NOT_EVALUATED)"
            )
        if evidence_meta_claim_count > 0:
            decision_reasons.append(
                f"{evidence_meta_claim_count} evidence-coverage meta-statement(s) identified (NOT_EVALUATED)"
            )
        rem_not_eval = not_evaluated_count - out_of_scope_claim_count - evidence_meta_claim_count
        if rem_not_eval > 0:
            has_model_unavailable = any(
                c.status == ClaimVerificationStatus.MODEL_UNAVAILABLE for c in evaluated_claims
            )
            if has_model_unavailable:
                decision_reasons.append(f"{rem_not_eval} claim(s) could not be evaluated (model unavailable)")
            else:
                decision_reasons.append(f"{rem_not_eval} claim(s) could not be evaluated")
        if invalid_citation_count > 0:
            decision_reasons.append(f"{invalid_citation_count} claim(s) contain invalid or non-existent citation tags")

        if all_claims_supported:
            overall_verified = True
            decision_summary = "All extracted claims are entailed by cited evidence under domain NLI models."
        else:
            overall_verified = False
            decision_summary = (
                f"Verification incomplete: {'; '.join(decision_reasons)}."
                if decision_reasons
                else "Verification criteria not met."
            )

        require_calibration = bool(kwargs.get("require_calibration", False))
        if require_calibration and (not self.medical_verifier._is_calibrated or not self.biomedical_verifier._is_calibrated):
            overall_verified = False
            if all_claims_supported:
                decision_summary = (
                    "Verification uncertified (CLAIM EVALUATION COMPLETE — UNCALIBRATED): "
                    "Domain NLI models evaluated all cited claims, but confidence calibration is pending Phase 5.5 "
                    "(calibration_status=not_calibrated, calibrated=false, confidence=null)."
                )
            else:
                decision_summary = (
                    "Verification uncertified: Domain verifiers remain uncalibrated "
                    "(confidence calibration pending Phase 5.5; calibration_status=not_calibrated)."
                )

        # Uncalibrated BioNLI-BiomedBERT predictions must NEVER certify evidence_verified=True
        if used_uncalibrated_bionli and not self.biomedical_verifier._is_calibrated:
            overall_verified = False
            if all_claims_supported:
                decision_summary = (
                    "BioNLI-BiomedBERT predicted CONSISTENT for cited biomedical claims, but evidence_verified "
                    "remains false because scores are uncalibrated (calibration_status=not_calibrated)."
                )

        if bionli_per_claim_results:
            lead = bionli_per_claim_results[0]
            agg_label = (
                "NOT_EVALUATED"
                if any(r["status"] == "model_unavailable" for r in bionli_per_claim_results)
                else "INCONSISTENT"
                if any(r["label"] == "INCONSISTENT" for r in bionli_per_claim_results)
                else "CONSISTENT"
            )
            response_research_models = {
                "bionli_biomedbert": {
                    "enabled": True,
                    "model_name": lead["model_name"],
                    "native_task": "binary_mechanistic_consistency",
                    "label": agg_label,
                    "raw_logits": lead["raw_logits"],
                    "uncalibrated_probabilities": lead["class_probabilities"] or {},
                    "calibrated": False,
                    "calibration_status": "not_calibrated",
                    "status": lead["status"],
                    "latency_ms": lead.get("latency_ms"),
                    "per_claim_results": bionli_per_claim_results,
                }
            }
        else:
            response_research_models = default_research_models

        applicability_summary = {
            "category_counts": applicability_category_counts,
            "out_of_scope_count": out_of_scope_claim_count,
            "inadequate_context_count": inadequate_context_claim_count,
            "parent_aggregation_applied_count": parent_aggregation_claim_count,
            "evidence_meta_count": evidence_meta_claim_count,
        }

        duration = round(time.perf_counter() - start_time, 4)

        return VerificationResponse(
            evidence_verified=overall_verified,
            verification_status="completed",
            claims=evaluated_claims,
            total_claims=len(evaluated_claims),
            supported_claim_count=supported_count,
            unsupported_claim_count=unsupported_count,
            contradicted_claim_count=contradicted_count,
            conflicting_claim_count=conflicting_count,
            not_evaluated_count=not_evaluated_count,
            decision_reason=decision_summary,
            audit_trail=audit_records,
            research_models=response_research_models,
            applicability_summary=applicability_summary,
            duration_seconds=duration,
        )

    def verify_ungrounded_fallback_claims(
        self,
        *,
        answer: str,
        domain: str = "medical",
    ) -> VerificationResponse:
        """Extract claims for auditing without running NLI against irrelevant sources."""
        start_time = time.perf_counter()
        effective_domain = (domain or "medical").lower()
        extracted = self.claim_extractor.extract_claims(answer, domain=effective_domain)

        evaluated_claims: list[ClaimItem] = []
        audit_records: list[dict[str, Any]] = []
        for claim in extracted:
            claim.source_ids = []
            claim.invalid_source_ids = []
            claim.domain = effective_domain
            claim.status = ClaimVerificationStatus.NOT_EVALUATED
            claim.label = "not_evaluated"
            claim.model_name = "N/A (No Relevant Evidence Retrieved)"
            claim.raw_score = None
            claim.confidence = None
            claim.probabilities = None
            claim.raw_logits = None
            claim.calibrated = False
            claim.calibration_status = "not_calibrated"
            claim.applicability_category = "ungrounded_fallback"
            claim.applicability_status = "no_relevant_evidence"
            claim.applicability_reason = "no_relevant_evidence"
            claim.evidence_sources = []
            claim.evidence_provenance = []
            evaluated_claims.append(claim)
            audit_records.append({
                "claim_id": claim.claim_id,
                "claim_text": claim.claim_text,
                "status": "not_evaluated",
                "reason": "no_relevant_evidence",
            })

        return VerificationResponse(
            evidence_verified=False,
            verification_status="not_evaluated",
            claims=evaluated_claims,
            total_claims=len(evaluated_claims),
            supported_claim_count=0,
            unsupported_claim_count=0,
            contradicted_claim_count=0,
            conflicting_claim_count=0,
            not_evaluated_count=len(evaluated_claims),
            decision_reason="No relevant supporting evidence retrieved; local NLI verification skipped (no_relevant_evidence).",
            audit_trail=audit_records,
            research_models={},
            applicability_summary={
                "category_counts": {"ungrounded_fallback": len(evaluated_claims)},
                "out_of_scope_count": 0,
                "inadequate_context_count": 0,
                "parent_aggregation_applied_count": 0,
                "evidence_meta_count": 0,
            },
            duration_seconds=round(time.perf_counter() - start_time, 4),
        )

    def verify_partially_grounded_claims(
        self,
        *,
        grounded_answer: str,
        ungrounded_supplement: str,
        domain: str = "medical",
        sources: list[dict[str, Any]] | None = None,
        require_calibration: bool = False,
    ) -> VerificationResponse:
        """Verify grounded claims normally while marking general-knowledge supplement claims unsupported."""
        start_time = time.perf_counter()
        effective_domain = (domain or "medical").lower()
        grounded_res = self.verify_answer_claims(
            answer=grounded_answer,
            domain=effective_domain,
            sources=sources or [],
            require_calibration=require_calibration,
        )

        supp_claims_raw = (
            self.claim_extractor.extract_claims(ungrounded_supplement, domain=effective_domain)
            if ungrounded_supplement.strip()
            else []
        )

        combined_claims = list(grounded_res.claims)
        combined_audit = list(grounded_res.audit_trail)
        supp_count = 0
        offset = len(combined_claims)
        for idx, sc in enumerate(supp_claims_raw, start=1):
            sc.claim_id = f"C{offset + idx}"
            sc.source_ids = []
            sc.invalid_source_ids = []
            sc.domain = effective_domain
            sc.status = ClaimVerificationStatus.INSUFFICIENT_EVIDENCE
            sc.label = "insufficient_evidence"
            sc.model_name = "N/A (AI General-Knowledge Supplement)"
            sc.raw_score = None
            sc.confidence = None
            sc.probabilities = None
            sc.raw_logits = None
            sc.calibrated = False
            sc.calibration_status = "not_calibrated"
            sc.applicability_category = "ungrounded_supplement"
            sc.applicability_status = "no_relevant_evidence"
            sc.applicability_reason = "AI general-knowledge supplement for missing evidence aspects; unverified by NLI."
            sc.evidence_sources = []
            sc.evidence_provenance = []
            combined_claims.append(sc)
            combined_audit.append({
                "claim_id": sc.claim_id,
                "claim_text": sc.claim_text,
                "status": "insufficient_evidence",
                "reason": "ungrounded_supplement",
            })
            supp_count += 1

        reason = grounded_res.decision_reason
        if supp_count > 0:
            reason = (
                f"{reason} Plus {supp_count} general-knowledge supplement claim(s) marked insufficient_evidence (not supported by retrieved sources)."
            )

        return VerificationResponse(
            evidence_verified=False,
            verification_status=grounded_res.verification_status,
            claims=combined_claims,
            total_claims=len(combined_claims),
            supported_claim_count=grounded_res.supported_claim_count,
            unsupported_claim_count=grounded_res.unsupported_claim_count + supp_count,
            contradicted_claim_count=grounded_res.contradicted_claim_count,
            conflicting_claim_count=grounded_res.conflicting_claim_count,
            not_evaluated_count=grounded_res.not_evaluated_count,
            decision_reason=reason,
            audit_trail=combined_audit,
            research_models=grounded_res.research_models,
            applicability_summary=grounded_res.applicability_summary,
            duration_seconds=round(grounded_res.duration_seconds + (time.perf_counter() - start_time), 4),
        )


def verify_answer_claims(
    answer: str,
    domain: str = "medical",
    sources: list[dict[str, Any]] | None = None,
) -> VerificationResponse:
    """Convenience helper executing claim-to-evidence verification."""
    engine = VerificationEngine()
    return engine.verify_answer_claims(answer=answer, domain=domain, sources=sources)
