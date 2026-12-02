"""BioNLI Applicability Classification, Context Adequacy, and Parent-Document Aggregation (Phase 5.2F).

Addresses out-of-distribution failure modes identified in:
    backend/research/documentation/bionli_model_applicability_audit.md

Responsibilities:
1. Classify atomic biomedical claims into auditable applicability categories:
   - mechanistic_consistency (applicable to BioNLI-BiomedBERT)
   - molecular_interaction (applicable to BioNLI-BiomedBERT)
   - drug_composition (out-of-scope for BioNLI-BiomedBERT)
   - biomedical_factoid (out-of-scope for BioNLI-BiomedBERT)
   - clinical_outcome (out-of-scope for BioNLI-BiomedBERT)
   - multi_passage_synthesis (out-of-scope for single-passage BioNLI-BiomedBERT)
2. Assess retrieved context adequacy for the target claim (parent document availability,
   chunk boundaries, missing preceding/following context, entity/negation/drug/number
   preservation, and cross-passage requirements).
3. Aggregate adjacent chunks belonging to the SAME non-empty parent_doc_id while strictly
   preserving original chunk_id, parent_doc_id, pmid, source_url, and provenance without
   ever concatenating unrelated documents.
"""

from __future__ import annotations

import json
import re
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.verification.biomedical_verifier import extract_biomedical_entities

# ---------------------------------------------------------------------------
# Controlled Vocabulary & Pattern Signals
# ---------------------------------------------------------------------------

MOLECULAR_INTERACTION_VERBS = {
    "activate",
    "activates",
    "activated",
    "activating",
    "inhibit",
    "inhibits",
    "inhibited",
    "inhibiting",
    "upregulate",
    "upregulates",
    "upregulated",
    "upregulating",
    "downregulate",
    "downregulates",
    "downregulated",
    "downregulating",
    "phosphorylate",
    "phosphorylates",
    "phosphorylated",
    "phosphorylating",
    "bind",
    "binds",
    "bound",
    "binding",
    "cleave",
    "cleaves",
    "cleaved",
    "repress",
    "represses",
    "repressed",
    "silence",
    "silences",
    "silenced",
    "stimulate",
    "stimulates",
    "stimulated",
    "stimulating",
    "block",
    "blocks",
    "blocked",
    "suppress",
    "suppresses",
    "suppressed",
    "suppressing",
    "induce",
    "induces",
    "induced",
    "inducing",
    "regulate",
    "regulates",
    "regulated",
    "regulating",
    "attenuate",
    "attenuates",
    "attenuated",
    "modulate",
    "modulates",
    "modulated",
    "mediate",
    "mediates",
    "mediated",
    "antagonize",
    "antagonizes",
    "agonize",
    "agonizes",
    "catalyze",
    "catalyzes",
}

MOLECULAR_TARGETS = {
    "pathway",
    "pathways",
    "signaling",
    "kinase",
    "receptor",
    "receptors",
    "gene",
    "genes",
    "mrna",
    "protein",
    "proteins",
    "transcription",
    "transcriptional",
    "apoptosis",
    "glycolysis",
    "enzyme",
    "enzymes",
    "promoter",
    "cytokine",
    "cytokines",
    "caspase",
    "ferroptosis",
    "autophagy",
    "metabolic",
    "metabolism",
    "gluconeogenesis",
    "phosphorylation",
    "expression",
    "secretion",
    "axis",
    "cascade",
    "cell",
    "cells",
    "t-cell",
    "t-cells",
}

MECHANISTIC_VERBS = {
    "promote",
    "promotes",
    "promoted",
    "increase",
    "increases",
    "increased",
    "decrease",
    "decreases",
    "decreased",
    "reduce",
    "reduces",
    "reduced",
    "lower",
    "lowers",
    "lowered",
    "elevate",
    "elevates",
    "elevated",
    "impair",
    "impairs",
    "impaired",
    "impairing",
    "disrupt",
    "disrupts",
    "disrupted",
    "exhibit",
    "exhibits",
    "exhibited",
    "alter",
    "alters",
    "altered",
    "remodel",
    "remodels",
    "mitigate",
    "mitigates",
    "mitigated",
    "restore",
    "restores",
    "restored",
    "sensitize",
    "sensitizes",
    "dysregulation",
    "sensitivity",
    "resistance",
    "synthesis",
}

DRUG_COMPOSITION_PATTERNS = (
    re.compile(r"\b(?:two|three|active)\s+(?:medications?|drugs?|agents?|ingredients?)\s+(?:included\s+in|contained\s+in|in)\b", re.I),
    re.compile(r"\b(?:contains?|containing|consists?\s+of|composed\s+of|formulated\s+with|made\s+up\s+of)\b", re.I),
    re.compile(r"\b(?:fixed-dose\s+combination|combination\s+(?:pill|capsule|tablet|drug|medication|therapy)\s+(?:of|with))\b", re.I),
    re.compile(r"\b(?:pill|capsule|tablet|formulation)\s+(?:is|are|contains?|includes?)\b", re.I),
)

CLINICAL_OUTCOME_PATTERNS = (
    re.compile(r"\b(?:fda[- ]approved|approved\s+by\s+the\s+(?:u\.?s\.?\s+)?food\s+and\s+drug\s+administration)\b", re.I),
    re.compile(r"\b(?:quality\s+of\s+life|cost[- ]effectiveness|overall\s+survival|progression[- ]free\s+survival)\b", re.I),
    re.compile(r"\b(?:mortality|morbidity|prevalence|incidence|prognosis|recurrence\s+rates?|clinical\s+benefit)\b", re.I),
    re.compile(r"\b(?:weight\s+loss|weight\s+management|overweight\s+persons|patients\s+with\s+obesity)\b", re.I),
    re.compile(r"\b(?:diagnosed\s+with|diagnosis\s+of|recommended\s+dose)\b", re.I),
)

NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "without", "unable", "failed", "absence", "lack", "lacks"}

_ABSTRACT_OPENING_MARKERS = ("objective:", "purpose:", "background:", "design:", "methods:")
_ABSTRACT_FINDING_MARKERS = ("results:", "conclusion:", "conclusions:", "findings:")

_CHUNK_SUFFIX_RE = re.compile(r"#c(\d+)$", re.I)
_NUMERIC_TOKEN_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*(?:%|(?:mg|g|ug|μg|ml|l|fold|mm|nm|um|μm|kg/m2?)\b))?",
    re.I,
)
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "across", "among", "between",
    "which", "what", "when", "where", "were", "was", "are", "have", "has", "been", "being",
    "both", "two", "one", "all", "such", "may", "can", "could", "would", "than", "then",
    "their", "these", "those", "also", "only", "under", "over", "after", "before", "during",
    "about", "each", "more", "most", "other", "some", "including", "included", "used", "using",
    "patients", "patient", "study", "studies", "evidence", "pill", "medications", "medication",
}


class BiomedicalClaimCategory(StrEnum):
    """Auditable applicability categories for biomedical verification routing."""

    MECHANISTIC_CONSISTENCY = "mechanistic_consistency"
    MOLECULAR_INTERACTION = "molecular_interaction"
    DRUG_COMPOSITION = "drug_composition"
    BIOMEDICAL_FACTOID = "biomedical_factoid"
    CLINICAL_OUTCOME = "clinical_outcome"
    MULTI_PASSAGE_SYNTHESIS = "multi_passage_synthesis"


APPLICABLE_CATEGORIES = {
    BiomedicalClaimCategory.MECHANISTIC_CONSISTENCY,
    BiomedicalClaimCategory.MOLECULAR_INTERACTION,
}


class ClaimApplicabilityResult(BaseModel):
    """Structured applicability classification output for a biomedical claim."""

    category: BiomedicalClaimCategory
    applicable_to_bionli: bool
    reason: str
    matched_signals: list[str] = Field(default_factory=list)


class ContextAdequacyResult(BaseModel):
    """Structured context adequacy evaluation for premise-hypothesis verification."""

    adequate: bool
    reason: str
    parent_doc_id: str = ""
    parent_document_available: bool = False
    chunk_boundary_fragmented: bool = False
    missing_context_direction: str = "none"
    preserved_entities: list[str] = Field(default_factory=list)
    missing_entities: list[str] = Field(default_factory=list)
    negation_preserved: bool = True
    negation_mismatch_risk: bool = False
    drug_names_preserved: bool = True
    missing_drug_names: list[str] = Field(default_factory=list)
    numerical_values_preserved: bool = True
    missing_numerical_values: list[str] = Field(default_factory=list)
    cross_passage_support_required: bool = False
    context_word_count: int = 0


class ParentAggregatedEvidence(BaseModel):
    """Unified same-parent evidence record preserving exact chunk/document provenance."""

    parent_doc_id: str = ""
    primary_source_id: str = ""
    source_ids: list[str] = Field(default_factory=list)
    aggregated_chunk_ids: list[str] = Field(default_factory=list)
    chunk_indices: list[int] = Field(default_factory=list)
    pmid: str | None = None
    source_url: str = ""
    title: str = ""
    domain: str = "biomedical"
    combined_text: str = ""
    aggregation_applied: bool = False
    aggregation_mode: str = "single_chunk"


def _content_terms(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9α-ω]+(?:-[a-z0-9α-ω]+)*", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}


def _extract_drug_or_proper_terms(text: str) -> set[str]:
    """Extract capitalized drug/product/molecular identifiers plus numeric/alphanumeric entities."""
    entities = extract_biomedical_entities(text)
    words = re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{3,}\b", text)
    for idx, w in enumerate(words):
        if idx > 0 and w[0].isupper() and w.lower() not in _STOPWORDS:
            entities.add(w.upper())
        # Common chemical/drug stems (-mab, -nib, -vir, -statin, -pril, -amine, -mate)
        if re.search(r"(?:mab|nib|vir|statin|pril|amine|mate|ol|azole|mycin)$", w.lower()):
            entities.add(w.upper())
    return entities


def _extract_numeric_tokens(text: str) -> list[str]:
    return [m.group(0).strip().lower() for m in _NUMERIC_TOKEN_RE.finditer(text) if re.search(r"\d", m.group(0))]


def parse_chunk_index(chunk_id: str, explicit_index: Any = None) -> int:
    """Parse 1-based chunk index from metadata or '#cNNN' suffix."""
    if explicit_index is not None:
        try:
            return int(explicit_index)
        except (TypeError, ValueError):
            pass
    m = _CHUNK_SUFFIX_RE.search(chunk_id or "")
    if m:
        return int(m.group(1))
    return 1


@lru_cache(maxsize=2)
def _load_default_chunk_store(path_str: str) -> dict[str, list[dict[str, Any]]]:
    """Load and cache biomedical chunks indexed by parent_doc_id."""
    path = Path(path_str)
    if not path.is_file():
        return {}
    by_parent: dict[str, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = str(rec.get("parent_doc_id") or rec.get("document_id") or "").strip()
            if pid:
                by_parent.setdefault(pid, []).append(rec)
    for pid in by_parent:
        by_parent[pid].sort(key=lambda r: parse_chunk_index(str(r.get("chunk_id", "")), r.get("chunk_index")))
    return by_parent


def get_biomedical_parent_chunk_map(chunks_path: Path | str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Return mapping of parent_doc_id -> ordered chunk dicts from indexed corpus if present."""
    if chunks_path is not None:
        return _load_default_chunk_store(str(Path(chunks_path).resolve()))
    backend_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        backend_root / "storage" / "indexes" / "biomedical" / "chunks_metadata.jsonl",
        backend_root / "data" / "processed" / "chunks" / "biomedical_chunks.jsonl",
    ]
    for cand in candidates:
        if cand.is_file():
            return _load_default_chunk_store(str(cand.resolve()))
    return {}


def _is_multi_passage_synthesis(claim_text: str, cited_sources: list[dict[str, Any]] | None) -> tuple[bool, list[str]]:
    """Detect whether a claim combines entities across distinct parent documents without single-doc coverage."""
    if not cited_sources or len(cited_sources) < 2:
        return False, []

    claim_entities = _extract_drug_or_proper_terms(claim_text)
    if len(claim_entities) < 2:
        return False, []

    # Group passages by parent_doc_id when available (never merge empty document_id values)
    doc_texts: dict[str, str] = {}
    for idx, src in enumerate(cited_sources):
        doc_id = str(src.get("document_id") or src.get("parent_doc_id") or "").strip()
        key = doc_id if doc_id else f"__isolated_{idx}_{src.get('source_id', idx)}"
        txt = str(src.get("snippet") or src.get("text") or src.get("content") or "")
        doc_texts[key] = f"{doc_texts.get(key, '')} {txt}".strip()

    if len(doc_texts) < 2:
        # All cited chunks share the same parent document -> can be aggregated within parent doc
        return False, []

    # Check if ANY single parent document already covers all claim entities
    for doc_txt in doc_texts.values():
        doc_entities = _extract_drug_or_proper_terms(doc_txt)
        doc_upper = doc_txt.upper()
        if all((ent in doc_entities or ent in doc_upper) for ent in claim_entities):
            return False, []

    combined_upper = " ".join(doc_texts.values()).upper()
    combined_entities = _extract_drug_or_proper_terms(combined_upper)
    if all((ent in combined_entities or ent in combined_upper) for ent in claim_entities):
        return True, ["disjoint_parent_doc_entity_coverage", f"distinct_parents={len(doc_texts)}"]

    return False, []


def classify_biomedical_claim_applicability(
    claim_text: str,
    cited_sources: list[dict[str, Any]] | None = None,
) -> ClaimApplicabilityResult:
    """Classify an atomic biomedical claim for BioNLI-BiomedBERT applicability."""
    clean = (claim_text or "").strip()
    lower = clean.lower()
    words = set(re.findall(r"[a-z0-9\-]+", lower))

    mol_verbs = sorted(words & MOLECULAR_INTERACTION_VERBS)
    mol_targets = sorted(words & MOLECULAR_TARGETS)
    mech_verbs = sorted(words & MECHANISTIC_VERBS)

    # 1. Drug composition / active ingredient / formulation factoids
    comp_hits = [pat.pattern for pat in DRUG_COMPOSITION_PATTERNS if pat.search(clean)]
    formulation_nouns = words & {"medication", "medications", "pill", "tablet", "capsule", "ingredient", "ingredients", "formulation"}
    if comp_hits and (formulation_nouns or not (mol_verbs or mol_targets)):
        return ClaimApplicabilityResult(
            category=BiomedicalClaimCategory.DRUG_COMPOSITION,
            applicable_to_bionli=False,
            reason=(
                "Claim states drug composition/formulation rather than an experimental mechanistic or "
                "molecular consistency assertion; BioNLI-BiomedBERT is out-of-scope for composition factoids."
            ),
            matched_signals=["drug_composition_pattern", *sorted(formulation_nouns)],
        )

    # 2. Cross-document synthesis across distinct parent documents
    is_synthesis, synth_signals = _is_multi_passage_synthesis(clean, cited_sources)
    if is_synthesis and not mol_verbs:
        return ClaimApplicabilityResult(
            category=BiomedicalClaimCategory.MULTI_PASSAGE_SYNTHESIS,
            applicable_to_bionli=False,
            reason=(
                "Claim synthesizes entities distributed across distinct parent documents without a single-document "
                "premise; single-passage BioNLI verification cannot reliably assess cross-document synthesis."
            ),
            matched_signals=synth_signals,
        )

    # 3. Direct molecular interaction (applicable to BioNLI-BiomedBERT)
    if mol_verbs:
        return ClaimApplicabilityResult(
            category=BiomedicalClaimCategory.MOLECULAR_INTERACTION,
            applicable_to_bionli=True,
            reason="Claim describes molecular or biological interaction dynamics suitable for BioNLI mechanistic consistency.",
            matched_signals=[f"verb:{v}" for v in mol_verbs[:5]] + [f"target:{t}" for t in mol_targets[:4]],
        )

    # 4. Mechanistic consistency (experimental causal/pathway effects)
    if (mech_verbs and (mol_targets or extract_biomedical_entities(clean))) or (is_synthesis is False and len(mol_targets) >= 2):
        return ClaimApplicabilityResult(
            category=BiomedicalClaimCategory.MECHANISTIC_CONSISTENCY,
            applicable_to_bionli=True,
            reason="Claim describes biological/mechanistic process or pathway consistency suitable for BioNLI evaluation.",
            matched_signals=[f"mech:{v}" for v in mech_verbs[:5]] + [f"target:{t}" for t in mol_targets[:4]],
        )

    # 5. Clinical outcomes / regulatory / epidemiological statements without molecular mechanisms
    clin_hits = [pat.pattern for pat in CLINICAL_OUTCOME_PATTERNS if pat.search(clean)]
    if clin_hits:
        return ClaimApplicabilityResult(
            category=BiomedicalClaimCategory.CLINICAL_OUTCOME,
            applicable_to_bionli=False,
            reason=(
                "Claim addresses clinical outcomes, regulatory status, or patient-level endpoints rather than "
                "mechanistic biomedical consistency; outside BioNLI-BiomedBERT training scope."
            ),
            matched_signals=["clinical_outcome_pattern"],
        )

    # 6. General biomedical factoids / definitions / taxonomic assertions
    return ClaimApplicabilityResult(
        category=BiomedicalClaimCategory.BIOMEDICAL_FACTOID,
        applicable_to_bionli=False,
        reason=(
            "Claim is a declarative biomedical factoid or entity definition without mechanistic interaction cues; "
            "BioNLI-BiomedBERT is trained for binary mechanistic consistency rather than factoid entailment."
        ),
        matched_signals=["no_mechanistic_or_interaction_cues"],
    )


def aggregate_parent_document_context(
    cited_sources: list[dict[str, Any]],
    parent_chunk_lookup: dict[str, list[dict[str, Any]]] | None = None,
    max_words: int = 380,
) -> tuple[list[ParentAggregatedEvidence], dict[str, Any]]:
    """Aggregate adjacent chunks sharing the SAME non-empty parent_doc_id while preserving full provenance.

    Never concatenates passages from different parent documents or empty document_id values.
    """
    if not cited_sources:
        return [], {"aggregation_applied": False, "groups": []}

    grouped_indices: dict[str, list[int]] = {}
    group_order: list[str] = []

    for idx, src in enumerate(cited_sources):
        doc_id = str(src.get("document_id") or src.get("parent_doc_id") or "").strip()
        # Only group when parent_doc_id is an explicit, non-empty identifier
        group_key = f"doc::{doc_id}" if doc_id else f"iso::{idx}"
        if group_key not in grouped_indices:
            grouped_indices[group_key] = []
            group_order.append(group_key)
        grouped_indices[group_key].append(idx)

    aggregated_list: list[ParentAggregatedEvidence] = []
    provenance_summary: list[dict[str, Any]] = []
    any_aggregated = False

    for gkey in group_order:
        idxs = grouped_indices[gkey]
        lead = cited_sources[idxs[0]]
        doc_id = str(lead.get("document_id") or lead.get("parent_doc_id") or "").strip()

        # Collect retrieved chunks in this group
        retrieved_items: list[tuple[int, str, str, str]] = []
        source_ids: list[str] = []
        for i in idxs:
            src = cited_sources[i]
            sid = str(src.get("source_id") or "").strip()
            if sid and sid not in source_ids:
                source_ids.append(sid)
            cid = str(src.get("chunk_id") or "").strip()
            cidx = parse_chunk_index(cid, src.get("chunk_index"))
            txt = str(src.get("snippet") or src.get("text") or src.get("content") or "").strip()
            retrieved_items.append((cidx, cid, txt, sid))

        # Deduplicate identical chunk IDs/texts while sorting by chunk_index
        seen_cids: set[str] = set()
        ordered_chunks: list[tuple[int, str, str]] = []
        for cidx, cid, txt, _ in sorted(retrieved_items, key=lambda x: x[0]):
            dedup_key = cid or txt[:80]
            if dedup_key not in seen_cids and txt:
                seen_cids.add(dedup_key)
                ordered_chunks.append((cidx, cid, txt))

        mode = "single_chunk"
        applied = False

        # Case A: Multiple cited chunks from the same parent document
        if len(ordered_chunks) >= 2 and doc_id:
            mode = "cited_parent_chunks"
            applied = True
            any_aggregated = True
        # Case B: Single retrieved chunk with explicit parent store adjacent sibling chunks
        elif len(ordered_chunks) == 1 and doc_id and parent_chunk_lookup and doc_id in parent_chunk_lookup:
            target_idx = ordered_chunks[0][0]
            store_chunks = parent_chunk_lookup[doc_id]
            # Include adjacent/same-parent chunks ordered by chunk_index within token/word budget
            candidate_chunks: list[tuple[int, str, str]] = []
            running_words = 0
            # Prioritize target chunk + immediately preceding/following adjacent chunks
            adjacent = sorted(
                store_chunks,
                key=lambda r: (
                    abs(parse_chunk_index(str(r.get("chunk_id", "")), r.get("chunk_index")) - target_idx),
                    parse_chunk_index(str(r.get("chunk_id", "")), r.get("chunk_index")),
                ),
            )
            selected_store: list[tuple[int, str, str]] = []
            for rec in adjacent:
                r_idx = parse_chunk_index(str(rec.get("chunk_id", "")), rec.get("chunk_index"))
                r_cid = str(rec.get("chunk_id") or "").strip()
                r_txt = str(rec.get("content") or rec.get("snippet") or rec.get("text") or "").strip()
                if not r_txt:
                    continue
                r_words = len(r_txt.split())
                if selected_store and running_words + r_words > max_words:
                    continue
                if abs(r_idx - target_idx) <= 1 or len(store_chunks) <= 3:
                    selected_store.append((r_idx, r_cid, r_txt))
                    running_words += r_words
            if len(selected_store) > 1:
                selected_store.sort(key=lambda x: x[0])
                candidate_chunks = selected_store
                ordered_chunks = candidate_chunks
                mode = "parent_store_adjacent_chunks"
                applied = True
                any_aggregated = True

        # Respect max_words budget when joining chunks
        final_chunks: list[tuple[int, str, str]] = []
        total_w = 0
        for cidx, cid, txt in ordered_chunks:
            w = len(txt.split())
            if final_chunks and total_w + w > max_words:
                continue
            final_chunks.append((cidx, cid, txt))
            total_w += w

        combined_text = " ".join(c[2] for c in final_chunks).strip()
        agg_obj = ParentAggregatedEvidence(
            parent_doc_id=doc_id,
            primary_source_id=source_ids[0] if source_ids else "",
            source_ids=source_ids,
            aggregated_chunk_ids=[c[1] for c in final_chunks if c[1]],
            chunk_indices=[c[0] for c in final_chunks],
            pmid=lead.get("pmid"),
            source_url=str(lead.get("source_url") or ""),
            title=str(lead.get("title") or ""),
            domain=str(lead.get("domain") or "biomedical").lower(),
            combined_text=combined_text,
            aggregation_applied=applied,
            aggregation_mode=mode,
        )
        aggregated_list.append(agg_obj)
        provenance_summary.append(
            {
                "parent_doc_id": doc_id,
                "source_ids": source_ids,
                "aggregated_chunk_ids": agg_obj.aggregated_chunk_ids,
                "pmid": agg_obj.pmid,
                "source_url": agg_obj.source_url,
                "aggregation_applied": applied,
                "aggregation_mode": mode,
            }
        )

    return aggregated_list, {"aggregation_applied": any_aggregated, "groups": provenance_summary}


def assess_context_adequacy(
    claim_text: str,
    evidence_text: str,
    source_meta: dict[str, Any] | None = None,
    aggregated_evidence: ParentAggregatedEvidence | None = None,
    all_cited_sources: list[dict[str, Any]] | None = None,
) -> ContextAdequacyResult:
    """Assess whether retrieved evidence contains sufficient context to evaluate the biomedical claim."""
    meta = source_meta or {}
    clean_claim = (claim_text or "").strip()
    clean_ev = (evidence_text or "").strip()
    words_ev = clean_ev.split()
    ev_lower = clean_ev.lower()
    ev_upper = clean_ev.upper()

    parent_doc_id = (
        aggregated_evidence.parent_doc_id
        if aggregated_evidence and aggregated_evidence.parent_doc_id
        else str(meta.get("document_id") or meta.get("parent_doc_id") or "").strip()
    )
    chunk_id = str(meta.get("chunk_id") or "").strip()
    chunk_idx = parse_chunk_index(chunk_id, meta.get("chunk_index"))
    total_chunks = int(meta.get("total_chunks") or (max(aggregated_evidence.chunk_indices) if aggregated_evidence and aggregated_evidence.chunk_indices else chunk_idx))
    parent_available = bool(parent_doc_id)

    if len(words_ev) < 3:
        return ContextAdequacyResult(
            adequate=False,
            reason="Retrieved passage is empty or too short (< 3 words) for reliable NLI evaluation.",
            parent_doc_id=parent_doc_id,
            parent_document_available=parent_available,
            context_word_count=len(words_ev),
        )

    # Check chunk-boundary fragmentation
    agg_applied = bool(aggregated_evidence and aggregated_evidence.aggregation_applied)
    starts_with_intro = any(marker in ev_lower for marker in _ABSTRACT_OPENING_MARKERS)
    has_findings_section = any(marker in ev_lower for marker in _ABSTRACT_FINDING_MARKERS)
    starts_mid_text = bool(clean_ev) and clean_ev[0].islower()

    missing_dir = "none"
    fragmented = False
    if not agg_applied:
        missing_prev = chunk_idx > 1 or starts_mid_text
        missing_next = (chunk_idx < total_chunks) or (starts_with_intro and not has_findings_section)
        if missing_prev and missing_next:
            missing_dir = "both"
            fragmented = True
        elif missing_prev:
            missing_dir = "preceding"
            fragmented = True
        elif missing_next:
            missing_dir = "following"
            fragmented = True

    # Entity & drug preservation
    claim_entities = _extract_drug_or_proper_terms(clean_claim)
    ev_entities = _extract_drug_or_proper_terms(clean_ev)
    preserved_entities: list[str] = []
    missing_entities: list[str] = []
    for ent in sorted(claim_entities):
        if ent in ev_entities or ent in ev_upper:
            preserved_entities.append(ent)
        else:
            missing_entities.append(ent)

    # Identify drug/chemical names missing specifically
    drug_missing = [
        e for e in missing_entities
        if re.search(r"(?:MAB|NIB|VIR|STATIN|PRIL|AMINE|MATE|OL|AZOLE|MYCIN)$", e)
    ]

    # Numerical preservation check (if fragmented/long context dropped numbers)
    claim_nums = _extract_numeric_tokens(clean_claim)
    missing_nums = [n for n in claim_nums if n not in ev_lower]
    nums_preserved = len(missing_nums) == 0

    # Negation preservation check
    claim_words = set(re.findall(r"[a-z]+", clean_claim.lower()))
    ev_words = set(re.findall(r"[a-z]+", ev_lower))
    claim_has_neg = bool(claim_words & NEGATION_WORDS)
    ev_has_neg = bool(ev_words & NEGATION_WORDS)
    neg_risk = fragmented and (claim_has_neg != ev_has_neg)

    # Cross-passage synthesis check
    cross_req, _ = _is_multi_passage_synthesis(clean_claim, all_cited_sources)

    # Overlap ratio on content terms
    c_terms = _content_terms(clean_claim)
    e_terms = _content_terms(clean_ev)
    term_overlap = (len(c_terms & e_terms) / len(c_terms)) if c_terms else 0.0

    # Context adequacy decision rules (preserving adversarial mismatch detection when entity anchors exist)
    # 1. Zero shared entities/content overlap -> passage is off-topic / inadequate context
    if claim_entities and not preserved_entities and term_overlap < 0.2:
        return ContextAdequacyResult(
            adequate=False,
            reason=(
                "Retrieved passage lacks target biomedical entities present in the claim "
                f"(missing: {', '.join(missing_entities[:5])})."
            ),
            parent_doc_id=parent_doc_id,
            parent_document_available=parent_available,
            chunk_boundary_fragmented=fragmented,
            missing_context_direction=missing_dir,
            preserved_entities=preserved_entities,
            missing_entities=missing_entities,
            negation_preserved=not neg_risk,
            negation_mismatch_risk=neg_risk,
            drug_names_preserved=len(drug_missing) == 0,
            missing_drug_names=drug_missing,
            numerical_values_preserved=nums_preserved,
            missing_numerical_values=missing_nums,
            cross_passage_support_required=cross_req,
            context_word_count=len(words_ev),
        )

    # 2. Intro/Methods-only chunk lacking RESULTS/CONCLUSION AND missing key target entities (e.g. Mixed S2 #c001)
    if starts_with_intro and not has_findings_section and missing_entities:
        return ContextAdequacyResult(
            adequate=False,
            reason=(
                "Retrieved chunk contains only abstract opening/methods text without experimental results/conclusion "
                f"and is missing claim entities ({', '.join(missing_entities[:5])}); requires parent-document results context."
            ),
            parent_doc_id=parent_doc_id,
            parent_document_available=parent_available,
            chunk_boundary_fragmented=True,
            missing_context_direction="following" if missing_dir == "none" else missing_dir,
            preserved_entities=preserved_entities,
            missing_entities=missing_entities,
            negation_preserved=not neg_risk,
            negation_mismatch_risk=neg_risk,
            drug_names_preserved=len(drug_missing) == 0,
            missing_drug_names=drug_missing,
            numerical_values_preserved=nums_preserved,
            missing_numerical_values=missing_nums,
            cross_passage_support_required=cross_req,
            context_word_count=len(words_ev),
        )

    # 3. Fragmented chunk missing negation or numerical context
    if fragmented and (neg_risk or not nums_preserved):
        return ContextAdequacyResult(
            adequate=False,
            reason=(
                "Chunk boundary fragmentation compromises negation or numerical value context required for safe BioNLI evaluation."
            ),
            parent_doc_id=parent_doc_id,
            parent_document_available=parent_available,
            chunk_boundary_fragmented=True,
            missing_context_direction=missing_dir,
            preserved_entities=preserved_entities,
            missing_entities=missing_entities,
            negation_preserved=not neg_risk,
            negation_mismatch_risk=neg_risk,
            drug_names_preserved=len(drug_missing) == 0,
            missing_drug_names=drug_missing,
            numerical_values_preserved=nums_preserved,
            missing_numerical_values=missing_nums,
            cross_passage_support_required=cross_req,
            context_word_count=len(words_ev),
        )

    return ContextAdequacyResult(
        adequate=True,
        reason="Retrieved evidence provides adequate entity and discourse context for BioNLI mechanistic evaluation.",
        parent_doc_id=parent_doc_id,
        parent_document_available=parent_available,
        chunk_boundary_fragmented=fragmented,
        missing_context_direction=missing_dir,
        preserved_entities=preserved_entities,
        missing_entities=missing_entities,
        negation_preserved=not neg_risk,
        negation_mismatch_risk=neg_risk,
        drug_names_preserved=len(drug_missing) == 0,
        missing_drug_names=drug_missing,
        numerical_values_preserved=nums_preserved,
        missing_numerical_values=missing_nums,
        cross_passage_support_required=cross_req,
        context_word_count=len(words_ev),
    )
