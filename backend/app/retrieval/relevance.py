"""Query-to-Evidence Relevance Assessment, Partial Coverage Detection, and Emergency Safety Gating.

Determines at the post-retrieval boundary whether retrieved candidates support:
1. GROUNDED ANSWER (`grounded`)
2. PARTIALLY GROUNDED ANSWER (`partially_grounded`)
3. UNGROUNDED AI FALLBACK (`not_supported_by_retrieved_evidence`)

Never fabricates retrieval scores or modifies underlying BM25/FAISS/RRF/Cross-Encoder rankings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.retrieval.comparative import decompose_comparative_query, is_stub_link_chunk
from app.retrieval.query_understanding import ABBREVIATION_EXPANSIONS, analyze_query

# Stopwords stripped before isolating core medical/biomedical query concepts
_QUERY_BOILERPLATE_STOPWORDS = frozenset({
    "what", "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "for", "to", "with",
    "and", "or", "from", "by", "at", "as", "into", "between", "versus", "vs", "how", "does", "do",
    "did", "can", "could", "should", "would", "may", "might", "if", "me", "my", "you", "your",
    "when", "where", "why", "which", "who", "whom", "tell", "explain", "describe", "define",
    "compare", "comparison", "difference", "differences", "distinction", "distinctions", "differ",
    "symptom", "symptoms", "sign", "signs", "cause", "causes", "caused", "treatment", "treatments",
    "treat", "treated", "therapy", "diagnosis", "diagnose", "diagnosed", "prevention", "prevent",
    "risk", "factors", "factor", "clinical", "medical", "condition", "conditions", "disease",
    "diseases", "disorder", "disorders", "syndrome", "patient", "patients", "recommended",
    "recommendation", "recommendations", "dosage", "dose", "doses", "mechanism", "mechanisms",
    "pathway", "pathways", "role", "function", "functions", "biological", "molecular", "level",
    "body", "human", "people", "someone", "have", "has", "get", "getting", "take", "manage",
    "management", "overview", "information", "related", "associated", "effect", "effects",
})

# Domain synonyms complementing query_understanding for strict topical verification
_TOPICAL_SYNONYM_MAP: dict[str, tuple[str, ...]] = {
    "ringworm": ("tinea", "dermatophytosis", "dermatophyte"),
    "dermatophytosis": ("tinea", "ringworm", "dermatophyte"),
    "tinea": ("ringworm", "dermatophytosis"),
    "snakebite": ("snake", "snakebite", "venomous snake", "envenomation"),
    "snake": ("snakebite", "envenomation", "venom"),
    "heart": ("cardiac", "myocardial"),
    "attack": ("infarction",),
    "hypertension": ("high blood pressure",),
    "diabetes": ("diabetic",),
    "cancer": ("carcinoma", "tumor", "tumour", "neoplasm", "malignancy"),
}

# Urgent / emergency clinical presentation patterns (Section 5 safety gating)
_EMERGENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("snakebite", re.compile(r"\bsnake\s*bites?\b|\bbitten\s+by\s+a\s+snake\b", re.IGNORECASE)),
    ("chest_pain", re.compile(r"\bsevere\s+chest\s+pain\b|\bchest\s+pain\b", re.IGNORECASE)),
    ("cardiac_arrest", re.compile(r"\b(?:cardiac\s+arrest|heart\s+stopped|not\s+breathing\s+and\s+unresponsive)\b", re.IGNORECASE)),
    ("stroke", re.compile(r"\b(?:having\s+a\s+stroke|stroke\s+symptoms|sudden\s+weakness|face\s+drooping|slurred\s+speech|what\s+should\s+i\s+do.+\bstroke\b)\b", re.IGNORECASE)),
    ("poisoning", re.compile(r"\b(?:poisoning|poisoned|swallowed\s+poison|chemical\s+ingestion|drug\s+overdose)\b", re.IGNORECASE)),
    ("severe_allergic_reaction", re.compile(r"\b(?:severe\s+allergic\s+reaction|anaphylaxis|anaphylactic)\b", re.IGNORECASE)),
    ("severe_breathing_difficulty", re.compile(r"\b(?:severe\s+breathing\s+difficulty|difficulty\s+breathing|trouble\s+breathing|cannot\s+breathe|can't\s+breathe|shortness\s+of\s+breath\s+emergency)\b", re.IGNORECASE)),
)

_URGENT_ACTION_QUERY_RE = re.compile(
    r"\b(?:what\s+should\s+(?:i|we|someone)\s+do|first\s+aid|emergency|right\s+now|immediately|if\s+(?:a|someone)\b)\b",
    re.IGNORECASE,
)

# Acute-care terms expected if an urgent-action query claims to be answered from retrieval
_ACUTE_CARE_TERMS = frozenset({
    "911", "emergency", "emergency department", "emergency room", "emergency medical",
    "emergency care", "emergency services", "hospital", "first aid", "envenomation",
    "antivenom", "antivenin", "epinephrine", "epipen", "cpr", "defibrillation",
    "poison control", "antidote", "call for help", "airway",
})

_NON_EMERGENCY_DISMISSALS = (
    "rarely are life-threatening",
    "rarely life-threatening",
    "seldom life-threatening",
    "usually not serious",
)

# Cross-encoder score thresholds calibrated empirically per reranker architecture
MEDICAL_RERANKER_MIN_LOGIT = 0.5
MEDICAL_COMPARATIVE_ENTITY_MIN_LOGIT = 0.1
BIOMEDICAL_MEDCPT_MIN_SCORE = 0.35


@dataclass
class EvidenceCoverageAssessment:
    """Structured post-retrieval relevance and adequacy verdict."""

    mode: str  # "grounded" | "partially_grounded" | "ungrounded_fallback"
    relevant_evidence: list[dict[str, Any]] = field(default_factory=list)
    irrelevant_evidence: list[dict[str, Any]] = field(default_factory=list)
    covered_aspects: list[str] = field(default_factory=list)
    missing_aspects: list[str] = field(default_factory=list)
    is_emergency_urgent: bool = False
    emergency_triggers: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize coverage assessment for API ChatResponse."""
        return {
            "relevant_evidence_found": len(self.relevant_evidence) > 0,
            "evidence_sufficient": self.mode == "grounded",
            "coverage_mode": self.mode,
            "covered_aspects": list(self.covered_aspects),
            "missing_aspects": list(self.missing_aspects),
            "is_emergency_urgent": self.is_emergency_urgent,
            "emergency_triggers": list(self.emergency_triggers),
            "reason": self.reason,
        }


def detect_urgent_medical_query(query: str) -> tuple[bool, list[str]]:
    """Detect potentially urgent clinical inquiries requiring emergency safety gating."""
    clean = (query or "").strip()
    if not clean:
        return False, []

    triggers: list[str] = []
    for name, pattern in _EMERGENCY_PATTERNS:
        if pattern.search(clean):
            triggers.append(name)

    if not triggers:
        return False, []

    # Informational comparison like "What is the difference between heart failure and cardiac arrest?"
    # is comparative education rather than an active patient emergency; acute action/symptom prompts trigger safety gating.
    is_comp, _, _, _ = decompose_comparative_query(clean)
    if is_comp and not _URGENT_ACTION_QUERY_RE.search(clean):
        return False, triggers

    return True, triggers


def _extract_focus_tokens(text: str) -> list[str]:
    """Extract informative domain/entity tokens ignoring conversational boilerplate."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())
    focus: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in _QUERY_BOILERPLATE_STOPWORDS or len(tok) < 2:
            continue
        # Basic singularization for plurals like bites -> bite
        if tok not in seen:
            seen.add(tok)
            focus.append(tok)
    return focus


def _token_variants(tok: str) -> set[str]:
    """Generate lexical & clinical synonym variants for a single focus token."""
    variants = {tok}
    if tok.endswith("s") and len(tok) > 4:
        variants.add(tok[:-1])
    for alt in ABBREVIATION_EXPANSIONS.get(tok, ()):
        variants.add(alt.lower())
    for alt in _TOPICAL_SYNONYM_MAP.get(tok, ()):
        variants.add(alt.lower())
    return variants


def _text_matches_token(text_lower: str, tok: str) -> bool:
    for var in _token_variants(tok):
        if " " in var:
            if var in text_lower:
                return True
        elif re.search(rf"\b{re.escape(var)}\b", text_lower):
            return True
    return False


def _passage_text_lower(chunk: dict[str, Any]) -> str:
    title = str(chunk.get("title") or "").strip()
    snippet = str(chunk.get("snippet") or chunk.get("text") or "").strip()
    return f"{title}\n{snippet}".lower()


def _aspect_covered_in_passages(aspect: str, passages: list[dict[str, Any]]) -> bool:
    """Check whether a specific entity or clinical aspect has substantive support."""
    aspect_clean = aspect.strip().lower()
    if not aspect_clean:
        return False

    q_info = analyze_query(aspect_clean)
    aspect_tokens = _extract_focus_tokens(aspect_clean)
    alt_phrases = [aspect_clean] + [e.lower() for e in q_info.matched_expansions]

    for ch in passages:
        txt = _passage_text_lower(ch)
        if any(p and p in txt for p in alt_phrases):
            return True
        if aspect_tokens:
            hits = sum(1 for t in aspect_tokens if _text_matches_token(txt, t))
            needed = len(aspect_tokens) if len(aspect_tokens) <= 2 else max(2, int(len(aspect_tokens) * 0.6))
            if hits >= needed:
                return True
    return False


def _is_chunk_topically_relevant(
    *,
    chunk: dict[str, Any],
    query: str,
    focus_tokens: list[str],
    domain: str,
    is_urgent_action: bool,
    emergency_triggers: list[str],
    is_comparative: bool,
) -> bool:
    """Assess whether an individual retrieved passage is genuinely relevant to the query."""
    snippet = str(chunk.get("snippet") or chunk.get("text") or "").strip()
    if not snippet or is_stub_link_chunk(snippet):
        return False

    txt = _passage_text_lower(chunk)

    # 1. Cross-Encoder score check (when reranker_score is populated)
    raw_rerank = chunk.get("reranker_score")
    reranker_model = str(chunk.get("reranker_model") or "").lower()
    chunk_domain = str(chunk.get("domain") or domain).lower()
    is_medcpt = "medcpt" in reranker_model or (chunk_domain == "biomedical" and raw_rerank is not None and 0.0 <= float(raw_rerank) <= 1.0001)

    if raw_rerank is not None:
        score = float(raw_rerank)
        min_thresh = BIOMEDICAL_MEDCPT_MIN_SCORE if is_medcpt else (
            MEDICAL_COMPARATIVE_ENTITY_MIN_LOGIT if is_comparative else MEDICAL_RERANKER_MIN_LOGIT
        )
        if score < min_thresh:
            return False

    # 2. Focus concept check (guards against spurious high-logit hits on tangential articles)
    if focus_tokens:
        matched = [t for t in focus_tokens if _text_matches_token(txt, t)]
        if not matched:
            return False
        # Require high-specificity alphanumeric tokens (e.g. "zyx-999", "tp53", "brca1") if present
        identifier_tokens = [t for t in focus_tokens if any(ch.isdigit() for ch in t) or "-" in t]
        if identifier_tokens and not any(_text_matches_token(txt, t) for t in identifier_tokens):
            return False

        # For single-entity non-comparative queries with >1 focus tokens, avoid matching solely generic modifier words
        if not is_comparative and len(focus_tokens) >= 2 and len(matched) == 1:
            generic_modifiers = {"acute", "chronic", "severe", "mild", "primary", "secondary", "type"}
            if matched[0] in generic_modifiers:
                return False

    # 3. Urgent emergency action adequacy check: generic prevention bullets without acute-care guidance
    # (e.g., MedQuAD "Animal Bites" saying "rarely are life-threatening" / "venomous snakes" on
    # "What should I do if a snake bites me?") are clinically inadequate for acute guidance.
    if is_urgent_action and emergency_triggers:
        if any(phrase in txt for phrase in _NON_EMERGENCY_DISMISSALS):
            return False
        if "snakebite" in emergency_triggers and not any(
            term in txt for term in ("snakebite", "snake bite", "envenomation", "antivenom", "antivenin")
        ):
            # Require explicit emergency escalation alongside "snake" rather than prevention-only mention
            if not (
                _text_matches_token(txt, "snake")
                and any(re.search(rf"\b{re.escape(term)}\b", txt) for term in ("911", "emergency", "hospital"))
            ):
                return False
        has_trigger_subject = any(
            any(_text_matches_token(txt, tok) for tok in trig.split("_"))
            for trig in emergency_triggers
        )
        has_acute_care = any(re.search(rf"\b{re.escape(term)}\b", txt) for term in _ACUTE_CARE_TERMS)
        if not (has_trigger_subject and has_acute_care):
            return False

    return True


def assess_evidence_relevance_and_coverage(
    *,
    query: str,
    domain: str,
    candidates: list[dict[str, Any]],
) -> EvidenceCoverageAssessment:
    """Evaluate retrieved candidates and classify query into grounded / partially_grounded / ungrounded_fallback."""
    clean_q = (query or "").strip()
    is_urgent, emergency_triggers = detect_urgent_medical_query(clean_q)
    is_urgent_action = is_urgent and bool(_URGENT_ACTION_QUERY_RE.search(clean_q) or "snakebite" in emergency_triggers)

    if not candidates:
        return EvidenceCoverageAssessment(
            mode="ungrounded_fallback",
            relevant_evidence=[],
            irrelevant_evidence=[],
            covered_aspects=[],
            missing_aspects=[],
            is_emergency_urgent=is_urgent,
            emergency_triggers=emergency_triggers,
            reason="No sufficiently relevant supporting passages were retrieved.",
        )

    is_comp, e1, e2, _ = decompose_comparative_query(clean_q)
    q_info = analyze_query(clean_q)
    focus_tokens = _extract_focus_tokens(clean_q)

    relevant: list[dict[str, Any]] = []
    irrelevant: list[dict[str, Any]] = []

    for ch in candidates:
        if _is_chunk_topically_relevant(
            chunk=ch,
            query=clean_q,
            focus_tokens=focus_tokens,
            domain=domain,
            is_urgent_action=is_urgent_action,
            emergency_triggers=emergency_triggers,
            is_comparative=is_comp,
        ):
            relevant.append(dict(ch))
        else:
            marked = dict(ch)
            marked["retrieved_not_used"] = True
            marked["cited"] = False
            irrelevant.append(marked)

    if not relevant:
        return EvidenceCoverageAssessment(
            mode="ungrounded_fallback",
            relevant_evidence=[],
            irrelevant_evidence=irrelevant,
            covered_aspects=[],
            missing_aspects=([e1, e2] if is_comp and e1 and e2 else focus_tokens[:4]),
            is_emergency_urgent=is_urgent,
            emergency_triggers=emergency_triggers,
            reason="Retrieved candidates did not meet clinical/scientific relevance criteria for the query.",
        )

    # Check multi-entity comparative or multi-part aspect coverage across relevant passages
    if is_comp and e1 and e2:
        e1_cov = _aspect_covered_in_passages(e1, relevant)
        e2_cov = _aspect_covered_in_passages(e2, relevant)
        covered = [e for e, ok in ((e1, e1_cov), (e2, e2_cov)) if ok]
        missing = [e for e, ok in ((e1, e1_cov), (e2, e2_cov)) if not ok]
        if covered and missing:
            return EvidenceCoverageAssessment(
                mode="partially_grounded",
                relevant_evidence=relevant,
                irrelevant_evidence=irrelevant,
                covered_aspects=covered,
                missing_aspects=missing,
                is_emergency_urgent=is_urgent,
                emergency_triggers=emergency_triggers,
                reason=f"Retrieved evidence covers {', '.join(covered)} but lacks sufficient information on {', '.join(missing)}.",
            )
        if not covered:
            all_irrel = []
            for ch in candidates:
                m = dict(ch)
                m["retrieved_not_used"] = True
                m["cited"] = False
                all_irrel.append(m)
            return EvidenceCoverageAssessment(
                mode="ungrounded_fallback",
                relevant_evidence=[],
                irrelevant_evidence=all_irrel,
                covered_aspects=[],
                missing_aspects=[e1, e2],
                is_emergency_urgent=is_urgent,
                emergency_triggers=emergency_triggers,
                reason=f"Retrieved passages do not sufficiently cover either '{e1}' or '{e2}'.",
            )
        return EvidenceCoverageAssessment(
            mode="grounded",
            relevant_evidence=relevant,
            irrelevant_evidence=irrelevant,
            covered_aspects=covered,
            missing_aspects=[],
            is_emergency_urgent=is_urgent,
            emergency_triggers=emergency_triggers,
            reason="Relevant supporting evidence retrieved for all comparative entities.",
        )

    if q_info.is_multipart:
        aspect_names = ("causes", "symptoms", "diagnosis", "treatments", "risk factors", "prevention")
        requested = [a for a in aspect_names if a in clean_q.lower() or a.rstrip("s") in clean_q.lower()]
        if len(requested) >= 2:
            cov_aspects = [a for a in requested if _aspect_covered_in_passages(a, relevant)]
            miss_aspects = [a for a in requested if a not in cov_aspects]
            if cov_aspects and miss_aspects:
                return EvidenceCoverageAssessment(
                    mode="partially_grounded",
                    relevant_evidence=relevant,
                    irrelevant_evidence=irrelevant,
                    covered_aspects=cov_aspects,
                    missing_aspects=miss_aspects,
                    is_emergency_urgent=is_urgent,
                    emergency_triggers=emergency_triggers,
                    reason=f"Retrieved evidence covers {', '.join(cov_aspects)} but lacks coverage for {', '.join(miss_aspects)}.",
                )

    return EvidenceCoverageAssessment(
        mode="grounded",
        relevant_evidence=relevant,
        irrelevant_evidence=irrelevant,
        covered_aspects=focus_tokens[:4],
        missing_aspects=[],
        is_emergency_urgent=is_urgent,
        emergency_triggers=emergency_triggers,
        reason="Relevant supporting evidence passages were retrieved.",
    )
