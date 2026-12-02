"""Query Understanding, Terminology Normalization, and Multi-Part Decomposition (Step 2).

Provides auditable, non-destructive query enrichment strictly for local retrieval candidate
recall while preserving the user's verbatim query string for Cross-Encoder scoring,
LLM generation, and NLI verification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Unambiguous clinical and biomedical abbreviation/synonym mappings (lowercase key -> expansions)
ABBREVIATION_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "mi": ("myocardial infarction", "heart attack"),
    "ami": ("acute myocardial infarction",),
    "sca": ("sudden cardiac arrest", "cardiac arrest"),
    "hf": ("heart failure",),
    "chf": ("congestive heart failure", "heart failure"),
    "cad": ("coronary artery disease",),
    "htn": ("hypertension", "high blood pressure"),
    "dm": ("diabetes mellitus",),
    "t1dm": ("type 1 diabetes", "type 1 diabetes mellitus"),
    "t2dm": ("type 2 diabetes", "type 2 diabetes mellitus"),
    "copd": ("chronic obstructive pulmonary disease",),
    "tia": ("transient ischemic attack",),
    "ckd": ("chronic kidney disease",),
    "aki": ("acute kidney injury",),
    "ards": ("acute respiratory distress syndrome",),
    "pe": ("pulmonary embolism",),
    "dvt": ("deep vein thrombosis",),
    "afib": ("atrial fibrillation",),
    "gi": ("gastrointestinal",),
    "nsaid": ("nonsteroidal anti-inflammatory drug",),
    "nsaids": ("nonsteroidal anti-inflammatory drugs",),
    "acei": ("angiotensin-converting enzyme inhibitor",),
    "arb": ("angiotensin receptor blocker",),
    "tp53": ("p53", "tumor protein p53"),
    "p53": ("tp53", "tumor suppressor p53"),
    "erbb2": ("her2", "her2/neu"),
    "her2": ("erbb2",),
    "vegf": ("vascular endothelial growth factor",),
    "egfr": ("epidermal growth factor receptor",),
    "tnf": ("tumor necrosis factor",),
    "tnf-alpha": ("tumor necrosis factor alpha",),
    "il-6": ("interleukin-6",),
    "il-1b": ("interleukin-1 beta",),
    "ros": ("reactive oxygen species",),
    "emt": ("epithelial-mesenchymal transition",),
    "brca1": ("breast cancer 1",),
    "brca2": ("breast cancer 2",),
    "mrna": ("messenger rna",),
    "sars-cov-2": ("covid-19", "coronavirus"),
    "hiv": ("human immunodeficiency virus",),
    "aids": ("acquired immunodeficiency syndrome",),
}

# Bidirectional canonical synonym lookup for entity matching & sparse/dense expansion
CLINICAL_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("heart attack", "myocardial infarction", "acute myocardial infarction"),
    ("high blood pressure", "hypertension"),
    ("blood sugar", "blood glucose", "glucose"),
    ("cancer", "carcinoma", "malignancy", "neoplasm"),
    ("kidney failure", "renal failure", "end-stage renal disease"),
    ("stroke", "cerebrovascular accident"),
    ("cardiac arrest", "sudden cardiac arrest"),
    ("heart failure", "congestive heart failure"),
    ("programed cell death", "apoptosis", "programmed cell death"),
)

_MULTIPART_AND_RE = re.compile(
    r"^\s*(?:what\s+(?:are|is)\s+(?:the\s+)?(?:causes?|symptoms?|diagnosis|treatments?)\s+(?:and\s+(?:causes?|symptoms?|diagnosis|treatments?)\s+)?(?:of|for)\s+)(?P<entity>[^?.,;]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryAnalysis:
    """Structured query understanding output for retrieval enrichment."""

    original_query: str
    normalized_query: str
    expanded_query: str
    matched_expansions: list[str] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    is_multipart: bool = False


def expand_medical_query_terms(query: str, max_expansions: int = 3) -> tuple[str, list[str]]:
    """Expand unambiguous abbreviations and clinical synonyms for retrieval candidate matching.

    Never alters the caller's original query used by Cross-Encoder/LLM/NLI.
    """
    clean = query.strip()
    if not clean:
        return "", []

    lower = clean.lower()
    tokens = re.findall(r"\b[a-z0-9]+(?:-[a-z0-9]+)*\b", lower)
    expansions: list[str] = []

    for tok in tokens:
        if tok in ABBREVIATION_EXPANSIONS:
            for exp in ABBREVIATION_EXPANSIONS[tok]:
                if exp not in lower and exp not in expansions:
                    expansions.append(exp)
                    if len(expansions) >= max_expansions:
                        break
        if len(expansions) >= max_expansions:
            break

    if len(expansions) < max_expansions:
        for group in CLINICAL_SYNONYM_GROUPS:
            for phrase in group:
                if re.search(rf"\b{re.escape(phrase)}\b", lower):
                    for alt in group:
                        if alt != phrase and alt not in lower and alt not in expansions:
                            expansions.append(alt)
                            break
                if len(expansions) >= max_expansions:
                    break
            if len(expansions) >= max_expansions:
                break

    if not expansions:
        return clean, []
    return f"{clean} ({' ; '.join(expansions)})", expansions


def decompose_multipart_query(query: str) -> tuple[bool, list[str]]:
    """Decompose multi-aspect single-entity clinical questions into aspect sub-queries."""
    clean = query.strip()
    m = _MULTIPART_AND_RE.match(clean)
    if not m:
        return False, []
    entity = m.group("entity").strip().rstrip("?. ")
    if len(entity) < 2:
        return False, []

    aspect_keywords = ("causes", "symptoms", "diagnosis", "treatments", "risk factors", "prevention")
    found_aspects = [a for a in aspect_keywords if a in clean.lower() or a.rstrip("s") in clean.lower()]
    if len(found_aspects) < 2:
        return False, []

    sub_queries = [clean] + [f"{entity} {aspect}" for aspect in found_aspects[:4]]
    return True, sub_queries


def analyze_query(query: str) -> QueryAnalysis:
    """Analyze query for normalization, abbreviation/synonym expansion, and multi-part splitting."""
    clean = re.sub(r"\s+", " ", (query or "").strip())
    expanded, matched = expand_medical_query_terms(clean)
    is_multi, sub_qs = decompose_multipart_query(clean)
    return QueryAnalysis(
        original_query=query,
        normalized_query=clean,
        expanded_query=expanded,
        matched_expansions=matched,
        sub_queries=sub_qs if sub_qs else [clean],
        is_multipart=is_multi,
    )
