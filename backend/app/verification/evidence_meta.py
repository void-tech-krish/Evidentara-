"""Evidence-Meta Statement Classification for Evidentara.

Distinguishes between:
1. Clinical factual claims:
   Assertional propositions about diseases, symptoms, diagnoses, biological functions,
   pharmacology, treatments, and clinical outcomes.
   -> Sent to domain NLI verifiers (ModernBERT-MedNLI / BioNLI-BiomedBERT).

2. Evidence-coverage & retrieval-limitation statements:
   Propositions describing whether retrieved passages or sources contain sufficient information
   (e.g., "The retrieved evidence does not explain heart failure", "Heart failure is only
   referenced by a link without content in the evidence", "The available passages do not
   establish the requested difference").
   -> NOT sent to domain NLI models.
   -> Assigned ClaimVerificationStatus.NOT_EVALUATED with transparent applicability reason.
   -> Does not increment contradiction count or trigger false red contradiction alerts.
   -> Does not count as supported clinical facts.
"""

from __future__ import annotations

import re

# Evidence context references (retrieved RAG documents, passages, sources, or explicit citations)
# NOTE: Bare "evidence" without a RAG qualifier ("the", "provided", "retrieved", "available", "cited",
# "given", "supplied", "above") is intentionally excluded so clinical statements like
# "No evidence supports home-use AEDs" are NOT swallowed as meta-statements.
EVIDENCE_CONTEXT_PATTERN = re.compile(
    r"\b(?:the\s+)(?:(?:provided|retrieved|available|cited|given|supplied|above)\s+)?(?:evidence|passages?|sources?|documents?|snippets?|context|texts?)\b|"
    r"\b(?:provided|retrieved|available|cited|given|supplied|above)\s+(?:evidence|passages?|sources?|documents?|snippets?|context|texts?)\b|"
    r"\b(?:passages?|snippets?|sources?)\b|"
    r"\bin\s+(?:the\s+)?(?:(?:provided|retrieved|available|cited)\s+)?(?:evidence|passages?|sources?|documents?|snippets?|context|texts?)\b|"
    r"\b(?:source|sources)\s+\[?S\d+\]?|"
    r"\b\[?S\d+\]?\s+(?:only\s+)?(?:contains?|provides?|references?|links?)",
    re.IGNORECASE,
)

# Coverage limitation and absence predicates
COVERAGE_LIMITATION_PATTERN = re.compile(
    r"\b(?:does|do|did)\s+not\s+(?:define|describe|explain|establish|contain|mention|state|provide|address|differentiate|distinguish|detail|cover|include|discuss|specify|clarify|compare|indicate|report|show|support)\b|"
    r"\b(?:is|are|was|were)\s+not\s+(?:defined|described|explained|established|contained|mentioned|stated|provided|addressed|detailed|covered|found|included|discussed|specified|clarified|compared|supported)\b|"
    r"\b(?:is|are|was|were)\s+(?:only|merely|just)?\s*(?:referenced|mentioned|listed|accessible|linked|pointed)\s+(?:by|to|via)\s+(?:a\s+)?(?:link|url|reference)\b|"
    r"\bonly\s+(?:provides?|contains?|includes?|gives?|lists?|offers?)\s+(?:a\s+)?(?:reference\s+)?(?:link|url)\b|"
    r"\bonly\s+(?:a\s+)?(?:reference\s+)?link\s+(?:is\s+)?(?:available|provided)\b|"
    r"\bwithout\s+(?:substantive\s+|clinical\s+)?content\b|"
    r"\b(?:no|insufficient|lacks?)\s+(?:substantive\s+|clinical\s+)?(?:information|evidence|data|details|content|definition|explanation|description|comparison|mention|discussion)\b|"
    r"\bnot\s+establish\s+(?:the\s+)?(?:requested\s+)?difference\b|"
    r"\bdoes\s+not\s+provide\s+sufficient\s+information\b|"
    r"\bno\s+mention\s+of\b|"
    r"\blacks?\s+(?:information|details|evidence|content|clinical\s+content)\b|"
    r"\bcannot\s+be\s+(?:determined|verified|compared|established|answered)\s+(?:from|using)\b|"
    r"\blacks?\s+(?:sufficient|adequate)\s+(?:evidence|information)\b",
    re.IGNORECASE,
)

# Standalone coverage / abstention phrases
STANDALONE_COVERAGE_PATTERN = re.compile(
    r"^(?:only\s+a\s+(?:reference\s+)?link\s+is\s+(?:available|provided)|"
    r"evidence[- ]coverage\s+limitation\b|"
    r"no\s+information\s+is\s+(?:available|provided)|"
    r"evidence\s+is\s+insufficient|"
    r"insufficient\s+evidence\s+was\s+found|"
    r"the\s+(?:provided\s+|retrieved\s+|available\s+)?evidence\s+does\s+not\s+(?:contain|define|describe|explain|establish|provide|address)|"
    r"the\s+(?:provided\s+|retrieved\s+|available\s+)?passages?\s+(?:do|does)\s+not\s+(?:contain|define|describe|explain|establish|provide|address))",
    re.IGNORECASE,
)


def is_evidence_meta_statement(claim_text: str) -> tuple[bool, str]:
    """Classify whether a proposition is an evidence-coverage statement rather than a clinical factual claim.

    Args:
        claim_text: Atomic proposition text extracted from LLM answer.

    Returns:
        tuple[bool, str]: (is_meta, reason_explanation).
    """
    text = claim_text.strip()
    if not text:
        return False, ""

    if STANDALONE_COVERAGE_PATTERN.search(text):
        return True, "Evidence-coverage statement describing passage availability, not a testable clinical factual claim."

    has_evidence_ref = bool(EVIDENCE_CONTEXT_PATTERN.search(text))
    has_coverage_lim = bool(COVERAGE_LIMITATION_PATTERN.search(text))

    if has_evidence_ref and has_coverage_lim:
        return True, "Evidence-coverage statement describing passage availability, not a testable clinical factual claim."

    return False, ""
