"""Domain classification and routing definitions for Evidentara.

Phase 1 supports manual domain routing across Medical, Biomedical, and Mixed domains.
Automated classifier routing (ML/NLI-based) is planned for Phase 2.
"""

from enum import StrEnum


class Domain(StrEnum):
    """Supported knowledge and inquiry domains in Evidentara."""

    MEDICAL = "medical"
    BIOMEDICAL = "biomedical"
    MIXED = "mixed"


class DomainClassifier:
    """Domain classifier interface (Phase 2 Component).

    In Phase 1, domain selection is provided manually via request parameters.
    In Phase 2, this class will provide zero-shot and fine-tuned routing.
    """

    @staticmethod
    def classify(query: str) -> Domain:
        """Placeholder classifier method for Phase 2 implementation."""
        # Phase 1: Default fallback when routing is invoked without manual tag
        return Domain.MEDICAL
