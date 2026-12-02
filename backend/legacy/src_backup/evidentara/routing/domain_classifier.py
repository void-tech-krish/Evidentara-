"""Domain classification placeholder for Evidentara.

NOTE: Automatic domain classification is planned for Phase 2.
In Phase 1, domain selection is manual as per research specification.
"""

from enum import StrEnum


class Domain(StrEnum):
    """Supported research domains in Evidentara."""

    MEDICAL = "medical"
    BIOMEDICAL = "biomedical"


# Automatic domain routing pipeline will be implemented in Phase 2.
