"""Common schemas and enumerations for Evidentara API."""

from enum import StrEnum

from pydantic import BaseModel


class DomainType(StrEnum):
    """Supported inquiry domain types."""

    MEDICAL = "medical"
    BIOMEDICAL = "biomedical"
    MIXED = "mixed"


class BaseApiResponse(BaseModel):
    """Base API response wrapper."""

    status: str = "success"
