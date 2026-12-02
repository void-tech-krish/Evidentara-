"""Custom exception hierarchy for Evidentara Backend."""


class EvidentaraException(Exception):
    """Base exception for Evidentara application errors."""


class InvalidDomainError(EvidentaraException):
    """Raised when an unsupported domain is requested."""


class EmptyQueryError(EvidentaraException):
    """Raised when an empty or whitespace-only question is provided."""
