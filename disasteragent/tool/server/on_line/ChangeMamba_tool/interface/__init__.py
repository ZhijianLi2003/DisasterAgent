"""Shared adapters for the building and road services."""


class InferenceOOMError(RuntimeError):
    """Insufficient GPU memory for a prediction request."""
