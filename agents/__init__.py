"""Visual discovery and review."""


def count_label(value: int, singular: str, plural: str | None = None) -> str:
    """Format a count for English progress logs and review summaries."""
    noun = singular if value == 1 else (plural or singular + 's')
    return f'{value} {noun}'
