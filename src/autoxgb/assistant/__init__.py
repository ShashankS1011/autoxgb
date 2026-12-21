"""Assistant module for AutoXGBoost.

Provides intelligent suggestions.
"""

from autoxgb.assistant.suggestions import (
    SuggestionsEngine,
    Suggestion,
    SuggestionType,
    Priority,
)

__all__ = [
    "SuggestionsEngine",
    "Suggestion",
    "SuggestionType",
    "Priority",
]
