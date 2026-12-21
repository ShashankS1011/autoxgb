"""Assistant module for AutoXGBoost.

Provides conversational AI and intelligent suggestions.
"""

from autoxgb.assistant.conversational import ConversationalAssistant, Intent
from autoxgb.assistant.suggestions import (
    SuggestionsEngine,
    Suggestion,
    SuggestionType,
    Priority,
)

__all__ = [
    "ConversationalAssistant",
    "Intent",
    "SuggestionsEngine",
    "Suggestion",
    "SuggestionType",
    "Priority",
]
