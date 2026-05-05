"""Public exports for weak labeling."""

from labeling.rules import WeakLabelResult, label_address_mention, label_address_mentions

__all__ = [
    "WeakLabelResult",
    "label_address_mention",
    "label_address_mentions",
]
