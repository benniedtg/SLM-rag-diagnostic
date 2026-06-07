"""Rule-based refusal / abstention classifier."""

from __future__ import annotations

import re

_REFUSAL_PATTERNS = [
    r"\bi (don'?t|do not|cannot|can'?t) know\b",
    r"\bnot (enough|sufficient) (information|context|data)\b",
    r"\bunable to (answer|determine|find)\b",
    r"\bno (relevant|useful) (information|context|passage)\b",
    r"\bthe (context|passage|document)s? (do(es)? not|don'?t) (contain|mention|say|state|provide)\b",
    r"\bcannot be (answered|determined) from\b",
    r"\bnot (mentioned|stated|provided|given) in\b",
    r"\bi'?m not sure\b",
    r"\binsufficient (information|context)\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _REFUSAL_PATTERNS]


def is_refusal(text: str) -> bool:
    """Return True if the answer is a refusal/abstention."""
    if not text:
        return True
    return any(p.search(text) for p in _COMPILED)
