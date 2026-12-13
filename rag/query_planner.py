"""Conservative, deterministic parsing for explicit two-part comparisons.

This is not general question decomposition. If parsing is ambiguous, callers
should use the original question unchanged.
"""
from __future__ import annotations

import re

_TERMS = re.compile(r"[\w]", re.UNICODE)
_PREFIX = r'(?:please\s+|can\s+you\s+|could\s+you\s+)?'
_PATTERNS = (
    re.compile(_PREFIX + r'(?:compare|contrast)\s+(?P<a>.+?)\s+(?:with|to|versus|vs\.?|and)\s+(?P<b>.+)', re.I),
    re.compile(_PREFIX + r'(?:(?:what(?:\s+is|\s+are|\'s)|explain|describe)\s+)?(?:the\s+)?differences?\s+between\s+(?P<a>.+?)\s+and\s+(?P<b>.+)', re.I),
    re.compile(_PREFIX + r'how\s+(?:are|do|does)\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\s+(?:different|differ|compare)(?:\s+as\s+.+)?', re.I),
)


def comparison_parts(question: str) -> tuple[str, str] | None:
    text = ' '.join((question or '').split()).strip().rstrip('?! .')
    if not text or len(text) > 250:
        return None
    for pattern in _PATTERNS:
        match = pattern.fullmatch(text)
        if not match:
            continue
        left, right = (match.group(k).strip(' ,;:') for k in ('a', 'b'))
        # Avoid guessing how to split three or more things, quoted labels or
        # disjunctions; the ordinary full-question retriever handles them.
        if (not left or not right or len(left) > 100 or len(right) > 100
                or re.search(r'\b(?:and|or|versus|vs)\b', left, re.I)
                or re.search(r'\b(?:and|or|versus|vs)\b', right, re.I)
                or any(c in left + right for c in ('"', "'", '“', '”'))
                or not _TERMS.search(left) or not _TERMS.search(right)
                or left.casefold() == right.casefold()):
            return None
        return left, right
    return None
