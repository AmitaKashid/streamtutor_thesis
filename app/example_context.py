"""Choose example guidance using the student's visible words, not model output.

This is a deliberately conservative intent hint, not a source-verification or
hallucination detector. Retrieval and its evidence remain untouched. The
caller may pass the existing follow-up query, which can include one previous
visible *user* turn when the current request is elliptical.
"""
import re

_SOURCE = re.compile(
    r"\b(?:slides?|lecture\s+(?:slides?|notes?)|course\s+(?:materials?|notes?|slides?)|"
    r"textbook|pdf|(?:this|that|the|our|my|your|given|provided|course)\s+"
    r"(?:data\s*set|table|chart)|(?:attribute|column|feature)\s+[a-z]\d{1,3})\b",
    re.IGNORECASE,
)
_AVOID_SOURCE = re.compile(
    r"\b(?:without|avoid|no|not\s+(?:from|using)|do(?:n't|\s+not)\s+(?:use|mention))\s+"
    r"(?:the\s+|my\s+|your\s+)?(?:slides?|lecture\s+notes?|course\s+materials?|"
    r"data\s*set|table|chart|pdf)\b",
    re.IGNORECASE,
)


def example_context(student_query: str) -> str:
    """Return a source-aware or everyday example cue for this student query."""
    text = (student_query or "").strip()
    # An explicit request to avoid the source takes precedence. Remove the
    # negated mention before deciding whether another source was requested.
    text = _AVOID_SOURCE.sub(" ", text)
    return "source" if _SOURCE.search(text) else "everyday"
