# prompts/registry.py
from __future__ import annotations

from typing import Optional

from . import socratic, inquiry, adaptive, collaborative

_STYLE_MAP = {
    "socratic": socratic.SYSTEM_PROMPT,
    "inquiry": inquiry.SYSTEM_PROMPT,
    "adaptive": adaptive.SYSTEM_PROMPT,
    "collaborative": collaborative.SYSTEM_PROMPT,
}

_TURN_CUES = {
    "socratic": socratic.TURN_CUE,
    "inquiry": inquiry.TURN_CUE,
    "adaptive": adaptive.TURN_CUE,
    "collaborative": collaborative.TURN_CUE,
}

_EXAMPLE_CUES = {
    "everyday": (
        "If an example helps or the student asks for one, use a small, familiar, "
        "self-contained hypothetical example. You may use retrieved course material "
        "to ground the explanation, but do not assume the student has seen it or "
        "use an unexplained slide table, dataset code, or invented dataset claim "
        "as the example. Do not imply the student chose an example introduced "
        "by an earlier assistant."
    ),
    "source": (
        "The student referred to source material or specific data. Address that "
        "request using the evidence available. Explain the necessary context so "
        "the student can follow without having the source open. Do not guess "
        "what codes mean, cells contain, or which split was chosen; say what "
        "is missing if the evidence does not establish it."
    ),
}


def get_style_prompt(style: str) -> str:
    style = (style or "socratic").strip().lower()
    if style not in _STYLE_MAP:
        raise ValueError(f"Unknown teaching style: {style}. Choose from {list(_STYLE_MAP.keys())}")
    return _STYLE_MAP[style]


def compose_prompt(
    *,
    style: str,
    user_query: str,
    context: Optional[str] = None,
    example_context: str = "everyday",
) -> str:
    """
    Compose a single plain-text prompt suitable for llama.cpp / text-generation backends.

    Layout is explicit:
      [SYSTEM] style instructions
      [CONTEXT] retrieved snippets (optional)
      [USER] question
      [ASSISTANT] response
    """
    sys_prompt = get_style_prompt(style).strip()
    uq = (user_query or "").strip()
    if example_context not in _EXAMPLE_CUES:
        raise ValueError(f"Unknown example context: {example_context}")

    parts = []
    parts.append("[SYSTEM]\n" + sys_prompt)

    if context:
        ctx = context.strip()
        parts.append("[CONTEXT]\n" + ctx)

    parts.append("[USER]\n" + uq)
    normalized_style = (style or "socratic").strip().lower()
    parts.append("[TEACHING TURN GUIDANCE]\n" + _TURN_CUES[normalized_style]
                 + "\n" + _EXAMPLE_CUES[example_context])
    parts.append("[ASSISTANT]\n")
    return "\n\n".join(parts)
