# prompts/registry.py
from __future__ import annotations

from typing import Optional

from . import socratic, inquiry, adaptive, collaborative
from .common import make_style_prompt

_STYLE_MAP = {
    "socratic": socratic.SYSTEM_PROMPT,
    "inquiry": inquiry.SYSTEM_PROMPT,
    "adaptive": adaptive.SYSTEM_PROMPT,
    "collaborative": collaborative.SYSTEM_PROMPT,
}

_STYLE_MODULES = {
    "socratic": socratic,
    "inquiry": inquiry,
    "adaptive": adaptive,
    "collaborative": collaborative,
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


def get_style_method(style: str) -> str:
    style = (style or "socratic").strip().lower()
    if style not in _STYLE_MODULES:
        raise ValueError(f"Unknown teaching style: {style}. Choose from {list(_STYLE_MAP.keys())}")
    return _STYLE_MODULES[style].METHOD


def get_style_prompt(style: str, teaching_prompt: Optional[str] = None, *, output_mode: str = "spoken") -> str:
    style = (style or "socratic").strip().lower()
    default_method = get_style_method(style)
    if output_mode == "spoken" and (teaching_prompt is None or teaching_prompt == default_method):
        return _STYLE_MAP[style]
    method = default_method if teaching_prompt is None else teaching_prompt
    return make_style_prompt(method, output_mode=output_mode)


def compose_prompt(
    *,
    style: str,
    user_query: str,
    context: Optional[str] = None,
    example_context: str = "everyday",
    teaching_prompt: Optional[str] = None,
    output_mode: str = "spoken",
    retrieval_status: Optional[str] = None,
) -> str:
    """
    Compose a single plain-text prompt suitable for llama.cpp / text-generation backends.

    Layout is explicit:
      [SYSTEM] style instructions
      [CONTEXT] retrieved snippets (optional)
      [USER] question
      [ASSISTANT] response
    """
    # Validate here too: callers outside the web API must not be able to
    # bypass the same length and type checks used for a websocket update.
    from .teaching_profiles import validate_teaching_prompt
    teaching_prompt = validate_teaching_prompt(teaching_prompt)
    sys_prompt = get_style_prompt(style, teaching_prompt, output_mode=output_mode).strip()
    uq = (user_query or "").strip()
    if example_context not in _EXAMPLE_CUES:
        raise ValueError(f"Unknown example context: {example_context}")

    parts = []
    parts.append("[SYSTEM]\n" + sys_prompt)

    if context:
        ctx = context.strip()
        parts.append("[CONTEXT]\n" + ctx)

    if retrieval_status == 'low_support':
        parts.append("[COURSE EVIDENCE STATUS]\nNo clear match was found in the course slides. "
                     "Do not claim slide support. For a question specifically about the slides, "
                     "say the material could not be located and ask for details. For a general "
                     "question, answer from general knowledge if possible and briefly say it "
                     "was not checked against the slides.")
    elif retrieval_status not in (None, 'ready'):
        raise ValueError(f'Unknown retrieval status: {retrieval_status}')
    parts.append("[USER]\n" + uq)
    normalized_style = (style or "socratic").strip().lower()
    is_custom = teaching_prompt is not None and teaching_prompt != get_style_method(normalized_style)
    if is_custom:
        # A stock style cue must not silently undo an edited teaching method
        # (for example, requiring a question after the student removed it).
        guidance = ("Follow the selected teaching approach while answering the student's request. "
                    "Keep examples understandable and do not invent facts or source details.")
    else:
        guidance = _TURN_CUES[normalized_style] + "\n" + _EXAMPLE_CUES[example_context]
    parts.append("[TEACHING TURN GUIDANCE]\n" + guidance)
    delivery = {
        "spoken": "This answer will be spoken: use natural, connected sentences rather than visual formatting. Do not output diagrams, diagram code, or Mermaid blocks.",
        "written": ("Use concise Markdown. Prefer a compact Markdown table for a confusion matrix; label rows and columns. "
                    "Use at most one useful visual: a decision tree, process flowchart, scatter plot for paired numeric relationships, or bar chart for category comparisons. "
                    "Honor requests for no visual; omit if it adds little or values are missing. Explain it nearby; never replace the explanation. "
                    "Never invent real or slide data; mark made-up examples hypothetical. Distinguish priors, likelihoods, scores and posteriors; Naive Bayes comparisons need class priors.\n"
                    "For a hypothetical decision-tree example, end with a fenced tutor-tree JSON block (opening line ```tutor-tree); the app computes and explains its paths using information gain. "
                    "Use keys origin, title, features, target, rows. Set origin to hypothetical; features is an array of 1-3 meaningful categorical names; "
                    "rows is an array of 4-12 arrays of strings, each containing one value per feature followed by its class. At most 3 values per feature. "
                    "JSON shape only; replace every placeholder with relevant values:\n"
                    "{\"origin\":\"hypothetical\",\"title\":\"<title>\",\"features\":[\"<feature>\"],\"target\":\"<class>\",\"rows\":[[\"<value>\",\"<class>\"],[\"<value>\",\"<class>\"],[\"<value>\",\"<class>\"],[\"<value>\",\"<class>\"]]}\n"
                    "Make the data relevant to the student, never use unexplained slide codes, and never call invented rows course data. "
                    "Give a general explanation before the block; do not guess its resulting branches or counts. For a simple request end at the closing fence: "
                    "the app supplies the example path and, when appropriate, a question. Do not generate a second diagram.\n"
                    "For a hypothetical binary confusion matrix, end with fenced tutor-matrix JSON (opening line ```tutor-matrix) using origin, positive, negative, tp, fn, fp, tn. "
                    "Use distinct class-label strings and non-negative integer counts; the app renders the labeled table and an appropriate question. "
                    "For student-supplied or source data, use a labeled Markdown table with exactly the supplied values instead; do not relabel them hypothetical.\n"
                    "For process flowcharts use fenced mermaid TD, at most eight nodes, connected and acyclic; label decision branches, one arrow per line. "
                    "Use the same example in the explanation and follow-up. No styles, links, HTML, subgraphs or chained arrows. Replace all placeholder labels in this syntax example:\n"
                    "```mermaid\nflowchart TD\nA{\"Question?\"} -->|Yes| B[\"Outcome one\"]\nA -->|No| C[\"Outcome two\"]\n```\n"
                    "Charts: fenced tutor-chart JSON only. Axis labels: at most 24 characters. Scatter: 2 to 10 numeric pairs. Example:\n"
                    "```tutor-chart\n{\"type\":\"scatter\",\"title\":\"Study and score\",\"x\":\"Hours\",\"y\":\"Score\",\"data\":[[1,50],[2,60],[3,70]]}\n```\n"
                    "For bars use the same fields, \"type\":\"bar\" and \"data\":[[\"A\",2],[\"B\",3]]; 2 to 8 distinct categories, at most 18 characters each. "
                    "If an accurate supported visual cannot be made, use prose."),
    }[output_mode]
    parts.append("[OUTPUT FORMAT]\n" + delivery)
    parts.append("[ASSISTANT]\n")
    return "\n\n".join(parts)
