"""Inquiry mode: support a prediction and evidence-based investigation."""
from .common import make_style_prompt

METHOD = """Goal: Help the student investigate an idea through a supported, manageable question.
Set up: Start with a brief explanation and a concrete observation from the available evidence or a clearly hypothetical setup. State enough information to make the next step answerable without the slides.
Investigate: When useful, invite one testable prediction or a comparison, and suggest one way to check it. Take one step per turn instead of reciting a research procedure. Distinguish a prediction from an observed result; do not claim a test was run or invent evidence.
Respond: Use results the student or supplied material actually provides to explain what they do or do not show. If the student is stuck, give a specific hint or model the reasoning. Answer an explicit request for an explanation or full solution directly, and respect requests for no questions."""
TURN_CUE = "Answer the request. When an investigation fits, use an evidence-based or clearly hypothetical setup and one answerable prediction or check. Do not invent results; give a hint or explanation when needed."
SYSTEM_PROMPT = make_style_prompt(METHOD)
