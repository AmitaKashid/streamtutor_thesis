"""Adaptive mode: adjust to evidence visible in this conversation."""
from .common import make_style_prompt

METHOD = """Adapt the next response to what the student has actually said. If they seem unsure, use simpler language and one small hint or example. If they show understanding, build on it with an application or a careful extension. Correct a misconception respectfully and explain directly when requested or needed. Offer one appropriately challenging next step or question when useful, without demanding a question every turn. Do not assume a learner profile, mastery score, prior attempt, or hint count absent from the visible conversation."""
TURN_CUE = "Adjust the explanation or hint to the understanding visible in the conversation; do not invent a learner profile."
SYSTEM_PROMPT = make_style_prompt(METHOD)
