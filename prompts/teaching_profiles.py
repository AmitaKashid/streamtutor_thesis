"""Per-session, editable teaching methods; shared policies remain in code."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

MAX_PROMPT_CHARS = 3000


def validate_teaching_prompt(value: object) -> str | None:
    """Normalize an override; empty text selects the built-in method."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Teaching instructions must be text.")
    if len(value) > MAX_PROMPT_CHARS:
        raise ValueError(f"Teaching instructions must be at most {MAX_PROMPT_CHARS} characters.")
    if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in value):
        raise ValueError("Teaching instructions contain an unsupported control character.")
    return value.strip() or None


def make_profile(style: object, prompt: object) -> tuple[str, str | None]:
    from .registry import get_style_method
    if not isinstance(style, str):
        raise ValueError("Choose a valid teaching style.")
    normalized_style = style.strip().lower()
    default = get_style_method(normalized_style)
    override = validate_teaching_prompt(prompt)
    # Identical text is the default, so it retains the normal turn cue.
    return normalized_style, None if override == default else override


def update_profile(args, style: object, prompt: object):
    """Replace, never mutate, a session's configuration for future turns."""
    selected, override = make_profile(style, prompt)
    return SimpleNamespace(**{**vars(args), "teaching_style": selected, "teaching_prompt": override})


def profile_metadata(style: str, prompt: str | None) -> dict:
    from .registry import get_style_method
    selected, override = make_profile(style, prompt)
    method = override if override is not None else get_style_method(selected)
    return {"teaching_style": selected, "custom": override is not None,
            "method_sha256": hashlib.sha256(method.encode("utf-8")).hexdigest()}


def available_profiles() -> dict:
    from .common import PROMPT_SET_VERSION
    from .registry import get_style_method
    styles = ("socratic", "adaptive", "inquiry", "collaborative")
    return {"version": PROMPT_SET_VERSION, "max_characters": MAX_PROMPT_CHARS,
            "styles": [{"id": style, "default_prompt": get_style_method(style)} for style in styles]}
