"""Join already queued fragments without waiting for more LLM output."""
from __future__ import annotations

import queue
import re

from tts.base_engine import StreamingTextChunk


_SENTENCE_END = re.compile(r"[.!?][\"'\)\]\}]*\s*$")


def join_ready_fragments(first, source, *, max_chars=180, max_fragments=4):
    """Return a combined (event, enqueue-time) and an optional held item.

    Preserve the queue's order: a candidate which cannot be joined must be
    held by the consumer and emitted before reading from the queue again. The
    function never waits for a new token or crosses a sentence boundary.
    """
    event, queued_at = first
    text = event.text or ""
    count = 1
    pending = None
    while (count < max_fragments and not event.is_final and text.strip()
           and any(ch.isalnum() for ch in text) and not _SENTENCE_END.search(text)
           and len(text.strip()) < max_chars):
        try:
            candidate = source.get_nowait()
        except queue.Empty:
            break
        next_event, _next_queued = candidate
        next_text = next_event.text or ""
        separator = "" if text[-1:].isspace() or next_text[:1].isspace() else " "
        if (not next_text.strip() or not any(ch.isalnum() for ch in next_text)
                or len((text + separator + next_text).strip()) > max_chars):
            pending = candidate
            break
        text += separator + next_text
        event = StreamingTextChunk(text=text, flush=True, is_final=next_event.is_final)
        count += 1
    return (event, queued_at), pending
