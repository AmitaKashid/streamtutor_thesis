"""Pack source evidence under a character budget without dropping reviewed notes."""
from __future__ import annotations

import re
from rag.reviewed_tables import reviewed_table_note

_WARNING = ('[PDF extraction note: Layout, symbols, equations and figures may be incomplete or out of order. '
            'Use labeled reviewed transcriptions when available. Do not infer missing table relationships '
            'or diagram details; if the evidence is unclear, say so and refer to the original page.]\n\n')
_SEP = '\n\n---\n\n'
_TABLE_QUERY = re.compile(r'\b(table|row|column|dataset|data\s+set|patient|record|cell|attribute|feature|count|number|response|i\d+)\b', re.I)


def _shorten(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    marker = '\n[Extracted text truncated; see original PDF.]'
    if limit <= len(marker) + 10:
        return ''
    prefix = text[:limit-len(marker)]
    boundary = max(prefix.rfind('\n'), prefix.rfind(' '))
    if boundary > len(prefix) // 2:
        prefix = prefix[:boundary]
    return prefix.rstrip() + marker


def pack_context(hits, max_chars: int, query: str = '') -> str:
    """Preserve complete reviewed notes first, then share remaining text space.

    Never silently cut a reviewed transcription or append evidence beyond the
    budget. A header can be omitted for low-ranked hits when the limit is tiny.
    """
    if not hits or max_chars <= len(_WARNING):
        return ''
    prepared = []
    used = len(_WARNING)
    for i, hit in enumerate(hits):
        kind = getattr(hit, 'score_kind', 'rrf')
        score = f'score={hit.score:.3f}' if kind == 'cosine' else f'{kind} score={hit.score:.3f}'
        header = f'[{hit.slide_id} | {hit.source_pdf} | PDF page {hit.slide_number} | {hit.title} | {score}]'
        sep = len(_SEP) if prepared else 0
        if used + sep + len(header) > max_chars:
            break
        block = header
        used += sep + len(header)
        notes = list(getattr(hit, 'annotations', ()))
        if getattr(hit, 'reviewed_note', ''):
            notes.append('[Reviewed PDF visual transcription; the original page is authoritative.]\n' + hit.reviewed_note)
        source_text = getattr(hit, 'source_text', '') or hit.text
        table = reviewed_table_note(hit.slide_id, hit.source_pdf, source_text)
        if table and (not query or _TABLE_QUERY.search(query)):
            notes.append(table)
        # Reserve header space for lower-ranked hits so a long annotation does
        # not silently remove every other retrieved page from the prompt.
        reserve = min(160 * (len(hits)-i-1), max(0, max_chars-used))
        for note in notes:
            addition = '\n\n' + note
            if used + len(addition) + reserve <= max_chars:
                block += addition
                used += len(addition)
        prepared.append([block, hit.text])
    for i, item in enumerate(prepared):
        available = max_chars-used
        share = available // (len(prepared)-i)
        raw = _shorten(item[1], max(0, share-2))
        if raw:
            item[0] += '\n\n' + raw
            used += len(raw)+2
    return _WARNING + _SEP.join(item[0] for item in prepared) if prepared else ''
