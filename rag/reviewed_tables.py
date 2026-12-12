"""Format reviewed PDF table transcriptions only for their exact source text."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path


TABLE_PATH = Path(__file__).resolve().parents[1] / 'data/kb/reviewed_tables.json'


@lru_cache(maxsize=1)
def _tables():
    try:
        data = json.loads(TABLE_PATH.read_text(encoding='utf-8'))
        if data.get('schema') != 'reviewed-pdf-tables-v1' or not isinstance(data.get('tables'), dict):
            return {}
        return data['tables']
    except (OSError, ValueError, AttributeError):
        return {}


def reviewed_table_note(slide_id: str, source_pdf: str, text: str) -> str:
    """Return labeled cells for a matching reviewed source, otherwise nothing.

    The registry contains a small, explicitly reviewed subset of the corpus.
    A hash mismatch or malformed entry never falls back to guessed cell values.
    """
    table = _tables().get(slide_id)
    if not isinstance(table, dict) or table.get('source_pdf') != source_pdf or not isinstance(text, str):
        return ''
    if hashlib.sha256(text.encode('utf-8')).hexdigest() != table.get('source_text_sha256'):
        return ''
    columns, rows = table.get('columns'), table.get('rows')
    if (not isinstance(columns, list) or not columns
            or not all(isinstance(col, str) and col for col in columns)
            or len(set(columns)) != len(columns)
            or not isinstance(rows, list) or not rows
            or not all(isinstance(row, list) and len(row) == len(columns)
                       and all(isinstance(cell, str) and cell for cell in row) for row in rows)):
        return ''

    # Validate that the reviewed cells reconstruct the exact contiguous source
    # rows as well as matching the source-text digest. A stale or edited table
    # cannot silently introduce values absent from the indexed excerpt.
    source_lines = text.splitlines()
    try:
        start = source_lines.index(' '.join(columns)) + 1
    except ValueError:
        return ''
    stop = start + len(rows)
    if source_lines[start:stop] != [' '.join(row) for row in rows]:
        return ''
    if stop < len(source_lines) and re.match(r'^#\d+(?:\s|$)', source_lines[stop]):
        return ''

    lines = ['[Reviewed PDF table transcription: each value is labeled with its exact column. '
             'Codes have no assumed meaning; a row is not a chosen tree path.]']
    distinct = []
    for index, column in enumerate(columns[1:], 1):
        values = sorted({row[index] for row in rows})
        if 1 < len(values) <= 8:
            distinct.append(f"{column}: {', '.join(values)}")
    if distinct:
        lines.append('Observed values — ' + '; '.join(distinct))
    for row in rows:
        lines.append('; '.join(f'{col}={value}' for col, value in zip(columns, row)))
    return '\n'.join(lines)
