"""Remove supported fenced visuals from spoken output, across token boundaries.

The filter delays only a possible fence prefix at the start of a line. Ordinary
speech is passed through immediately. It treats an unfinished diagram as
untrusted and suppresses the rest rather than reading diagram code aloud.
"""
from __future__ import annotations

import re

_LANGUAGES = ('mermaid', 'tutor-chart', 'tutor-tree', 'tutor-matrix', 'tutor-tree-invalid', 'tutor-matrix-invalid')
_OPEN = re.compile(r'^ {0,3}(`{3,}|~{3,})[ \t]*(?:mermaid|tutor-chart|tutor-tree(?:-invalid)?|tutor-matrix(?:-invalid)?)(?:[ \t].*)?\r?$', re.I)


def _possible_language(suffix: str) -> bool:
    return any(language.startswith(suffix) or
               (suffix.startswith(language) and suffix[len(language):len(language)+1] in (' ', '\t'))
               for language in _LANGUAGES)


def _possible_opening(value: str) -> bool:
    if len(value) > 128:
        return False
    # Preserve CRLF framing even if the two characters arrive in different tokens.
    if value.endswith('\r'):
        value = value[:-1]
    if '\r' in value:
        return False
    count = len(value) - len(value.lstrip(' '))
    if count > 3:
        return False
    value = value[count:]
    if not value:
        return True
    if value[0] not in '`~':
        return False
    marker = value[0]
    end = 0
    while end < len(value) and value[end] == marker:
        end += 1
    suffix = value[end:]
    if not suffix:
        return True
    if end < 3:
        return False
    suffix = suffix.lstrip(' \t').lower()
    return _possible_language(suffix)


class SpokenDiagramFilter:
    def __init__(self):
        self.state = 'probe'
        self.pending = ''
        self.fence_char = ''
        self.fence_length = 0
        self.skip_line = ''
        self.removed = False

    def feed(self, piece: str) -> str:
        result = []
        for char in piece:
            if self.state == 'normal':
                result.append(char)
                if char == '\n':
                    self.state = 'probe'
                continue
            if self.state == 'probe':
                if char == '\n':
                    opening = _OPEN.fullmatch(self.pending)
                    if opening:
                        self.fence_char = opening.group(1)[0]
                        self.fence_length = len(opening.group(1))
                        self.state = 'skip'
                        self.skip_line = ''
                        self.removed = True
                    else:
                        result.append(self.pending + char)
                    self.pending = ''
                else:
                    self.pending += char
                    if not _possible_opening(self.pending):
                        result.append(self.pending)
                        self.pending = ''
                        self.state = 'normal'
                continue
            # A closing fence must occupy a line by itself. Bound memory even
            # when a malicious or malformed model emits a very long line.
            if char == '\n':
                stripped = self.skip_line.strip()
                if (len(stripped) >= self.fence_length and stripped
                        and all(c == self.fence_char for c in stripped)):
                    self.state = 'probe'
                self.skip_line = ''
            elif len(self.skip_line) < 128:
                self.skip_line += char
            else:
                self.skip_line = 'not-a-closing-fence'
        return ''.join(result)

    def finish(self) -> str:
        if self.state != 'probe':
            return ''
        tail = self.pending
        self.pending = ''
        # Never speak a partial, recognizable visual opening or its info string.
        stripped = tail.lstrip(' ')
        markers = len(stripped) - len(stripped.lstrip(stripped[:1])) if stripped else 0
        suffix = stripped[markers:].strip().lower()
        if markers >= 3 and suffix and _possible_language(suffix):
            return ''
        return tail
