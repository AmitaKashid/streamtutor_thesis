"""Textual projection of a rendered answer for history and the text judge.

The browser, not the LLM, renders supported visual fences.  Keep normal prose
and code exactly; replace visual programs with an honest text alternative.
This projection is not a screenshot or a visual-quality assessment.
"""
from __future__ import annotations

import re
from app.worked_examples import parse_tree, _tree_paths

_OPEN = re.compile(r'^\s*(`{3,}|~{3,})\s*(mermaid|tutor-chart|tutor-tree|tutor-tree-invalid|tutor-matrix|tutor-matrix-invalid)(?:\s.*)?$', re.I)
_ANY_OPEN = re.compile(r'^\s*(`{3,}|~{3,})')


def _tree_description(source: str) -> str | None:
    tree = parse_tree(source)
    if tree is None:
        return None
    paths = []
    for steps, leaf in _tree_paths(tree):
        conditions = ' and '.join(f'{feature} = {value}' for feature, value in steps)
        outcome = ('no prediction: leading classes tied' if leaf['prediction'] is None
                   else f"predict {leaf['prediction']}")
        counts = ', '.join(f"{item['count']} {item['label']}" for item in leaf['counts'])
        paths.append(f'{conditions} -> {outcome} ({counts})')
    return '[Illustrative tree from hypothetical data: ' + '; '.join(paths) + '.]'


def project_visible_text(text: str, *, visual_rendered: bool) -> str:
    """Project visual fences without retaining hidden code or inventing facts."""
    lines = (text or '').splitlines(keepends=True)
    result: list[str] = []
    index = 0
    while index < len(lines):
        match = _OPEN.fullmatch(lines[index].strip('\r\n'))
        if not match:
            other = _ANY_OPEN.match(lines[index])
            if other:
                marker = other.group(1)
                result.append(lines[index])
                index += 1
                while index < len(lines):
                    line = lines[index]
                    result.append(line)
                    index += 1
                    stripped = line.strip()
                    if len(stripped) >= len(marker) and stripped and all(c == marker[0] for c in stripped):
                        break
                continue
            result.append(lines[index])
            index += 1
            continue
        marker, language = match.group(1), match.group(2).lower()
        index += 1
        source: list[str] = []
        closed = False
        while index < len(lines):
            stripped = lines[index].strip()
            if len(stripped) >= len(marker) and stripped and all(c == marker[0] for c in stripped):
                index += 1
                closed = True
                break
            source.append(lines[index])
            index += 1
        if not visual_rendered or not closed or language.endswith('-invalid'):
            result.append('[An illustration was incomplete or not displayed.]\n')
        elif language == 'tutor-tree':
            description = _tree_description(''.join(source))
            result.append((description or '[An illustration was displayed; its details are unavailable in this text transcript.]') + '\n')
        else:
            result.append('[A visual was included in the answer; its details are not transcribed here.]\n')
    return ''.join(result).strip()
