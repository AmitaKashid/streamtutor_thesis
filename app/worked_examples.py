"""Bounded, data-derived examples for written tutor responses.

The first answer text streams immediately. A structured example is buffered
only until its closing fence, then its tree/matrix, explanation and practice
question come from the same validated inputs. This is not a factuality check of
model-provided example data or surrounding prose.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

MAX_EXAMPLE_CHARS = 4096
MAX_BUFFER_CHARS = 8192
_LANGUAGES = ('tutor-tree', 'tutor-matrix', 'tutor-tree-invalid', 'tutor-matrix-invalid', 'mermaid', 'tutor-chart')
_OPEN = re.compile(r'^ {0,3}(`{3,}|~{3,})[ \t]*(tutor-tree(?:-invalid)?|tutor-matrix(?:-invalid)?|mermaid|tutor-chart)(?:[ \t].*)?\r?$', re.I)
_NO_QUESTION = re.compile(r"\b(?:no|without)\s+(?:follow[ -]?up\s+|any\s+)?(?:questions?|quiz|quizzes)\b|\bwithout\s+(?:asking|posing)\s+(?:me\s+)?(?:any\s+|a\s+)?questions?\b|\b(?:don't|do not|dont|never)\s+ask\b|\bstop asking\b", re.I)
_NO_VISUAL = re.compile(r"\b(?:no|without)\s+(?:any\s+)?(?:diagrams?|visuals?|charts?|figures?)\b|\b(?:don't|do not|dont)\s+(?:show|draw|use|include)\s+(?:any\s+|a\s+)?(?:diagrams?|visuals?|charts?|figures?)\b", re.I)
_MATRIX = re.compile(r'\bconfusion[ -]+matri(?:x|ces)\b', re.I)
_TREE_TOPIC = re.compile(r'\b(?:decision|classification)[ -]+trees?\b', re.I)
_COMPLEX_REQUEST = re.compile(r'\b(?:compare|comparison|contrast|versus|vs\.?|differences?|both|multiple|all of|derive|prove|step[ -]by[ -]step|detailed|in detail|comprehensive|in depth|deep(?:er)?|full explanation)\b', re.I)


def _simple_request(question: str) -> bool:
    """Only replace continuations for narrow introductory/example requests.

    A request we cannot recognize is preserved; no keyword gate can prove that
    all of a student's requested details are present in an example.
    """
    text = ' '.join((question or '').strip().lower().split()).rstrip('?.! ')
    if not text or len(text) > 100 or _COMPLEX_REQUEST.search(text):
        return False
    if re.search(r'\b(?:and|also|plus|including|include|why|how|when|where|except|limitations?|prun(?:e|ing))\b', text):
        return False
    return bool(re.fullmatch(
        r"(?:what (?:is|are)|what's|define|explain|show|give)(?:\s+[-\w']+){0,12}", text))


def _key(value: str) -> str:
    return unicodedata.normalize('NFKC', value).strip().lower()


def _reject_json_constant(value: str):
    raise ValueError(f'Unsupported JSON constant: {value}')


def _label(value: Any, limit: int) -> bool:
    # Backticks are reserved for safe Markdown code spans in derived prose.
    return (isinstance(value, str) and bool(value.strip())
            and len(value.strip().encode('utf-16-le', errors='surrogatepass')) // 2 <= limit
            and all(ord(c) >= 32 and ord(c) != 127 for c in value) and '`' not in value
            and not any(0xd800 <= ord(c) <= 0xdfff for c in value))


def _counts(rows: list[list[str]], indices: list[int], target: int) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for i in indices:
        value = rows[i][target]
        if _key(value) not in groups:
            groups[_key(value)] = {'label': value, 'count': 0}
        groups[_key(value)]['count'] += 1
    return sorted(groups.values(), key=lambda c: -c['count'])  # Stable on ties.


def _entropy(counts: list[dict[str, Any]], size: int) -> float:
    return -sum((item['count']/size) * math.log2(item['count']/size) for item in counts)


def parse_tree(source: str) -> dict[str, Any] | None:
    """Use exactly the supported categorical-tree contract used by the UI."""
    if not source or len(source.encode('utf-16-le', errors='surrogatepass')) // 2 > MAX_EXAMPLE_CHARS:
        return None
    try:
        value = json.loads(source, parse_constant=_reject_json_constant)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(value, dict) or value.get('origin') != 'hypothetical':
        return None
    features, target, title, raw_rows = value.get('features'), value.get('target'), value.get('title'), value.get('rows')
    if not _label(title, 60) or not _label(target, 24) or not isinstance(features, list) or not 1 <= len(features) <= 3:
        return None
    if not all(_label(f, 24) and not re.search(r'\b[A-Za-z]{1,2}\d{1,4}\b', f) for f in features):
        return None
    features = [f.strip() for f in features]
    if len({_key(f) for f in features}) != len(features) or _key(target) in {_key(f) for f in features}:
        return None
    if not isinstance(raw_rows, list) or not 4 <= len(raw_rows) <= 12:
        return None
    rows: list[list[str]] = []
    for row in raw_rows:
        if not isinstance(row, list) or len(row) != len(features)+1:
            return None
        if not all(_label(cell, 24 if col == len(features) else 18) for col, cell in enumerate(row)):
            return None
        rows.append([cell.strip() for cell in row])
    for col in range(len(features)+1):
        if len({_key(row[col]) for row in rows}) > (4 if col == len(features) else 3):
            return None
    node_count = 0
    def build(indices: list[int], remaining: list[int], depth: int) -> dict[str, Any]:
        nonlocal node_count
        node_count += 1
        counts = _counts(rows, indices, len(features))
        prediction = counts[0]['label'] if len(counts) == 1 or counts[0]['count'] > counts[1]['count'] else None
        node: dict[str, Any] = {'size': len(indices), 'counts': counts, 'prediction': prediction,
                                'feature': None, 'children': []}
        if len(counts) < 2 or not remaining or depth >= 3:
            return node
        initial = _entropy(counts, len(indices))
        best_gain, chosen, best_groups = 1e-10, None, []
        for column in remaining:
            groups: dict[str, dict[str, Any]] = {}
            for i in indices:
                k = _key(rows[i][column])
                groups.setdefault(k, {'value': rows[i][column], 'indices': []})['indices'].append(i)
            if len(groups) < 2:
                continue
            parts = list(groups.values())
            gain = initial - sum(len(part['indices']) / len(indices) * _entropy(_counts(rows, part['indices'], len(features)), len(part['indices'])) for part in parts)
            if gain > best_gain + 1e-10:
                best_gain, chosen, best_groups = gain, column, parts
        if chosen is None:
            return node
        node['feature'] = features[chosen]
        node['children'] = [{'value': part['value'], 'node': build(part['indices'], [c for c in remaining if c != chosen], depth+1)} for part in best_groups]
        return node
    root = build(list(range(len(rows))), list(range(len(features))), 0)
    if not root['feature'] or node_count > 7:
        return None
    return {'origin': 'hypothetical', 'title': title.strip(), 'features': features,
            'target': target.strip(), 'rows': rows, 'root': root}


def _code(value: str) -> str:
    return '`' + value + '`'


def _tree_paths(tree: dict[str, Any]) -> list[tuple[list[tuple[str, str]], dict[str, Any]]]:
    paths: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []
    def visit(node: dict[str, Any], steps: list[tuple[str, str]]):
        if not node['children']:
            paths.append((steps, node))
        else:
            for child in node['children']:
                visit(child['node'], steps + [(node['feature'], child['value'])])
    visit(tree['root'], [])
    return paths


def tree_explanation(tree: dict[str, Any], *, ask: bool) -> str:
    root = tree['root']
    candidates = [(steps, leaf) for steps, leaf in _tree_paths(tree) if leaf['prediction'] is not None]
    # A deeper path demonstrates the concept; ties preserve data order.
    candidates.sort(key=lambda pair: -len(pair[0]))
    result = f"The first split uses {_code(root['feature'])}."
    if candidates:
        steps, leaf = candidates[0]
        condition = ' and '.join(f'{_code(feature)} = {_code(value)}' for feature, value in steps)
        result += (f" For example, {condition} leads to {_code(leaf['prediction'])} "
                   f"({leaf['counts'][0]['count']} of {leaf['size']} example rows at that leaf).")
    if ask and len(candidates) > 1:
        steps, _ = candidates[1]
        condition = ' and '.join(f'{_code(feature)} = {_code(value)}' for feature, value in steps)
        result += f"\n\n**Try it:** If {condition}, what does this tree predict?"
    return result


def _explicit_tree_conflict(prefix: str, tree: dict[str, Any]) -> bool:
    """Detect only explicit `feature = value ... predicts class` conflicts.

    This deliberately misses most natural-language claims; absence of a
    warning is not evidence that the surrounding model prose is correct.
    """
    leaves = _tree_paths(tree)
    class_labels = {item['label'] for _, leaf in leaves for item in leaf['counts']}
    feature_values = {feature: {row[index] for row in tree['rows']}
                      for index, feature in enumerate(tree['features'])}
    for sentence in re.split(r'(?<=[.!?])\s+|\n+', prefix[-6000:]):
        if '?' in sentence or re.search(r'\b(?:not|never|might|may|could)\b', sentence, re.I):
            continue
        conditions = {}
        for feature, values in feature_values.items():
            for value in values:
                expression = (r'(?<!\w)' + re.escape(feature) + r'\s*(?:=|is|equals)\s*[`\"\']?'
                              + re.escape(value) + r'(?!\w)')
                if re.search(expression, sentence, re.I):
                    conditions[_key(feature)] = _key(value)
        if not conditions:
            continue
        predictions = [label for label in class_labels if re.search(
            r'\bpredicts?\s+(?:the\s+)?[`\"\']?' + re.escape(label) + r'(?!\w)', sentence, re.I)]
        if len(predictions) != 1:
            continue
        matching = [leaf['prediction'] for steps, leaf in leaves
                    if all(_key(feature) not in conditions or conditions[_key(feature)] == _key(value)
                           for feature, value in steps)]
        if any(value is not None and _key(value) != _key(predictions[0]) for value in matching):
            return True
    return False


def parse_matrix(source: str) -> dict[str, Any] | None:
    if not source or len(source.encode('utf-16-le', errors='surrogatepass')) // 2 > MAX_EXAMPLE_CHARS:
        return None
    try:
        value = json.loads(source, parse_constant=_reject_json_constant)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(value, dict) or value.get('origin') != 'hypothetical':
        return None
    positive, negative = value.get('positive'), value.get('negative')
    if (not _label(positive, 24) or not _label(negative, 24) or _key(positive) == _key(negative)
            or '|' in positive or '|' in negative or '\\' in positive or '\\' in negative):
        return None
    counts = [value.get(name) for name in ('tp', 'fn', 'fp', 'tn')]
    if not all(type(count) is int and 0 <= count <= 1_000_000 for count in counts) or not sum(counts):
        return None
    return {'positive': positive.strip(), 'negative': negative.strip(),
            **dict(zip(('tp', 'fn', 'fp', 'tn'), counts))}


def matrix_explanation(matrix: dict[str, Any], *, ask: bool) -> str:
    p, n = _code(matrix['positive']), _code(matrix['negative'])
    text = ("**Hypothetical confusion matrix**\n\n"
            f"| Actual / Predicted | {p} | {n} |\n| --- | ---: | ---: |\n"
            f"| {p} | TP: {matrix['tp']} | FN: {matrix['fn']} |\n"
            f"| {n} | FP: {matrix['fp']} | TN: {matrix['tn']} |\n\n"
            "Rows show actual classes and columns show predictions. The diagonal is correct; the other two cells are errors.")
    if ask:
        text += f"\n\n**Try it:** If an actual {n} is predicted as {p}, which cell does it belong to?"
    return text


def wants_question(style: str, custom: bool, question: str) -> bool:
    return style == 'socratic' and not custom and not _NO_QUESTION.search(question or '')


def _possible_opening(value: str) -> bool:
    if len(value) > 128:
        return False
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
    return any(lang.startswith(suffix) or (suffix.startswith(lang) and suffix[len(lang):len(lang)+1] in (' ', '\t')) for lang in _LANGUAGES)


@dataclass
class WorkedExampleFilter:
    question: str
    style: str = 'socratic'
    custom: bool = False
    source_requested: bool = False
    topic_query: str = ''
    instructions: str = ''

    def __post_init__(self):
        self.state = 'probe'
        self.pending = ''
        self.fence_char = ''
        self.fence_length = 0
        self.language = ''
        self.block = ''
        self.block_line = ''
        self.quarantined = False
        self.omitted_inappropriate = False
        self.omitted_content = False
        self.generated_matrix = False
        self.warn_on_continuation = False
        self.prefix = ''

    def _render_block(self, opening: str, body: str, *, prefix: str = '') -> str:
        language = self.language
        preferences = self.question + '\n' + self.instructions
        if language in ('mermaid', 'tutor-chart'):
            if _NO_VISUAL.search(preferences):
                self.omitted_inappropriate = True
                return ''
            return opening + '\n' + body + '\n' + self.fence_char*self.fence_length + '\n'
        is_tree = language.startswith('tutor-tree')
        topic = self.topic_query or self.question
        if is_tree and _MATRIX.search(topic) and not _TREE_TOPIC.search(topic):
            self.omitted_inappropriate = True
            return ''
        if is_tree and _NO_VISUAL.search(preferences):
            self.omitted_inappropriate = True
            return ''
        # Never pass a self-declared -invalid fence as a verified example.
        if language.endswith('-invalid'):
            return opening + '\n' + body + '\n' + self.fence_char*self.fence_length + '\n'
        simple = _simple_request(self.question)
        ask = wants_question(self.style, self.custom, preferences) and simple
        if is_tree:
            tree = parse_tree(body)
            if tree is None:
                return self.fence_char*self.fence_length + 'tutor-tree-invalid\n' + body + '\n' + self.fence_char*self.fence_length + '\n'
            if self.source_requested:
                self.omitted_inappropriate = True
                if self.style == 'socratic' and not self.custom and simple:
                    self.quarantined = True
                return '\n[The available example is hypothetical; it is not a verified course tree.]\n'
            warning = ('\n**Check:** An earlier model statement conflicts with this computed example; follow the tree below.\n\n'
                       if _explicit_tree_conflict(prefix, tree) else '')
            result = warning + opening + '\n' + body + '\n' + self.fence_char*self.fence_length + '\n\n' + tree_explanation(tree, ask=ask) + '\n'
        else:
            matrix = parse_matrix(body)
            if matrix is None:
                return self.fence_char*self.fence_length + 'tutor-matrix-invalid\n' + body + '\n' + self.fence_char*self.fence_length + '\n'
            if self.source_requested:
                self.omitted_inappropriate = True
                if self.style == 'socratic' and not self.custom and simple:
                    self.quarantined = True
                return '\n[The available matrix is hypothetical; it is not verified course data.]\n'
            result = matrix_explanation(matrix, ask=ask) + '\n'
            self.generated_matrix = True
        # For a broad comparison or requested detailed explanation, retain the
        # continuation. Its claims are explicitly not verified by this module.
        if self.style == 'socratic' and not self.custom and simple:
            self.quarantined = True
        else:
            self.warn_on_continuation = True
        return result

    def feed(self, piece: str) -> str:
        output: list[str] = []
        for char in piece:
            if self.warn_on_continuation and not char.isspace():
                output.append('\n*Further model text is not checked against this example.*\n\n')
                self.warn_on_continuation = False
            if self.quarantined:
                self.omitted_content |= not char.isspace()
                continue
            if self.state == 'normal':
                output.append(char)
                if char == '\n': self.state = 'probe'
                continue
            if self.state == 'probe':
                if char == '\n':
                    match = _OPEN.fullmatch(self.pending)
                    if match:
                        self.fence_char, self.fence_length = match.group(1)[0], len(match.group(1))
                        self.language = match.group(2).lower()
                        self.block = self.pending + '\n'
                        self.block_line = ''
                        self.state = 'capture'
                    else:
                        output.append(self.pending + char)
                    self.pending = ''
                else:
                    self.pending += char
                    if not _possible_opening(self.pending):
                        output.append(self.pending)
                        self.pending = ''
                        self.state = 'normal'
                continue
            # Capture only the bounded structured block, not ordinary answer text.
            self.block += char
            if len(self.block) > MAX_BUFFER_CHARS:
                output.append(self.block)
                self.block, self.block_line = '', ''
                self.state = 'normal'
                continue
            if char == '\n':
                line = self.block_line.strip()
                if len(line) >= self.fence_length and line and all(c == self.fence_char for c in line):
                    lines = self.block.splitlines()
                    output.append(self._render_block(lines[0], '\n'.join(lines[1:-1]), prefix=self.prefix + ''.join(output)))
                    self.block, self.block_line = '', ''
                    self.state = 'probe'
                else:
                    self.block_line = ''
            else:
                self.block_line += char
        result = ''.join(output)
        # Bounded audit of the visible text; not used as a semantic verifier.
        self.prefix = (self.prefix + result)[-12000:]
        return result

    def finish(self) -> str:
        if self.quarantined:
            return ('\n\n*Additional model text was omitted because it could not be checked against this example.*\n'
                    if self.omitted_content else '')
        if self.state == 'capture':
            line = self.block_line.strip()
            if len(line) >= self.fence_length and line and all(c == self.fence_char for c in line):
                lines = self.block.splitlines()
                return self._render_block(lines[0], '\n'.join(lines[1:-1]), prefix=self.prefix)
            return self.block  # UI reports incomplete fences; no content is fabricated.
        tail = self.pending if self.state == 'probe' else ''
        if self.omitted_inappropriate and _MATRIX.search(self.question):
            visible = self.prefix + tail
            if not (re.search(r'(?m)^\s*\|.*\|', visible) and re.search(r'\b(?:TP|true positive)\b', visible, re.I)):
                tail += '\n\n[An unrelated tree was omitted; a confusion matrix should be shown as a table.]\n'
        return tail


def _matrix_table_is_consistent(text: str) -> bool:
    """Check only an explicitly labeled 2x2 integer confusion matrix.

    Unrecognized forms remain untouched; this does not verify claims in prose.
    """
    lines = text.splitlines()
    if len(lines) != 4:
        return False
    def cells(line: str) -> list[str]:
        line = line.strip()
        if not line.startswith('|') or not line.endswith('|'):
            return []
        return [cell.strip() for cell in re.split(r'(?<!\\)\|', line[1:-1])]
    table = [cells(line) for line in lines]
    if any(len(row) != 3 for row in table):
        return False
    if not all(re.fullmatch(r':?-{3,}:?', cell.replace(' ', '')) for cell in table[1]):
        return False
    def sign(cell: str) -> str | None:
        s = re.sub(r'[*_`]', '', cell).lower()
        if re.search(r'\bnot\s+positive\b', s):
            return 'negative'
        positive = bool(re.search(r'\b(?:positive|pos)\b', s))
        negative = bool(re.search(r'\b(?:negative|neg)\b', s))
        return 'positive' if positive and not negative else 'negative' if negative and not positive else None
    cols = [sign(cell) for cell in table[0][1:]]
    rows = [sign(table[2][0]), sign(table[3][0])]
    if set(cols) != {'positive', 'negative'} or set(rows) != {'positive', 'negative'}:
        return False
    header = table[0][0].lower()
    actual_axis = re.search(r'\b(?:actual|true)\b', header)
    predicted_axis = re.search(r'\b(?:predict\w*|assign\w*)\b', header)
    if not actual_axis or not predicted_axis or actual_axis.start() >= predicted_axis.start():
        return False
    # Refuse a table whose column or row labels contradict the first header.
    if (any(re.search(r'\b(?:actual|true)\b', cell, re.I) for cell in table[0][1:])
            or any(re.search(r'\b(?:predict\w*|assign\w*)\b', table[i][0], re.I) for i in (2, 3))):
        return False
    for row_index, actual in enumerate(rows, 2):
        for col_index, predicted in enumerate(cols, 1):
            cell = re.sub(r'[*_`]', '', table[row_index][col_index])
            counts = re.findall(r'(?<![\w.])\d+(?![\w.])', cell)
            if len(counts) != 1 or re.search(r'-\s*\d', cell) or int(counts[0]) > 1_000_000:
                return False
            names = re.findall(r'\b(?:TP|TN|FP|FN)\b', cell, re.I)
            expected = ('T' if actual == predicted else 'F') + ('P' if predicted == 'positive' else 'N')
            if names and (len(names) != 1 or names[0].upper() != expected):
                return False
    return True


@dataclass
class MatrixTableFilter:
    """Derive a Socratic prompt from a recognizable matrix without changing its cells."""
    question: str
    topic_query: str = ''
    style: str = 'socratic'
    custom: bool = False

    def __post_init__(self):
        topic = self.topic_query or self.question
        self.enabled = bool(_MATRIX.search(topic) and not _TREE_TOPIC.search(topic))
        self.state = 'start'
        self.pending = ''
        self.table = ''
        self.quarantined = False
        self.omitted_content = False
        self.warn_on_continuation = False
        self.code_marker = ''
        self.code_length = 0
        self.observed_line = ''

    def _observe(self, char: str) -> None:
        if char != '\n':
            if len(self.observed_line) < 128:
                self.observed_line += char
            else:
                self.observed_line = 'not-a-fence'
            return
        line = self.observed_line.strip()
        if self.code_marker:
            if len(line) >= self.code_length and line and all(c == self.code_marker for c in line):
                self.code_marker, self.code_length = '', 0
        else:
            match = re.match(r'^(`{3,}|~{3,})', line)
            if match:
                self.code_marker, self.code_length = match.group(1)[0], len(match.group(1))
        self.observed_line = ''

    def _finish_table(self) -> str:
        original, self.table = self.table, ''
        if not _matrix_table_is_consistent(original):
            return original
        result = original.rstrip('\r\n') + '\n\nRows show actual classes; columns show predictions.\n'
        simple = _simple_request(self.question)
        if wants_question(self.style, self.custom, self.question) and simple:
            result += ('\n**Try it:** If an actual negative case is predicted positive, '
                       'which cell records it?\n')
        if self.style == 'socratic' and not self.custom and simple:
            self.quarantined = True
        else:
            self.warn_on_continuation = True
        return result

    def feed(self, piece: str) -> str:
        if not self.enabled:
            return piece
        output: list[str] = []
        for char in piece:
            was_in_code = bool(self.code_marker)
            self._observe(char)
            if self.warn_on_continuation and not char.isspace():
                output.append('\n*Further model text is not checked against this table.*\n\n')
                self.warn_on_continuation = False
            if self.quarantined:
                self.omitted_content |= not char.isspace()
                continue
            if was_in_code:
                output.append(char)
                if char == '\n': self.state = 'start'
                else: self.state = 'normal'
                continue
            if self.state == 'normal':
                output.append(char)
                if char == '\n': self.state = 'start'
                continue
            if self.state in ('start', 'after_table'):
                if char == ' ' and len(self.pending) < 3:
                    self.pending += char
                    continue
                if char == '|':
                    self.table += self.pending + char
                    self.pending = ''
                    self.state = 'table_line'
                    continue
                if self.state == 'after_table':
                    output.append(self._finish_table())
                    if self.quarantined:
                        self.omitted_content |= bool(self.pending.strip()) or not char.isspace()
                        self.pending = ''
                        continue
                    if self.warn_on_continuation and not char.isspace():
                        output.append('\n*Further model text is not checked against this table.*\n\n')
                        self.warn_on_continuation = False
                output.append(self.pending + char)
                self.pending = ''
                self.state = 'start' if char == '\n' else 'normal'
                continue
            self.table += char
            if len(self.table) > MAX_BUFFER_CHARS:
                output.append(self.table)
                self.table = ''
                self.state = 'normal'
            elif char == '\n':
                self.state = 'after_table'
        return ''.join(output)

    def finish(self) -> str:
        if self.quarantined:
            return ('\n\n*Additional model text was omitted because it could not be checked against this table.*\n'
                    if self.omitted_content else '')
        if self.state in ('table_line', 'after_table'):
            return self._finish_table() + self.pending
        return self.pending if self.state == 'start' else ''
