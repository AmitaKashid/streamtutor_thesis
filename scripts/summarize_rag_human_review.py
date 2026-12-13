"""Summarize manually reviewed RAG responses; missing ratings stay unscored.

Input is one JSON object per question/variant/reviewer. See
`docs/rag-evidence-reliability.md` for the rubric and privacy guidance.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

FIELDS = ('context_relevance', 'answer_correctness', 'faithfulness', 'teaching_quality')


def summarize(rows):
    groups = defaultdict(list)
    seen = set()
    for number, row in enumerate(rows, 1):
        identity = tuple(row.get(name) for name in ('question_id', 'variant', 'reviewer_id'))
        if any(not isinstance(x, str) or not x.strip() for x in identity):
            raise ValueError(f'Row {number}: question_id, variant and reviewer_id are required')
        if identity in seen:
            raise ValueError(f'Row {number}: duplicate question/variant/reviewer')
        seen.add(identity)
        for field in FIELDS:
            rating = row.get(field)
            if rating is not None and (type(rating) is not int or rating not in (0, 1, 2)):
                raise ValueError(f'Row {number}: {field} must be 0, 1, 2 or null')
        groups[identity[1]].append(row)
    result = {}
    for variant, items in sorted(groups.items()):
        metrics = {}
        for field in FIELDS:
            values = [row[field] for row in items if row.get(field) is not None]
            metrics[field] = {'rated':len(values), 'unrated':len(items)-len(values),
                              'mean':round(statistics.mean(values), 3) if values else None}
        result[variant] = {'review_rows':len(items), 'distinct_questions':len({r['question_id'] for r in items}),
                           'ratings_0_to_2':metrics}
    return {'note':'Human-entered labels only; descriptive means are not proof of significance or model quality.',
            'variants':result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSONL of manual ratings')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding='utf-8').splitlines() if line.strip()]
    result = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
