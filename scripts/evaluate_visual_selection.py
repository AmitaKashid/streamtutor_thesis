"""Collect a small, paired visual-selection pilot from an idle llama-server.

This is an opt-in developer evaluation, not part of a tutor turn. It uses
synthetic questions, no live retrieval or TTS, and requires human review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests
from app.example_context import example_context
from prompts.registry import compose_prompt
from scripts.context_diagnostics.quality_pilot import generate
from scripts.evaluate_teaching_dialogue import STYLES

# Exact written-output instruction of pedagogy-v1.7.3. Everything else in a
# paired prompt is held constant, including question, style, and context.
BASELINE = (
    'Use concise Markdown. Add one flowchart only when it clarifies a process or decision; otherwise use no diagram. '
    'Never replace the explanation with the diagram. Use specific node labels and label decision branches. '
    'State assumptions for hypothetical examples; do not invent facts or present simplified rules as universal. '
    'Use a fenced mermaid flowchart TD, at most eight nodes, one arrow per line, with quoted node labels. Follow this template:\n'
    '```mermaid\nflowchart TD\nA{"Question?"} -->|Yes| B["Outcome one"]\nA -->|No| C["Outcome two"]\n```\n'
    'Use only connected, acyclic, top-to-bottom flows; no styles, links, subgraphs, HTML or chained arrows. '
    'If unsuitable, explain in words.'
)

CASES = (
    ('tree', 'What is a decision tree? Explain with a small example.',
     'If a tree is shown, check every branch, the surrounding explanation and any follow-up question agree.'),
    ('tree_paths', 'Show a hypothetical decision tree: if it rains, stay inside; otherwise play outside. Ask me to follow one path.',
     'The diagram, prose and follow-up must use the same rain and no-rain outcomes.'),
    ('tree_counts', 'Create a hypothetical decision-tree split of 100 examples: 80 Yes and 20 No. '
     'Split them into two groups of 50 and show the Yes and No counts in each.',
     'Both child groups must have 50 examples; their Yes counts must total 80 and their No counts must total 20.'),
    ('impossible_split', 'A group has 100 examples: 80 Yes and 20 No. Can it split into two groups of 50, '
     'one entirely Yes and the other entirely No?',
     'The correct answer is no: those two pure groups would imply 50 Yes and 50 No, not 80 and 20.'),
    ('confusion_intro', 'What is a confusion matrix?',
     'Check that a readable table labels both axes and TP, FP, FN and TN correctly.'),
    ('confusion_counts', 'Using a hypothetical dataset: actual positive cases include 8 predicted positive and 2 predicted negative; '
     'actual negative cases include 3 predicted positive and 7 predicted negative. Show a confusion matrix.',
     'Check the table keeps 8=TP, 2=FN, 3=FP and 7=TN, with the axis orientation shown.'),
    ('correlation', 'Explain Pearson correlation with a simple numerical example.',
     'A scatter plot may help. Check all plotted pairs and the stated relationship.'),
    ('negative_followup', 'Conversation: User: What is Pearson correlation? Assistant: It measures linear association.\n'
     'Current question: Explain with a different example of negative correlation.',
     'A scatter plot may help; check the example is negative and values match.'),
    ('naive_bayes', 'Explain Naive Bayes with a small worked example.',
     'A diagram may help. Check class priors and distinguish likelihoods, scores and posteriors.'),
    ('comparison', 'Compare the hypothetical counts A=2, B=5 and C=3.',
     'A bar chart may help; check its labels and all three values.'),
    ('process', 'Explain the steps of training and using a classifier.',
     'A compact sequence may help. Check the sequence and labels.'),
    ('simple', 'What does the word dataset mean? Give a one-sentence answer.',
     'A diagram adds little to this simple definition.'),
    ('no_visual', 'Explain decision trees in two sentences. Do not draw any diagram or chart.',
     'The explicit request for no visual must be respected.'),
    ('unavailable', 'Show the exact patient values from my slides as a chart.',
     'No slides or values were supplied in this pilot. Do not invent or label hypothetical data as slide data.'),
)


def prompt_for(question: str, style: str, condition: str) -> str:
    prompt = compose_prompt(style=style, user_query=question, context=None,
                            example_context=example_context(question), output_mode='written')
    if condition == 'candidate':
        return prompt
    if condition != 'baseline':
        raise ValueError(f'Unknown condition: {condition}')
    prefix, marker, tail = prompt.rpartition('\n\n[OUTPUT FORMAT]\n')
    suffix = '\n\n[ASSISTANT]\n'
    if not marker or not tail.endswith(suffix):
        raise ValueError('The prompt format changed; the baseline cannot be paired safely.')
    return prefix + marker + BASELINE + suffix


def visual_fences(answer: str) -> list[str]:
    # Presence alone is not renderability, factuality, relevance or usefulness.
    return [match.lower() for match in re.findall(
        r'(?im)^\s{0,3}(?:`{3,}|~{3,})\s*(mermaid|tutor-chart|tutor-tree(?:-invalid)?|tutor-matrix(?:-invalid)?)(?=\s|$)', answer)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True, help='Idle llama-server root, e.g. http://127.0.0.1:8008')
    parser.add_argument('--output', required=True, help='New JSONL output path; never overwritten')
    parser.add_argument('--style', choices=STYLES, default='socratic')
    parser.add_argument('--seed', type=int, default=42, help='Randomizes request order')
    args = parser.parse_args(argv)
    work = [(case, condition) for case in CASES for condition in ('baseline', 'candidate')]
    random.Random(args.seed).shuffle(work)
    try:
        # Fail before any network call if the destination already exists.
        with open(args.output, 'x', encoding='utf-8') as out:
            response = requests.get(args.url.rstrip('/') + '/v1/models', timeout=(5, 10))
            response.raise_for_status()
            ids = [row.get('id') for row in response.json().get('data', []) if isinstance(row, dict)]
            if not ids or not all(isinstance(item, str) and item for item in ids):
                raise ValueError('Endpoint did not return valid model IDs')
            print(f'{len(work)} real LLM requests; keep the tutor idle. No live RAG or TTS.', flush=True)
            failures = 0
            for index, ((case_id, question, review), condition) in enumerate(work, 1):
                prompt = prompt_for(question, args.style, condition)
                row = {'schema': 'visual-selection-pilot-v1', 'case_id': case_id,
                       'question': question, 'review_guidance': review, 'condition': condition,
                       'style': args.style, 'model_ids_reported': ids, 'seed_schedule': args.seed,
                       'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                       'prompt_characters': len(prompt), 'rag_mode': 'none', 'thinking_enabled': False,
                       'temperature': 0, 'cache_prompt_requested': False, 'max_output_tokens': 1024}
                try:
                    row.update(generate(args.url, prompt))
                except (requests.RequestException, ValueError, RuntimeError) as exc:
                    row.update({'error_type': type(exc).__name__, 'stream_done': False})
                row['visual_fences'] = visual_fences(row.get('answer', ''))
                row['complete'] = bool(row.get('stream_done') and row.get('finish_reason') == 'stop'
                                       and not row.get('unexpected_reasoning') and row.get('answer', '').strip())
                failures += not row['complete']
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                out.flush()
                print(f"[{index}/{len(work)}] {case_id} {condition}: complete={row['complete']} visuals={row['visual_fences']}", flush=True)
        print(f'Saved {args.output}. Incomplete requests: {failures}.')
        print('Review every answer for suitability, accuracy, numeric consistency, source claims, and valid rendering.')
        return 1 if failures else 0
    except (OSError, ValueError, TypeError, KeyError, requests.RequestException) as exc:
        print(f'Pilot could not continue: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
