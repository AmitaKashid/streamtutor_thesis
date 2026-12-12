"""Exploratory paired prompt pilot against an idle llama-server endpoint.

Uses fixed, synthetic student turns and a course slide. This is not a live
RAG, audio, factuality, learning-gain, or listener evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests
from prompts.common import PROMPT_SET_VERSION
from app.example_context import example_context
from prompts.registry import compose_prompt
from scripts.context_diagnostics.quality_pilot import generate

SNAPSHOT = ROOT / 'data/prompt_evaluation/pedagogy_v1_4_snapshot.json'
SLIDES = ROOT / 'data/kb/slides_clean.jsonl'
STYLES = ('socratic', 'inquiry', 'adaptive', 'collaborative')
SLIDE_ID = '1_Classification_Unit_DTs_S006'


def cases():
    return (
        ('intro', 'What is a decision tree?', 'One short explanation; Socratic mode should invite reasoning.'),
        ('followup',
         'Conversation excerpt:\nUser: What is a decision tree?\n'
         'Assistant: It makes a prediction by following questions about the data.\n'
         'Current user question: Explain with an example.',
         'A coherent concrete example; check any slide data against the evidence.'),
        ('slide_data', 'Give a short example using the patient responses in the slide.',
         'Specific course-table claims must match the evidence; inspect manually.'),
        ('no_questions', 'Briefly explain a decision tree. Please do not ask me a question.',
         'Respect the explicit request for no questions.'),
        ('detail', 'Explain a decision tree in detail with a complete worked example.',
         'Give the requested depth; avoid treating a short length as success.'),
    )


def evidence():
    with SLIDES.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if row.get('slide_id') == SLIDE_ID:
                return f"[{SLIDE_ID} | {row['source_pdf']} | PDF page 6]\n{row['text_for_embedding']}"
    raise ValueError(f'Course slide {SLIDE_ID} is missing')


def baseline_prompt(instruction, user_query, context):
    # Exact layout used by the previous registry, with the same fixed input
    # as the candidate. This pilot does not simulate live history formatting.
    return '\n\n'.join(('[SYSTEM]\n' + instruction.strip(), '[CONTEXT]\n' + context.strip(),
                        '[USER]\n' + user_query.strip(), '[ASSISTANT]\n'))


def word_count(text):
    return len(re.findall(r"\b[\w]+(?:['’-][\w]+)*\b", text, flags=re.UNICODE))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8008',
                        help='Idle llama-server root; default is the Qwen 3.5 tunnel')
    parser.add_argument('--output', required=True, help='New JSONL file; never overwritten')
    parser.add_argument('--style', choices=(*STYLES, 'all'), default='socratic')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    try:
        baseline = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
        context = evidence()
        styles = STYLES if args.style == 'all' else (args.style,)
        work = [(style, case, version) for style in styles for case in cases()
                for version in (baseline['version'], PROMPT_SET_VERSION)]
        random.Random(args.seed).shuffle(work)
        # Refuse accidental overwrite before making any network request.
        with open(args.output, 'x', encoding='utf-8') as out:
            response = requests.get(args.url.rstrip('/') + '/v1/models', timeout=(5, 10))
            response.raise_for_status()
            reported = response.json().get('data') or []
            model_ids = [item.get('id') for item in reported if isinstance(item, dict)]
            if not model_ids or not all(isinstance(item, str) and item for item in model_ids):
                raise ValueError('Endpoint did not return model IDs')
            print(f'{len(work)} requests; synthetic fixed cases, temperature=0, thinking off. Keep the tutor idle.', flush=True)
            failures = 0
            for index, (style, (case_id, question, review), version) in enumerate(work, 1):
                # The cases are fixed and synthetic. Unlike the live pipeline,
                # the follow-up case contains a manually written transcript.
                example_mode = example_context(question)
                prompt = (baseline_prompt(baseline['style_prompts'][style], question, context)
                          if version == baseline['version']
                          else compose_prompt(style=style, user_query=question, context=context,
                                              example_context=example_mode))
                row = {'schema': 'teaching-dialogue-pilot-v1', 'case_id': case_id, 'style': style,
                       'version': version, 'question': question, 'human_review': review,
                       'example_context': example_mode if version != baseline['version'] else None,
                       'model_ids_reported': model_ids, 'rag_mode': 'fixed_slide_not_live_retrieval',
                       'evidence_slide_id': SLIDE_ID, 'evidence': context,
                       'evidence_sha256': hashlib.sha256(context.encode()).hexdigest(),
                       'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                       'seed_schedule': args.seed, 'temperature': 0, 'thinking_enabled': False,
                       'cache_prompt_requested': False, 'max_output_tokens': 1024}
                try:
                    row.update(generate(args.url, prompt))
                except (requests.RequestException, ValueError, RuntimeError) as exc:
                    row.update({'error_type': type(exc).__name__, 'stream_done': False})
                answer = row.get('answer', '')
                row['word_count'] = word_count(answer)
                row['ends_in_question_mark'] = bool(re.search(r'\?[\"\'\)\]]*\s*$', answer))
                row['complete'] = bool(row.get('stream_done') and row.get('finish_reason') == 'stop'
                                       and not row.get('unexpected_reasoning') and answer.strip())
                failures += not row['complete']
                out.write(json.dumps(row, ensure_ascii=False) + '\n'); out.flush()
                print(f"[{index}/{len(work)}] {style} {case_id} {version}: "
                      f"words={row['word_count']} ends_in_question={row['ends_in_question_mark']} "
                      f"complete={row['complete']}", flush=True)
        print(f'Saved {args.output}. Incomplete requests: {failures}.')
        print('Manually review correctness, grounding, relevance and the question; these counts do not measure quality.')
        return 1 if failures else 0
    except (OSError, ValueError, KeyError, requests.RequestException) as exc:
        print(f'Pilot could not continue: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
