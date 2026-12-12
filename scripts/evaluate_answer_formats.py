"""Compare spoken and written prompts on fixed questions; review answers manually.

This makes real generation requests to an idle LLM endpoint, but does not run
live retrieval, speech synthesis, or measure learning. Output is never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests
from app.example_context import example_context
from prompts.common import PROMPT_SET_VERSION
from prompts.registry import compose_prompt
from scripts.context_diagnostics.quality_pilot import generate
from scripts.evaluate_teaching_dialogue import STYLES, cases, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True, help='Idle llama-server root, for example http://127.0.0.1:8008')
    parser.add_argument('--output', required=True, help='New JSONL file; never overwritten')
    parser.add_argument('--style', choices=(*STYLES, 'all'), default='socratic')
    parser.add_argument('--case', choices=(*(case[0] for case in cases()), 'all'), default='all')
    parser.add_argument('--seed', type=int, default=42, help='Randomized request order, not a model sampling seed')
    args = parser.parse_args(argv)
    try:
        context = evidence()
        styles = STYLES if args.style == 'all' else (args.style,)
        selected = tuple(case for case in cases() if args.case == 'all' or case[0] == args.case)
        work = [(style, case, mode) for style in styles for case in selected for mode in ('spoken', 'written')]
        random.Random(args.seed).shuffle(work)
        with open(args.output, 'x', encoding='utf-8') as out:
            response = requests.get(args.url.rstrip('/') + '/v1/models', timeout=(5, 10))
            response.raise_for_status()
            models = [item.get('id') for item in response.json().get('data', []) if isinstance(item, dict)]
            if not models or not all(isinstance(item, str) and item for item in models):
                raise ValueError('Endpoint did not return model IDs')
            print(f'{len(work)} real LLM requests; keep the tutor idle. No TTS or live retrieval is tested.', flush=True)
            failures = 0
            for index, (style, (case_id, question, review), mode) in enumerate(work, 1):
                example_mode = example_context(question)
                prompt = compose_prompt(style=style, user_query=question, context=context,
                                        example_context=example_mode, output_mode=mode)
                row = {
                    'schema': 'answer-format-pilot-v1', 'case_id': case_id, 'style': style,
                    'answer_format': mode, 'prompt_version': PROMPT_SET_VERSION,
                    'question': question, 'human_review': review, 'model_ids_reported': models,
                    'example_context': example_mode, 'rag_mode': 'fixed_slide_not_live_retrieval',
                    'evidence_sha256': hashlib.sha256(context.encode('utf-8')).hexdigest(),
                    'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
                    'seed_schedule': args.seed, 'temperature': 0, 'thinking_enabled': False,
                    'cache_prompt_requested': False, 'max_output_tokens': 1024,
                }
                try:
                    row.update(generate(args.url, prompt))
                except (requests.RequestException, ValueError, RuntimeError) as exc:
                    row.update({'error_type': type(exc).__name__, 'stream_done': False})
                row['complete'] = bool(row.get('stream_done') and row.get('finish_reason') == 'stop'
                                       and not row.get('unexpected_reasoning') and row.get('answer', '').strip())
                failures += not row['complete']
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                out.flush()
                print(f"[{index}/{len(work)}] {style} {case_id} {mode}: complete={row['complete']}", flush=True)
        print(f'Saved {args.output}. Incomplete requests: {failures}.')
        print('Manually review correctness, grounding, teaching, length, and the suitability of the format.')
        return 1 if failures else 0
    except (OSError, ValueError, TypeError, KeyError, requests.RequestException) as exc:
        print(f'Pilot could not continue: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
