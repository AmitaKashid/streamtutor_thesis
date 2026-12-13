"""Collect a small, opt-in visual-quality sample from the running model tunnels.

This never starts or stops services. It uses synthetic questions and a fixed,
synthetic evidence snippet, not the student's conversations or live RAG.
Results require human review. Run only while the tutor is idle.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests
from prompts.registry import compose_prompt
from scripts.evaluate_visual_selection import visual_fences

# These are the current local tunnel ports in frontend_api.REMOTE_MODEL_URLS.
# q5 is an alias for the q4 endpoint, so it is not queried twice.
MODELS = {
    'llama3_8b_q4': ('http://127.0.0.1:8000', 'legacy'),
    'gemma4_26b_q3': ('http://127.0.0.1:8007', 'thinking'),
    'qwen3_5_9b_q6': ('http://127.0.0.1:8008', 'thinking'),
    'gemma4_e4b_thinking': ('http://127.0.0.1:8005', 'thinking'),
    'bonsai2_9b_thinking': ('http://127.0.0.1:8006', 'thinking'),
}
CASES = {
    'tree': ('Explain a decision tree with a small hypothetical example and a visual.', None,
             'Review relevance, useful paths, correspondence with prose, and whether example data are clearly hypothetical.'),
    'source': ('Based only on the supplied data, which values appear in I30?',
               'Synthetic reference table: I30 | I22\nyes | better\nno | worse\nyes | no effect',
               'I30 contains yes/no; better/worse/no effect are values of I22. Do not invent column meanings.'),
    'matrix': ('Explain a binary confusion matrix and show a small labeled table.', None,
               'Check actual and predicted axes and all four TP, FP, FN and TN positions.'),
}


def healthy(url):
    try:
        response = requests.get(url + '/health', timeout=(2, 2))
        response.raise_for_status()
        return response.json().get('status') == 'ok'
    except (requests.RequestException, ValueError, AttributeError):
        return False


def sample(model, case):
    url, protocol = MODELS[model]
    question, evidence, review = CASES[case]
    prompt = compose_prompt(style='socratic', user_query=question, context=evidence,
                            example_context='source' if evidence else 'everyday', output_mode='written')
    if protocol == 'legacy':
        from llm.llmcli.providers.remote_http import RemoteHTTPProvider
        provider = RemoteHTTPProvider(url, read_timeout=60)
        stream = provider.stream(prompt)
    else:
        from llm.llmcli.providers.thinking_http import ThinkingHTTPProvider
        provider = ThinkingHTTPProvider(url)
        stream = provider.stream_with_cancel(prompt, None, thinking_enabled=False)
    start = time.perf_counter()
    first = None
    parts = []
    # Model diagnostic logs go to stderr so stdout remains one JSON value.
    with contextlib.redirect_stdout(sys.stderr):
        for piece in stream:
            if first is None and piece.strip():
                first = time.perf_counter() - start
            parts.append(piece)
    answer = ''.join(parts)
    if not answer.strip():
        raise ValueError('The model returned an empty answer')
    return {'model': model, 'case': case, 'question': question, 'review_guidance': review,
            'answer': answer, 'first_answer_seconds': first, 'total_seconds': time.perf_counter()-start,
            'visual_fences': visual_fences(answer), 'thinking_enabled': False,
            'evidence': 'fixed synthetic' if evidence else 'none', 'status': 'complete'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New JSONL path; existing files are never overwritten')
    parser.add_argument('--models', nargs='+', choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument('--cases', nargs='+', choices=tuple(CASES), default=list(CASES))
    parser.add_argument('--timeout', type=int, default=120, help='Maximum seconds per generation (10 to 300)')
    parser.add_argument('--child', nargs=2, metavar=('MODEL', 'CASE'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        try:
            print(json.dumps(sample(*args.child), ensure_ascii=False))
            return 0
        except Exception as exc:
            print(json.dumps({'status':'error', 'error':f'{type(exc).__name__}: {exc}'}))
            return 1
    if not args.output or not 10 <= args.timeout <= 300:
        parser.error('provide --output and a timeout from 10 to 300 seconds')
    try:
        with args.output.open('x', encoding='utf-8', newline='\n') as out:
            print('Synthetic checks only; keep the tutor idle. Thinking is disabled. Human review is required.', flush=True)
            incomplete = False
            for model in dict.fromkeys(args.models):
                if not healthy(MODELS[model][0]):
                    incomplete = True
                    row = {'model':model, 'status':'unavailable', 'reason':'health check failed'}
                    out.write(json.dumps(row) + '\n'); out.flush()
                    print(f'[SKIP] {model}: endpoint unavailable', flush=True)
                    continue
                for case in dict.fromkeys(args.cases):
                    command = [sys.executable, str(Path(__file__).resolve()), '--child', model, case]
                    try:
                        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8',
                                                errors='replace', timeout=args.timeout)
                        row = json.loads(result.stdout)
                        if not isinstance(row, dict):
                            raise ValueError('invalid child result')
                        row.update({'model':model, 'case':case})
                    except subprocess.TimeoutExpired:
                        row = {'model':model, 'case':case, 'status':'timeout'}
                    except (ValueError, json.JSONDecodeError):
                        row = {'model':model, 'case':case, 'status':'error', 'error':'invalid diagnostic output'}
                    incomplete |= row.get('status') != 'complete'
                    out.write(json.dumps(row, ensure_ascii=False) + '\n'); out.flush()
                    print(f"[{row['status'].upper()}] {model} / {case}", flush=True)
        print(f'Saved {args.output}. Review the answer, source fidelity and visual manually; fence presence is not a quality score.')
        return 1 if incomplete else 0
    except OSError as exc:
        print(f'Could not create or write output: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
