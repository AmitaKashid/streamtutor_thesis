"""Run a source-anchor diagnostic on the existing judge dataset.

The labels are provisional and not exhaustive; this is not a human-labelled
retrieval test set. This script does not change judge prompts, labels or splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import pilot_utils as b
from app.followup_retrieval import followup_retrieval_query
from rag.hybrid_retrieval import BM25, reciprocal_rank_fusion


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-dir', type=Path, default=HERE / 'local-results')
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()
    rows = [json.loads(line) for line in (ROOT / 'data/judge_evaluation/streamtutor_judge_dataset_v3/questions.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = [row for row in rows if row['retrieval']['condition'] == 'relevant']
    aliases = {name: key for key, (name, _, _) in b.DECKS.items()}
    chunks = [json.loads(line) for line in (args.experiment_dir/'slide-repaired.jsonl').read_text(encoding='utf-8').splitlines()]
    vecs = np.load(args.experiment_dir/'selected-doc-vecs.npy', allow_pickle=False)
    lexical = BM25([x['index_text'] for x in chunks])
    with np.load(ROOT/'data/index/bge_small_slide_level.npz', allow_pickle=True) as old:
        old_vecs = old['vecs']
        old_pages = [f'{aliases[str(name)]}:{int(page)}' for name,page in zip(old['source_pdfs'],old['slide_numbers'])]
    torch.set_num_threads(4)
    model = SentenceTransformer('BAAI/bge-small-en-v1.5', revision=b.MODELS['bge-small'][1],
                                device='cpu', local_files_only=args.offline)
    queries = []
    for row in rows:
        history, user = [], None
        for item in row['conversation_history']:
            if item['role'] == 'user':
                user = item['content']
            elif item['role'] == 'assistant' and user is not None:
                history.append({'user':user, 'assistant':item['content']})
                user = None
        queries.append(followup_retrieval_query(row['user_utterance'], history))
    old_queries = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    queries_with_prefix = model.encode([b.BGE_INSTRUCTION + q for q in queries], normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False)
    results = []
    for row, query, old_query, embedded in zip(rows, queries, old_queries, queries_with_prefix):
        source = row['retrieval']['source']
        name = source['filename'].replace('(3).pdf', '.pdf')
        gold = {f"{aliases[name]}:{page}" for page in source['pages']}
        old_rank = np.argsort(-(old_vecs @ old_query),kind='stable').tolist()
        dense = np.argsort(-(vecs @ embedded),kind='stable').tolist()
        fusion = reciprocal_rank_fusion(dense, lexical.rank(query), constant=10, depth=20)
        candidates = [('current',[old_pages[i] for i in old_rank]),
                      ('candidate',[chunks[i]['pages'][0] for i, _ in fusion])]
        for name, pages in candidates:
            rank = next((i+1 for i,page in enumerate(pages[:10]) if page in gold), None)
            results.append({'question_id':row['question_id'], 'split':row['split'], 'config':name,
                            'gold_anchor_pages':sorted(gold), 'rank':rank,
                            'hit@2':bool(rank and rank<=2), 'hit@3':bool(rank and rank<=3),
                            'hit@5':bool(rank and rank<=5), 'mrr@10':1/rank if rank else 0,
                            'top5':pages[:5]})
    for name in ['current','candidate']:
        group=[x for x in results if x['config']==name]
        print(name, 'n',len(group), 'hit2',sum(x['hit@2'] for x in group),
              'hit3',sum(x['hit@3'] for x in group), 'hit5',sum(x['hit@5'] for x in group),
              'MRR',sum(x['mrr@10'] for x in group)/len(group))
    (args.experiment_dir/'secondary-diagnostic.json').write_text(
        json.dumps({'description':'Previously authored judge-evaluation questions with relevant source-page anchors; page labels are provisional and not exhaustive. This is diagnostic only, not a held-out human-labeled gold set. The candidate was fixed using development questions before this run.','results':results},indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
