"""Evaluate retrieved and actually supplied evidence on a small development set.

Labels in the bundled exploratory set are provisional, incomplete and not
independently human reviewed. Do not treat these scores as thesis test results.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.rag_retrieve import RagRetriever

DECKS = {
    '1_Classification_Unit_DTs.pdf': 'DT', '1_Classification_Unit_NB.pdf': 'NB',
    '1_Classification_Unit_Underpinnings.pdf': 'UND',
    '2_Clustering_withSilhouetteSlide_removed.pdf': 'CL', '2_Clustering_Silhouette.pdf': 'SIL',
    'DataEng_3_FeatureSelection_HANDOUT.pdf': 'FEAT', 'Evaluation_Unit_1_Basics.pdf': 'E1',
    'Evaluation_Unit_2_Bestmodel.pdf': 'E2',
}


def percentile(values, percentile):
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    position = (len(values)-1)*percentile
    lo = int(position)
    hi = min(lo+1, len(values)-1)
    return values[lo] + (values[hi]-values[lo])*(position-lo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/retrieval.yaml')
    parser.add_argument('--cases', type=Path, default=ROOT/'experiments/slide_rag/reliability_cases_v2.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=3)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.cases.read_text(encoding='utf-8').splitlines() if line.strip()]
    retriever = RagRetriever(args.config)
    retriever.retrieve('decision tree', args.top_k)  # exclude one warmup from the timing sample
    rows = []
    for item in records:
        start = time.perf_counter()
        hits = retriever.retrieve(item['question'], args.top_k)
        context = retriever.format_context(hits)
        elapsed = (time.perf_counter()-start)*1000
        source_refs = [f"{DECKS.get(h.source_pdf, h.source_pdf)}:{h.slide_number}" for h in hits]
        included = [f"{DECKS.get(h.source_pdf, h.source_pdf)}:{h.slide_number}" for h in hits
                    if f'[{h.slide_id} | ' in context]
        groups = [set(group) for group in item['groups']]
        complete = all(set(included).intersection(group) for group in groups) if groups else None
        ranks = [i for i, source in enumerate(source_refs, 1) if any(source in group for group in groups)]
        rows.append({'id':item['id'],'split':item['split'],'category':item['category'],
                     'question':item['question'], 'anchor_groups':item['groups'],
                     'retrieved':source_refs,'context_sources':included,
                     'complete_context_anchors':complete,
                     'first_anchor_reciprocal_rank':1/ranks[0] if ranks else 0,
                     'source_count':len(included),'context_chars':len(context),
                     'reviewed_table_present':'[Reviewed PDF table transcription:' in context,
                     'visual_note_present':'[Reviewed PDF visual transcription' in context,
                     'latency_ms':round(elapsed,3)})
    summary = {}
    for split in sorted(set(row['split'] for row in rows)):
        selected = [row for row in rows if row['split']==split]
        positives = [row for row in selected if row['anchor_groups']]
        negatives = [row for row in selected if not row['anchor_groups']]
        comparisons = [row for row in positives if row['category']=='comparison']
        summary[split] = {'positive_n':len(positives),
                          'complete_context_anchor_count':sum(row['complete_context_anchors'] for row in positives),
                          'comparison_n':len(comparisons),
                          'comparison_complete_count':sum(row['complete_context_anchors'] for row in comparisons),
                          'no_course_evidence_n':len(negatives),
                          'no_course_evidence_with_context_count':sum(bool(row['context_sources']) for row in negatives),
                          'mean_first_anchor_reciprocal_rank':statistics.mean(row['first_anchor_reciprocal_rank'] for row in positives),
                          'warm_retrieval_context_ms_p50':round(percentile([row['latency_ms'] for row in selected],.5),3),
                          'warm_retrieval_context_ms_p95':round(percentile([row['latency_ms'] for row in selected],.95),3)}
    report={'description':'Provisional assistant-authored exploratory cases, incomplete page anchors; not a human-labeled holdout or answer-quality evaluation.',
            'config':args.config,'top_k':args.top_k,'python':platform.python_version(),
            'summary':summary,'cases':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
