"""Create the frozen retrieval assets from the reproducible slide pilot output.

This is an offline research/build utility; it never runs during tutor startup.
The checked-in PDFs and pre-existing slide metadata are required. The input
vectors must have been produced for exactly the input layout, in the same order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DECKS = {
    'DT': '1_Classification_Unit_DTs.pdf',
    'NB': '1_Classification_Unit_NB.pdf',
    'UND': '1_Classification_Unit_Underpinnings.pdf',
    'CL': '2_Clustering_withSilhouetteSlide_removed.pdf',
    'SIL': '2_Clustering_Silhouette.pdf',
    'FEAT': 'DataEng_3_FeatureSelection_HANDOUT.pdf',
    'E1': 'Evaluation_Unit_1_Basics.pdf',
    'E2': 'Evaluation_Unit_2_Bestmodel.pdf',
}
REVISION = '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'


def digest_bytes(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_text(path):
    return hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout', type=Path, required=True, help='slide-repaired.jsonl from the experiment')
    parser.add_argument('--vectors', type=Path, required=True, help='selected-doc-vecs.npy from the same run')
    parser.add_argument('--corpus-report', type=Path, required=True, help='corpus.json from the same run')
    args = parser.parse_args()
    corpus = json.loads(args.corpus_report.read_text(encoding='utf-8'))
    slides = [json.loads(line) for line in (ROOT / 'data/kb/slides_clean.jsonl').read_text(encoding='utf-8').splitlines()]
    lookup = {(s['source_pdf'], int(s['slide_number'])): s for s in slides}
    evidence = json.loads((ROOT / 'experiments/slide_rag/verified_evidence.json').read_text(encoding='utf-8'))
    entries = [json.loads(line) for line in args.layout.read_text(encoding='utf-8').splitlines()]
    metadata_path = args.vectors.with_suffix('.json')
    try:
        vector_metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise SystemExit(f'Missing or invalid vector metadata {metadata_path}: {exc}') from exc
    ordered = json.dumps([entry['index_text'] for entry in entries], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if (vector_metadata.get('embedding_model') != 'BAAI/bge-small-en-v1.5'
            or vector_metadata.get('embedding_revision') != REVISION
            or vector_metadata.get('ordered_index_text_sha256') != hashlib.sha256(ordered).hexdigest()
            or vector_metadata.get('vectors_sha256') != digest_bytes(args.vectors)):
        raise SystemExit('Vector metadata does not match the ordered texts, model revision or vector file')
    vecs = np.load(args.vectors, allow_pickle=False)
    if vecs.shape != (len(entries), 384) or not np.isfinite(vecs).all():
        raise SystemExit('Vector dimensions or values are invalid')
    if not np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4):
        raise SystemExit('Expected normalized document vectors')
    document_hashes = {name: digest_bytes(ROOT / 'data/pdfs' / name) for name in DECKS.values()}
    for key, name in DECKS.items():
        if corpus['inputs'][key]['sha256'] != document_hashes[name]:
            raise SystemExit(f'Source PDF does not match the experiment: {name}')
    previous_builds = {}
    for old_page, final_page in corpus['collapsed'].items():
        previous_builds.setdefault(final_page, []).append(int(old_page.split(':')[1]))
    output = []
    for entry in entries:
        deck, number = entry['id'].split(':')
        page = int(number)
        slide = lookup[(DECKS[deck], page)]
        note = evidence.get(entry['id'], '')
        context = entry['context']
        if note:
            prefix = note + '\n\nOriginal extracted text\n'
            if not context.startswith(prefix):
                raise SystemExit(f'Unexpected evidence context for {entry["id"]}')
            context = context[len(prefix):]
        output.append({'slide_id': slide['slide_id'], 'lecture_id': slide['lecture_id'],
                       'source_pdf': slide['source_pdf'], 'pdf_page': page, 'title': slide['title'],
                       'index_text': entry['index_text'], 'context_text': context,
                       'reviewed_note': note,
                       'overlay_pages': sorted(previous_builds.get(entry['id'], []))})
    kb = ROOT / 'data/kb/slide_aware_v1.jsonl'
    index = ROOT / 'data/index/slide_aware_bge_small_v1.npz'
    manifest_path = ROOT / 'data/kb/slide_aware_manifest_v1.json'
    kb.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in output), encoding='utf-8', newline='\n')
    np.savez_compressed(index, vecs=vecs.astype(np.float32), ids=np.asarray([s['slide_id'] for s in output], dtype=str))
    manifest = {'schema': 'slide-aware-rag-v1', 'embedding_model': 'BAAI/bge-small-en-v1.5',
                'embedding_revision': REVISION, 'query_prefix': 'Represent this sentence for searching relevant passages: ',
                'documents': document_hashes, 'corpus_sha256_normalized_newlines': digest_text(kb),
                'index_sha256': digest_bytes(index), 'records': len(output),
                'reviewed_pages': sorted(evidence),
                'collapsed_text_overlays': corpus['collapsed'],
                'excluded_navigation_pages': corpus['excluded'],
                'provenance_note': 'Text-overlap overlay collapse was not a visual equivalence check. All original PDF pages remain in the source files.'}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(f'Created {len(output)} slide records and vectors; manifest: {manifest_path}')


if __name__ == '__main__':
    main()
