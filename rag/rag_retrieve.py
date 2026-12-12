"""Slide retrieval with an opt-in legacy dense configuration.

The default index was built from the supplied PDFs. Ranked evidence remains
linked to the original physical PDF page; extracted text may not represent
all graphical or mathematical content.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
from sentence_transformers import SentenceTransformer

from rag.hybrid_retrieval import BM25, reciprocal_rank_fusion


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pick_device(device: str) -> str:
    device = (device or 'auto').lower()
    if device in ('cpu', 'cuda'):
        return device
    return 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES', '') not in ('', '-1') else 'cpu'


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _sha256_text(path: Path) -> str:
    # Text-mode universal newline handling makes this stable across Windows and
    # Unix Git checkouts without weakening source PDF/index byte validation.
    return hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()


@dataclass
class RagHit:
    score: float
    slide_id: str
    lecture_id: str
    slide_number: Any
    title: str
    source_pdf: str
    text: str
    score_kind: str = 'cosine'
    reviewed_note: str = ''
    source_text: str = ''
    overlay_pages: tuple[int, ...] = ()


class RagRetriever:
    def __init__(self, config_path: str = 'configs/retrieval.yaml'):
        with open(config_path, 'r', encoding='utf-8') as stream:
            cfg = yaml.safe_load(stream)
        self.model_name = cfg['embedding_model']
        self.kb_slides_path = cfg.get('kb_slides_path', 'data/kb/slides_clean.jsonl')
        self.top_k = int(cfg.get('top_k', 3))
        self.max_context_chars = int(cfg.get('max_context_chars', 6000))
        self.device = pick_device(cfg.get('device', 'auto'))
        self.mode = cfg.get('retrieval_mode', 'dense')
        self.slide_text_map = {s['slide_id']: s['text_for_embedding'] for s in read_jsonl(self.kb_slides_path)}

        if self.mode == 'hybrid':
            self._load_hybrid(cfg)
        elif self.mode == 'dense':
            self._load_legacy(cfg)
        else:
            raise ValueError(f'Unsupported RAG retrieval mode: {self.mode}')

    def _load_hybrid(self, cfg):
        manifest_path = Path(cfg['manifest_path'])
        corpus_path = Path(cfg['slide_aware_corpus_path'])
        index_path = Path(cfg['slide_aware_index_path'])
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if manifest.get('schema') != 'slide-aware-rag-v1':
                raise ValueError('unsupported manifest schema')
            if manifest['embedding_model'] != self.model_name:
                raise ValueError('embedding model does not match the index')
            if _sha256_text(corpus_path) != manifest['corpus_sha256_normalized_newlines']:
                raise ValueError('slide corpus checksum mismatch')
            if _sha256_file(index_path) != manifest['index_sha256']:
                raise ValueError('vector index checksum mismatch')
            pdf_dir = Path(cfg.get('pdf_dir', 'data/pdfs'))
            for name, expected in manifest['documents'].items():
                if Path(name).name != name or '/' in name or '\\' in name:
                    raise ValueError('invalid PDF name in manifest')
                if _sha256_file(pdf_dir / name) != expected:
                    raise ValueError(f'source PDF changed: {name}')
            rows = read_jsonl(str(corpus_path))
            with np.load(index_path, allow_pickle=False) as arrays:
                vecs = arrays['vecs'].astype(np.float32, copy=False)
                ids = arrays['ids'].tolist()
            if (not rows or len(rows) != manifest['records'] or vecs.shape != (len(rows), 384)
                    or ids != [row['slide_id'] for row in rows] or not np.isfinite(vecs).all()):
                raise ValueError('slide corpus and vector index do not match')
            self.rows = rows
            self.vecs = vecs
            self.query_prefix = manifest['query_prefix']
            self.lexical = BM25([row['index_text'] for row in rows])
            self.rrf_constant = int(cfg.get('rrf_constant', 10))
            self.rrf_depth = int(cfg.get('rrf_depth', 20))
            if self.rrf_constant <= 0 or self.rrf_depth <= 0:
                raise ValueError('RRF settings must be positive')
            revision = manifest['embedding_revision']
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f'The slide-aware RAG assets could not be verified: {exc}. '
                'Restore the matching PDF and index files or use configs/retrieval_legacy.yaml.'
            ) from exc
        # Query and document embeddings must use the exact same model revision.
        self.embedder = SentenceTransformer(self.model_name, device=self.device, revision=revision)

    def _load_legacy(self, cfg):
        index_path = Path(cfg['index_dir']) / f"{cfg['index_name']}.npz"
        if not index_path.exists():
            raise FileNotFoundError(f'Index not found: {index_path} (run python rag/build_index.py)')
        # The older, locally built index contains NumPy object arrays. Retained
        # solely for compatibility; the new index does not use pickle.
        with np.load(index_path, allow_pickle=True) as arrays:
            self.vecs = arrays['vecs']
            self.slide_ids = arrays['slide_ids']
            self.titles = arrays['titles']
            self.slide_numbers = arrays['slide_numbers']
            self.lecture_ids = arrays['lecture_ids']
            self.source_pdfs = arrays['source_pdfs']
        self.embedder = SentenceTransformer(self.model_name, device=self.device)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RagHit]:
        query = (query or '').strip()
        if not query:
            return []
        k = self.top_k if top_k is None else int(top_k)
        if k <= 0:
            raise ValueError('top_k must be positive')
        text = self.query_prefix + query if self.mode == 'hybrid' else query
        qv = self.embedder.encode([text], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)[0]
        if self.vecs.shape[1] != qv.shape[0]:
            raise RuntimeError('Query embedding does not match the RAG index dimensions')
        scores = self.vecs @ qv
        dense = np.argsort(-scores, kind='stable').tolist()
        if self.mode == 'hybrid':
            ranked = reciprocal_rank_fusion(dense, self.lexical.rank(query),
                                            constant=self.rrf_constant, depth=self.rrf_depth)
            hits = []
            for j, score in ranked[:k]:
                row = self.rows[j]
                hits.append(RagHit(score=score, score_kind='rrf', slide_id=row['slide_id'],
                                   lecture_id=row['lecture_id'], slide_number=row['pdf_page'],
                                   title=row['title'], source_pdf=row['source_pdf'], text=row['context_text'],
                                   reviewed_note=row.get('reviewed_note', ''),
                                   source_text=self.slide_text_map.get(row['slide_id'], ''),
                                   overlay_pages=tuple(row.get('overlay_pages', ()))))
            return hits
        hits = []
        for j in dense[:min(k, len(dense))]:
            sid = str(self.slide_ids[j])
            number = self.slide_numbers[j]
            hits.append(RagHit(score=float(scores[j]), slide_id=sid, lecture_id=str(self.lecture_ids[j]),
                               slide_number=number.item() if hasattr(number, 'item') else number,
                               title=str(self.titles[j]), source_pdf=str(self.source_pdfs[j]),
                               text=self.slide_text_map.get(sid, '')))
        return hits

    def format_context(self, hits: List[RagHit]) -> str:
        from rag.reviewed_tables import reviewed_table_note
        blocks = []
        warning = (
            '[PDF extraction note: Layout, symbols, equations and figures may be incomplete or out of order. '
            'Use labeled reviewed transcriptions when available. Do not infer missing table relationships '
            'or diagram details; if the evidence is unclear, say so and refer to the original page.]\n\n'
            if hits and getattr(self, 'mode', 'dense') == 'hybrid' else ''
        )
        used = len(warning)
        for h in hits:
            # PDF pages are not always the same as the number printed on a slide.
            score_kind = getattr(h, 'score_kind', 'cosine')
            score_label = f'score={h.score:.3f}' if score_kind == 'cosine' else f'{score_kind} score={h.score:.3f}'
            block = f'[{h.slide_id} | {h.source_pdf} | PDF page {h.slide_number} | {h.title} | {score_label}]\n{h.text}'
            separator = '\n\n---\n\n' if blocks else ''
            if used + len(separator) + len(block) > self.max_context_chars:
                break
            blocks.append((block, h))
            used += len(separator) + len(block)
        enriched_blocks = []
        for block, h in blocks:
            notes = []
            review = getattr(h, 'reviewed_note', '')
            if review:
                notes.append('[Reviewed PDF visual transcription; the original page is authoritative.]\n' + review)
            source_text = getattr(h, 'source_text', '') or h.text
            table = reviewed_table_note(h.slide_id, h.source_pdf, source_text)
            if table:
                notes.append(table)
            for note in notes:
                # Preserve all selected raw contexts before using spare space.
                if used + len(note) + 2 <= self.max_context_chars:
                    block += '\n\n' + note
                    used += len(note) + 2
            enriched_blocks.append(block)
        return warning + '\n\n---\n\n'.join(enriched_blocks) if enriched_blocks else ''

    def build_prompt(self, query: str, context: str) -> str:
        return ('Use the provided context to answer the question. '
                'If the context is insufficient, answer from general knowledge but say so briefly.\n\n'
                f'Context:\n{context}\n\nQuestion:\n{query}\n\nAnswer (brief):')
