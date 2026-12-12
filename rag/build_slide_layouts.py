"""Archive extracted page geometry without modifying the original PDFs.

Usage: python -m rag.build_slide_layouts
Text is an extraction aid, not a transcription of a formula or diagram. The
original PDF remains the authoritative source for layout and all graphics.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import fitz

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / 'data' / 'pdfs'
OUTPUT = ROOT / 'data' / 'kb' / 'slide_layouts_v1.jsonl.gz'


def box(value):
    return [round(float(x), 2) for x in value]


def extract(pdf: Path):
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    with fitz.open(pdf) as doc:
        for number, page in enumerate(doc, 1):
            lines = []
            for block in page.get_text('dict', sort=True)['blocks']:
                if block.get('type') != 0:
                    continue
                for line in block.get('lines', []):
                    spans = [
                        {'text': span['text'], 'bbox': box(span['bbox']),
                         'font': span.get('font', ''), 'size': round(float(span.get('size', 0)), 2)}
                        for span in line.get('spans', []) if span.get('text')
                    ]
                    if spans:
                        lines.append({'bbox': box(line['bbox']), 'spans': spans})
            yield {
                'schema': 'slide-page-layout-v1', 'source_pdf': pdf.name,
                'source_sha256': digest, 'pdf_page': number, 'page_bbox': box(page.rect),
                'lines': lines,
                'images': [{'bbox': box(image['bbox']), 'width': image['width'], 'height': image['height']}
                           for image in page.get_image_info()],
                'vector_graphic_count': len(page.get_drawings()),
            }


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(PDF_DIR.glob('*.pdf'))
    if not files:
        raise SystemExit(f'No PDFs found in {PDF_DIR}')
    count = 0
    # Replace the archive only after successful extraction of all pages.
    with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, suffix='.tmp', delete=False) as temporary:
        tmp = Path(temporary.name)
    try:
        with tmp.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as compressed:
            for pdf in files:
                for record in extract(pdf):
                    compressed.write((json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8'))
                    count += 1
        tmp.replace(OUTPUT)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'Archived layout for {count} pages from {len(files)} PDFs: {OUTPUT}')


if __name__ == '__main__':
    main()
