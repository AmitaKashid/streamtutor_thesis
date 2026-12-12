"""Paired retrieval pilot for the eight supplied Data Mining slide decks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from itertools import groupby
import json
from pathlib import Path
import platform
import re
import subprocess
import time
import unicodedata

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DECKS = {
    "DT": ("1_Classification_Unit_DTs.pdf", "Classification / Decision Trees", 25),
    "NB": ("1_Classification_Unit_NB.pdf", "Classification / Naive Bayes", 17),
    "UND": ("1_Classification_Unit_Underpinnings.pdf", "Classification / Underpinnings", 15),
    "CL": ("2_Clustering_withSilhouetteSlide_removed.pdf", "Clustering", 71),
    "SIL": ("2_Clustering_Silhouette.pdf", "Clustering / Silhouette correction", 3),
    "FEAT": ("DataEng_3_FeatureSelection_HANDOUT.pdf", "Data Engineering / Feature Selection", 28),
    "E1": ("Evaluation_Unit_1_Basics.pdf", "Model Evaluation / Classifier Evaluation Basics", 29),
    "E2": ("Evaluation_Unit_2_Bestmodel.pdf", "Model Evaluation / Finding the Best Model", 24),
}
MODELS = {
    "bge-small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "onnx/model.onnx"),
    "bge-base": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", "onnx/model.onnx"),
    "e5-small": ("intfloat/e5-small-v2", "ffb93f3bd4047442299a41ebb6fa998a38507c52", "model.onnx"),
}
RERANKER = ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a", "onnx/model.onnx")
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "
STOP = set("a an and are as at be by can could do does for how i in is it me of on or that the this to was were what when where which who will with would you".split())


def jread(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jwrite(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def flat(text):
    return " ".join(text.split())


def terms(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [term for term in re.findall(r"[^\W_]+", text) if term not in STOP]


@dataclass(frozen=True)
class Page:
    source: str
    deck: str
    pdf_page: int
    printed: int | None
    raw: str
    clean: str
    navigation: bool


@dataclass(frozen=True)
class Chunk:
    id: str
    pages: tuple[str, ...]
    text: str
    context: str


def read_pages(pdf_dir):
    pages, manifest = [], {}
    for deck, (filename, _, total_slides) in DECKS.items():
        path = pdf_dir / filename
        raw = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True, encoding="utf-8")
        # Poppler terminates the file with a page separator.
        raw_pages = raw.split("\f")[:-1]
        assert raw_pages and all(page.strip() for page in raw_pages), filename
        headers = Counter(flat(page.strip().splitlines()[0]) for page in raw_pages)
        deck_headers = {line for line, n in headers.items() if n >= max(4, len(raw_pages) // 3)}
        footer_number = re.compile(rf"(?<!\d)(\d+)\s*/\s*{total_slides}\s*$")
        for number, raw_page in enumerate(raw_pages, 1):
            lines = raw_page.strip().splitlines()
            if flat(lines[0]) in deck_headers:
                lines.pop(0)
            match = footer_number.search(lines[-1])
            printed = int(match[1]) if match else None
            if lines[-1].lstrip().startswith("Myra Spiliopoulou") and "···" in lines[-1]:
                lines.pop()
            elif "Introduction to Data Mining, 2nd Edition" in lines[-1] and re.search(r"\d{2}/\d{2}/\d{4}", lines[-1]):
                lines.pop()
            elif match and deck == "CL":
                lines[-1] = lines[-1][:match.start()]
            clean = "\n".join(lines).strip()
            body = [line.strip() for line in clean.splitlines() if line.strip()]
            agenda = len(body) >= 3 and all(re.match(r"^\d+\s", line) for line in body) and body[-1].endswith("Closing")
            nav = number == 1 or agenda or (bool(body) and body[0].startswith("Thank you very much"))
            pages.append(Page(f"{deck}:{number}", deck, number, printed, raw_page.strip(), clean, nav))
        manifest[deck] = {"file": filename, "pdf_pages": len(raw_pages), "sha256": file_sha(path)}
    return pages, manifest


def canonical_pages(pages):
    canonical, collapsed = [], {}
    for _, group in groupby(pages, key=lambda page: (page.deck, page.printed)):
        builds = list(group)
        final = builds[-1]
        final_terms = Counter(terms(final.clean))
        # Apply only to consecutive pages with an explicit shared printed ID.
        covers_prior = all(
            sum((Counter(terms(prior.clean)) & final_terms).values()) >= 0.95 * len(terms(prior.clean))
            for prior in builds[:-1]
        )
        if final.printed is not None and covers_prior:
            canonical.append(final)
            collapsed.update({prior.source: final.source for prior in builds[:-1]})
        else:
            canonical.extend(builds)
    return canonical, collapsed


def length(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def fixed_windows(pages, tokenizer, size=180, overlap=30):
    chunks = []
    for deck, group in groupby(pages, key=lambda page: page.deck):
        doc, spans = "", {}
        for page in group:
            start = len(doc)
            doc += page.clean + "\n\n"
            spans[page.source] = (start, len(doc), length(tokenizer, page.clean))
        offsets = tokenizer.encode(doc, add_special_tokens=False).offsets
        for start in range(0, len(offsets), size - overlap):
            window = offsets[start:start + size]
            lo, hi = window[0][0], window[-1][1]
            source_ids = []
            for source, (page_lo, page_hi, page_tokens) in spans.items():
                if page_lo < hi and page_hi > lo:
                    contributed = sum(page_lo <= a and b <= page_hi for a, b in window)
                    if contributed >= min(48, (page_tokens + 1) // 2):
                        source_ids.append(source)
            text = doc[lo:hi]
            chunks.append(Chunk(f"{deck}/window/{start}", tuple(source_ids), text, text))
            if start + size >= len(offsets):
                break
    return chunks


def child_chunks(page, tokenizer, target=110):
    blocks = re.split(r"\n\s*\n", page.clean)
    if len(blocks) == 1:
        return [Chunk(page.source, (page.source,), page.clean, page.clean)]
    title = flat(blocks[0])
    parent_context = page.clean
    chunks, pending = [], []
    for block in blocks[1:]:
        candidate = "\n\n".join([title, *pending, block])
        if pending and length(tokenizer, candidate) > target:
            text = "\n\n".join([title, *pending])
            chunks.append(Chunk(f"{page.source}/block/{len(chunks)}", (page.source,), text, parent_context))
            pending.clear()
        pending.append(block)
    text = "\n\n".join([title, *pending])
    chunks.append(Chunk(f"{page.source}/block/{len(chunks)}", (page.source,), text, parent_context))
    return chunks


def build_layouts(pages, canonical, repairs, tokenizer):
    def whole(page, text=None):
        body = page.clean if text is None else text
        return Chunk(page.source, (page.source,), body, body)

    def repaired(page):
        if page.source not in repairs:
            return whole(page)
        title = next((line.strip() for line in page.clean.splitlines() if len(line.strip()) >= 15), "")
        indexed = title + "\n" + repairs[page.source]
        context = repairs[page.source] + "\n\nOriginal extracted text\n" + page.clean
        return Chunk(page.source, (page.source,), indexed, context)

    material = [page for page in canonical if page.clean and not page.navigation]
    pairs = []
    for _, deck in groupby(material, key=lambda page: page.deck):
        within_deck = list(deck)
        for first, second in zip(within_deck, within_deck[1:]):
            body = first.clean + "\n\n" + second.clean
            pairs.append(Chunk(f"{first.source}+{second.source}", (first.source, second.source), body, body))
    return {
        "raw-page": [whole(page, page.raw) for page in pages],
        "clean-page": [whole(page) for page in pages if page.clean],
        "dedup-page": [whole(page) for page in canonical if page.clean],
        "slide": [whole(page) for page in material],
        "slide-labeled": [
            Chunk(page.source, (page.source,), DECKS[page.deck][1] + "\n" + page.clean, page.clean)
            for page in material
        ],
        "fixed-180-30": fixed_windows(material, tokenizer),
        "slide-pair": pairs,
        "child-parent": [chunk for page in material for chunk in child_chunks(page, tokenizer)],
        "slide-repaired": [repaired(page) for page in material],
    }


class BM25:
    def __init__(self, texts):
        self.postings = defaultdict(list)
        lengths = []
        for doc, text in enumerate(texts):
            counts = Counter(terms(text))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((doc, count))
        self.n = len(lengths)
        self.norm = 1.2 * (0.25 + 0.75 * np.asarray(lengths) / np.mean(lengths))

    def rank(self, query):
        scores = np.zeros(self.n)
        for term in sorted(set(terms(query))):
            postings = self.postings.get(term)
            if not postings:
                continue
            docs, counts = np.asarray(postings).T
            idf = np.log1p((self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            scores[docs] += idf * counts * 2.2 / (counts + self.norm[docs])
        return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]


def rrf(dense, sparse, constant=60, depth=20):
    scores = defaultdict(float)
    dense_positions = {i: r for r, i in enumerate(dense[:depth], 1)}
    for rank_list in (dense[:depth], sparse[:depth]):
        for position, i in enumerate(rank_list, 1):
            scores[i] += 1.0 / (constant + position)
    return sorted(scores, key=lambda i: (-scores[i], dense_positions.get(i, depth + 1), i))


def records():
    import csv

    with (ROOT / "questions.tsv").open(encoding="utf-8", newline="") as stream:
        base = list(csv.DictReader(stream, delimiter="\t"))
    tests = []
    for row in base:
        groups = [set(group.split(",")) for group in row["required_page_groups"].split("+")]
        for label, field in (("clean", "question"), ("synthetic", "synthetic_transcript")):
            if row[field]:
                tests.append({
                    "id": row["id"], "stratum": row["stratum"], "input": label,
                    "text": row[field], "groups": groups,
                })
    return tests


def distinct_contexts(indices, chunks, layout):
    if layout == "child-parent":
        seen = set()
        unique = []
        for i in indices:
            if chunks[i].pages not in seen:
                seen.add(chunks[i].pages)
                unique.append(i)
        return unique
    return indices


def score_retrieval(chunks, indices, question, context_lengths):
    metrics, found = {}, set()
    ranked = indices[:10]
    first_relevant = None
    token_count = 0
    for k in range(1, 11):
        if k <= len(ranked):
            found.update(chunks[ranked[k - 1]].pages)
            token_count += context_lengths[ranked[k - 1]]
        covered = sum(bool(group & found) for group in question["groups"])
        if covered and first_relevant is None:
            first_relevant = k
        if k in (1, 2, 3, 5, 10):
            metrics[f"hit@{k}"] = int(covered > 0)
            metrics[f"complete@{k}"] = int(covered == len(question["groups"]))
            metrics[f"group_recall@{k}"] = covered / len(question["groups"])
            metrics[f"context_wp@{k}"] = token_count
    metrics["mrr@10"] = 1.0 / first_relevant if first_relevant else 0.0
    found, spent = set(), 0
    for i in ranked:
        cost = context_lengths[i]
        if cost + spent <= 600:
            found.update(chunks[i].pages)
            spent += cost
    metrics["complete@600wp"] = int(all(group & found for group in question["groups"]))
    metrics["context_wp@600wp"] = spent
    return metrics, [chunks[i].id for i in ranked], [list(chunks[i].pages) for i in ranked]


def summarize(rows):
    buckets = defaultdict(list)
    for row in rows:
        name, variant = row["config"], row["input"]
        buckets[name, variant, "all"].append(row)
        buckets[name, variant, row["stratum"]].append(row)
        if len(row["gold_groups"]) > 1:
            buckets[name, variant, "multiple_groups"].append(row)
    summary = []
    for (config, variant, stratum), group in sorted(buckets.items()):
        metrics = {}
        for metric in group[0]["metrics"]:
            values = [row["metrics"][metric] for row in group]
            if metric.startswith("context_wp"):
                metrics[metric + "_p50"] = float(np.median(values))
                metrics[metric + "_p95"] = float(np.percentile(values, 95))
            else:
                metrics[metric] = float(np.mean(values))
                if metric.startswith("complete@"):
                    metrics[metric + "_count"] = int(sum(values))
        summary.append({"config": config, "input": variant, "stratum": stratum, "n": len(group), **metrics})
    return summary
