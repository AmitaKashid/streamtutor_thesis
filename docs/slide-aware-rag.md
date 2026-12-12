# Slide-aware RAG: design, evaluation and operations

This document records the retrieval design for the eight Data Mining PDFs supplied for StreamTutor. It reports source-page retrieval results, not measured learning outcomes, generated-answer correctness, speech latency, or universal performance. The source PDFs and their physical page numbers are authoritative.

## Corpus audit

| Course PDF in `data/pdfs/` | PDF pages | Observations |
| --- | ---: | --- |
| `1_Classification_Unit_DTs.pdf` | 35 | Incremental slide builds, decision-tree images, a patient-response table, and split formulas. |
| `1_Classification_Unit_Underpinnings.pdf` | 21 | Classification concepts and staged slides. |
| `1_Classification_Unit_NB.pdf` | 23 | Bayes formulas and categorical-count tables; source layout matters. |
| `2_Clustering_withSilhouetteSlide_removed.pdf` | 98 | Clustering deck; printed slide 56/71 is deliberately absent. |
| `2_Clustering_Silhouette.pdf` | 3 | Separate replacement for the missing silhouette slide; PDF page 2 contains its definition. |
| `DataEng_3_FeatureSelection_HANDOUT.pdf` | 47 | Staged material and tables. |
| `Evaluation_Unit_1_Basics.pdf` | 45 | Confusion matrices and evaluation formulas. |
| `Evaluation_Unit_2_Bestmodel.pdf` | 50 | Model comparison and critical-value tables. |
| **Total** | **322** | The eight uploaded PDFs had exactly the same SHA-256 values as the repository PDFs. |

Text extraction can put columns out of order or lose graph labels, mathematical relationships and special glyphs. In particular, a page hit does not demonstrate that the text sent to the model contains all the page's visual evidence. `slide_layouts_v1.jsonl.gz` records extracted text spans with coordinates, font and source hash, image bounds and vector-graphic counts. It does **not** reconstruct figures or certify the reading order. The original, unchanged PDF retains the actual symbols, tables and drawings. The UI links each retrieved result to its physical PDF page and also links earlier builds collapsed into that result.

Eight page-level visual descriptions were individually checked against rendered pages and are stored in `experiments/slide_rag/verified_evidence.json`. They cover decision-tree figures (DT PDF pages 4, 5 and 17), the Naive Bayes categorical table (NB page 12), silhouette formulas (Silhouette page 2), confusion matrices (Evaluation Basics pages 37 and 38) and a confidence table (Best Model page 31). A pre-existing reviewed table for DT page 6 is also retained. These few reviews are **not** a review of every formula, table, symbol or diagram. Other pages can still lack important facts in text-only RAG. The archived span geometry is not a substitute for that review or a vision-capable pipeline.

One example of why source fidelity matters: Evaluation Basics page 37 prints F-measure as 0.62 while the printed expression `2 × 1 × 0.5 / (1 + 0.5)` evaluates to approximately 0.667. The verified note preserves the printed value and flags the discrepancy rather than silently presenting either as an unqualified fact.

## Selected retrieval pipeline

1. A page is the primary evidence unit. A slide build is merged with the final consecutive page only when the printed slide identifier matches and the final text contains at least 95% of the earlier normalized word multiset. The original pages and their links are retained: this text check **does not** prove the pictures on the builds are identical. Navigation/cover pages are omitted from this search index, not deleted. The resulting index has 182 units; 93 physical overlay pages and 47 navigation or empty canonical pages were not indexed separately. The exact mapping is in `slide_aware_manifest_v1.json`.
2. A layout-preserving Poppler text extraction is indexed. Eight checked descriptions replace the ambiguous page text for **indexing**, and the checked note plus extracted source text can be included in the answer context. These reviews were chosen during development and may overfit the development questions.
3. Dense retrieval uses normalized BGE-small-en-v1.5 embeddings, exact inner products, and the model-author's query instruction. The corpus stores FP32 vectors; the model revision is pinned in the manifest. In parallel, a local BM25 index finds exact course terms and identifiers. Reciprocal-rank fusion combines up to 20 results from each ranker with constant 10; its score is a rank signal, **not** a confidence probability. There is no separate vector database, GPU dependency, or additional runtime model for retrieval.
4. The default is three results, adjustable in the existing UI. Context is capped at 6,000 characters; the source panel explicitly identifies a retrieved result when that cap prevented its text being sent to the model. Checked notes are added only after the selected raw contexts have been reserved. A small context reduces prompt work but can omit useful evidence. A short context note alerts the generator that PDF extraction can lose layout, formulas and diagrams; it does not guarantee that the generator will obey that instruction. The system has no calibrated out-of-scope threshold.
5. The retriever validates PDF hashes, normalized-newline corpus hash, vector file hash, vector shape and document-ID order before loading. A changed or missing source causes a clear error instead of pairing stale evidence with a changed PDF. The old dense configuration is retained at `configs/retrieval_legacy.yaml` for deliberate rollback.

The individual overlay mappings, source hashes and checked-page list are in `data/kb/slide_aware_manifest_v1.json`. The NPZ contains ordinary float32 and Unicode arrays, loaded without pickle. The existing original index and slide extraction were not overwritten.

## Experiments

The development set contains **56 assistant-authored written questions** and **25 synthetic recognition-error variants**. Required page groups were labeled by one annotator; multiple questions can concern the same slides. This is a convenience development set, not a representative or human-validated test set. **Complete@k** counts questions for which the retrieved k results collectively contain at least one labeled page from every required group. **MRR@10** measures how early the first labeled page appears; neither metric proves that an answer is correct or that all needed facts were extracted. The current system was measured using its checked-in 322-page index, unprefixed BGE-small query, and dense retrieval; alternatives used the same questions.

| Configuration | Complete@2 | Complete@3 | Complete@5 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| Current 322-page dense index | 32/56 | 41/56 | 48/56 | 0.703 |
| Repaired slides, BM25 | 42/56 | 46/56 | 49/56 | 0.823 |
| Repaired slides, BGE-small dense | 44/56 | 46/56 | 50/56 | 0.818 |
| **Repaired slides, BGE-small + BM25, RRF-10** | **44/56** | **49/56** | **52/56** | **0.858** |
| Repaired slides, BGE-base dense | 45/56 | 49/56 | 50/56 | 0.831 |

On the 25 synthetic variants the current system obtained 17/25 at k=2 and 18/25 at k=3; the chosen hybrid obtained 21/25 at both k=2 and k=3. On nine written table questions it covered the labeled page groups for 9/9 at k=2; on nine multi-group questions it covered all labeled groups for only 4/9 at k=3. The latter is a substantial remaining weakness.

The paired development difference in Complete@3 was +8/56 (+14.3 percentage points), with 10 wins, 2 losses and 44 ties. A 10,000-resample paired bootstrap over question IDs gave a descriptive interval of +3.6 to +26.8 percentage points. This interval reflects this convenience set, not population-level uncertainty: questions and their page labels are related and were not independently human-annotated.

The candidate was then checked on 40 separate, previously authored questions from the existing judge dataset that have relevant source-page anchors. The judge dataset was designed for another evaluation; its labels are provisional, and its anchors are not necessarily exhaustive. No judge data, labels or splits were changed. For the current index versus the fixed candidate, respectively, Hit@2 was 20/40 versus 23/40, Hit@3 was 24/40 versus 25/40, Hit@5 was 28/40 versus 27/40, and MRR@10 was 0.503 versus 0.566. This is a **secondary diagnostic**, not independent human-validated evidence of a general improvement. The Hit@5 decrease is included rather than hidden.

The comparisons also included raw and cleaned pages, text-overlap-deduplicated pages, fixed 180-WordPiece windows with 30 overlap, adjacent slide pairs, child/parent passages, BGE-base, and E5-small. For written development questions at k=2, fixed windows scored 38/56, child/parent passages 40/56, paired slides 42/56, and uncorrected filtered slides 41/56. The selected configuration is a tradeoff: BGE-base dense scored one more question at k=2, while BGE-small hybrid had better MRR, stronger table coverage and lower measured encoding latency. It is the selected candidate **among the tested options**, not a claim that it is the best possible retrieval system.

On the shared Linux CPU evaluation environment, warm single-query encoding across 81 inputs with four Torch threads had p50/p95 of 18.9/25.0 ms for BGE-small and 49.4/62.2 ms for BGE-base. A separate actual `RagRetriever.retrieve` plus `format_context` run measured 19.3/23.4 ms and exactly reproduced all 81 experiment rankings. In four cases the context cap omitted a retrieved slide; the labeled evidence still present in the sent context covered 49/56 written and 21/25 synthetic cases at k=3. These are **not** measurements on the user's Windows laptop and exclude LLM and TTS time. Startup, download, OS contention and cold-cache latency are separate.

All per-question results, the full parameter sweep, page mapping, runtime measurements and secondary diagnostic are in `experiments/slide_rag/measurements/`; the larger JSON files are gzip-compressed. For example:

```python
import gzip, json
with gzip.open('experiments/slide_rag/measurements/summary.json.gz', 'rt', encoding='utf-8') as f:
    rows = json.load(f)
```

## Reproduction

The complete comparison requires Python, the project's NumPy and sentence-transformers dependencies, `tokenizers`, PyTorch and Poppler's `pdftotext` executable. It downloads three pinned model revisions on the first run; the tutor itself needs only BGE-small and does not run these experiments at startup. Run from the repository root:

```bat
.venv\Scripts\python.exe experiments\slide_rag\run_experiments.py
.venv\Scripts\python.exe experiments\slide_rag\validate_secondary.py
```

Use `--offline` only when all pinned models are already cached. Outputs go to `experiments/slide_rag/local-results/` by default, which Git ignores. The measured values may vary with hardware, package versions, Poppler version and load. The stored recorded run used PyTorch 2.7.1 CPU, four threads and the specified model revisions. `runtime-verification.json` documents the separately exercised production path.

The checked-in assets are ready for normal startup. To deliberately regenerate them from a completed experiment run:

```bat
.venv\Scripts\python.exe scripts\prepare_slide_rag_assets.py --layout experiments\slide_rag\local-results\slide-repaired.jsonl --vectors experiments\slide_rag\local-results\selected-doc-vecs.npy --corpus-report experiments\slide_rag\local-results\corpus.json
```

Regeneration validates source PDF checksums, the ordered input-text and vector-file checksums, vector dimensions and normalization. Use the `.npy` and its matching `.json` metadata from the same run; do not combine vectors with an unrelated layout. `python -m rag.build_slide_layouts` rebuilds the coordinate archive from the PDFs. The current experiment and checked descriptions are specific to these eight PDFs. Adding or changing decks requires a new ingestion, source review, index and evaluation; dropping a file into the folder will not silently make it searchable. The explicit `configs/retrieval_legacy.yaml` preserves the old dense path; switching to it is a manual operational rollback, not automatic fallback after an integrity failure. For example, in a **Command Prompt** used to launch StreamTutor, set `STREAMTUTOR_RAG_CONFIG=configs/retrieval_legacy.yaml` before starting. Closing that Command Prompt clears this temporary choice.

## Before making thesis claims

Prepare a new held-out question set with independent human page-level annotations, multiple valid evidence sources, actual student speech/ASR, diagrams, tables, equations and unanswerable questions. Group related paraphrases and conversations into the same split. Check evidence content, not only page IDs, and measure generated-answer correctness and faithfulness with independent review. Benchmark cold and warm end-to-end question-to-audible-answer latency on the actual laptop and cluster, and record failures, context truncation, query/embedding versions and confidence intervals. Consider a separately evaluated vision-capable retriever for pages whose graphs or formulas cannot be safely represented by the native PDF text layer.

## References

- Cormack, Clarke and Büttcher, [Reciprocal Rank Fusion outperforms Condorcet and Individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf).
- Thakur et al., [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html).
- Faysse et al., [ColPali: Efficient Document Retrieval with Vision Language Models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/99e9e141aafc314f76b0ca3dd66898b3-Abstract-Conference.html).
- [PyMuPDF: text extraction and tables](https://pymupdf.readthedocs.io/en/latest/recipes-text.html).
- [BGE-small-en-v1.5 model card](https://huggingface.co/BAAI/bge-small-en-v1.5) and [E5-small-v2 model card](https://huggingface.co/intfloat/e5-small-v2).
