# Slide RAG: evidence, reliability and evaluation

## Scope and design

The existing BGE-small revision, slide-level index, BM25, reciprocal-rank fusion, PDF checksums, and session `top_k` remain in use. This update changes what is selected and packed, not the underlying PDF index. PDF pages and source links are preserved; rank-fusion scores are **relative ranks, not probabilities**. Scores from separately retrieved comparison parts are not directly comparable.

For explicit, unambiguous two-part comparisons with `top_k >= 2`, a conservative parser retrieves each side and then fills remaining slots from the original question. Ambiguous, quoted, multi-part or long inputs use the original query. For a short introductory question, one lower-ranked slot can be used for a source-linked, visually reviewed diagram in the same PDF, if it is in the existing fused candidate pool and shares a topic term. These heuristics do not prove relevance. They should be checked on instructor-reviewed questions before wider use.

Hybrid context packing gives complete source-bound reviewed annotations priority, retains multiple source headers where the budget permits, and shares the remaining character budget across extracted texts. It marks truncated extraction, never truncates an annotation into a misleading fragment, and does not invent a missing table cell. The reviewed patient table is included when the question calls for table or data details, not for every general definition. The source panel distinguishes a retrieved page omitted by the budget and clears stale sources at a new turn.

`data/kb/reviewed_formula_annotations_v1.json` contains manually inspected transcriptions of the Bayes fractions on Naive Bayes physical PDF pages 6 and 9 and the gain-ratio equations on decision-tree page 30. It also labels two clarifications separately from the slides: conditional independence does not mean features are equally predictive, and the vertebrate diagram is a simplification (some mammals lay eggs). The annotation file has a normalized-newline SHA-256 in `configs/retrieval.yaml`; each annotation is tied to the source PDF hash and physical page. Modified/missing data fail validation instead of silently being trusted. The remaining pages are not individually reviewed, and PDF layout, equations, tables, and figures can still extract badly. New source documents require renewed review and a rebuilt, matching index.

A deliberately narrow experimental low-support guard is enabled via `cautious_low_support_gate` in `configs/retrieval.yaml`. It withholds slide context only when there are at least two distinct content words, maximum dense cosine is below 0.50 **and** lexical vocabulary coverage is at most 0.34. The user sees that no clear slide match was found; general answers are still permitted with a caveat. This is a fixed heuristic selected on a small development set, not calibrated confidence or a guarantee. Short questions and parsed comparison questions are deliberately not rejected by this guard. A valid course query can be missed, and most unrelated queries can still pass. Set it to `false` to disable withholding. Answers and sources must still be reviewed.

The prompt now instructs the model to preserve equation structure, distinguish transcriptions from clarifications, and avoid treating statistical dependence as causation. The Socratic instruction asks for an answerable, useful question. These are instructions, not a guarantee of correct generation or a replacement for checking generated answers. Existing custom teaching instructions, read-aloud/written formats, speech playback, and model selection remain intact.

## Exploratory measurements

Run from the project root (on Windows replace `python` with `.venv\\Scripts\\python.exe`):

```text
python scripts/evaluate_rag_reliability.py --output local-results/rag-reliability.json
```

`experiments/slide_rag/reliability_cases_v2.jsonl` has 34 assistant-authored exploratory cases with incomplete source anchors. The diagnostic set was visible during analysis: it is **not** an independent held-out set and none of these numbers is answer correctness. In the recorded run at `top_k=3`, source-group coverage in actual packed context was 9/12 before and 11/12 after for the development positives; comparisons improved from 1/3 to 3/3. For eight development questions labeled as outside the course, context was supplied for 8 before and 2 after. In the separate but non-blind diagnostic cases, positive coverage remained 8/8; unrelated questions still received context in 5/6 cases after the guard. On the prior provisional set, all required page anchors were present for 49/56 clean questions and 21/25 synthetic utterances, with no change in those per-question outcomes compared with the earlier index-ranking measurement. In the after measurement, anchors had to occur in the **sent context**; the before measurement counted retrieved pages, so the two are not identical metrics.

Recorded warm retrieval-and-packing timings and environment notes are in `experiments/slide_rag/measurements/reliability_v2_summary.json`. They are local Linux CPU measurements, not Windows end-to-end tutoring latency. Candidate runs used a pinned BGE-small revision with a warm model and four CPU threads. Re-run on the target machine and measure question submission, retrieval, model first token, and first audible speech independently. Use medians and p95 over repeated warm runs, and report cold starts separately.

## Human review for the thesis

Before claiming a quality improvement, reserve an instructor- or student-reviewed set not used for tuning. Include introductory and follow-up questions, multi-source comparisons, formulas, exact tables, ambiguous questions, and genuinely unrelated topics. Give reviewers the original PDF pages and show them anonymized variants in randomized order; use the same LLM, generation settings, context budget, and questions for baseline and candidate. Review each answer for:

| Field | 0 | 1 | 2 |
| --- | --- | --- | --- |
| `context_relevance` | no useful evidence | partly relevant or incomplete | sufficient, relevant evidence |
| `answer_correctness` | incorrect or materially misleading | partly correct/incomplete | correct for the question |
| `faithfulness` | important source claim unsupported or contradicted | mixed or uncertain support | all source-specific claims supported |
| `teaching_quality` | confusing or unsuitable | understandable but weak | clear, appropriately focused and useful |

Use `null` when a dimension is not applicable or cannot be judged. Reviewers should explicitly flag false refusals, incorrect formula structure, and invented slide details in their notes; adjudicate disagreements with an independent reviewer. Report denominators, per-question differences, inter-reviewer agreement, and uncertainty. A preliminary local summary accepts JSONL rows such as:

```json
{"question_id":"q01","variant":"A","reviewer_id":"reviewer-1","context_relevance":2,"answer_correctness":1,"faithfulness":null,"teaching_quality":1}
```

```text
python scripts/summarize_rag_human_review.py local-results/ratings.jsonl --output local-results/human-summary.json
```

The script reports only entered human ratings and counts unreviewed dimensions separately. It does not collect answers or student data, create labels, estimate statistical significance, or establish that a reviewer actually inspected the PDFs. Keep any conversation text and annotations private and follow the thesis data-handling rules. The existing LLM judge may supplement, but must not be presented as a substitute for independent human judgments.
