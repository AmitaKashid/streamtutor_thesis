# Data-backed tutor visuals

## Why this change

A diagram can be syntactically valid and still teach an incorrect rule. In the reported conversation, the model assigned the values `better` and `no effect` to `I30`; the reviewed patient table instead places `yes`/`no` under `I30` and those other values under `I22`. It also presented inconsistent class counts and branch descriptions. The old diagram parser could not detect those mistakes. Factuality is a system-wide problem: a prettier renderer cannot verify the surrounding LLM answer.

## Illustrated classification trees

For small **hypothetical** categorical examples, the written prompt may request a `tutor-tree` block. It contains a title, target label, feature names, and individual example rows. The model supplies **no** edges, class counts, or leaf predictions. The browser validates the bounded JSON and computes a tree locally:

1. Count the labels in the current group.
2. Select the remaining categorical feature with the greatest positive information gain, breaking equal-gain ties in feature order.
3. Partition by its observed values, and repeat until pure, no useful split remains, or the feature/depth bound is reached.
4. Label each terminal prediction with its most frequent class and supporting fraction. If the largest classes tie, show no prediction.

The output is a tiny teaching example, not a reconstruction of a trained model. Feature and target values are categorical strings; continuous thresholds, missing values, pruning, weighted data, regression and unseen categories are not supported. The renderer refuses incomplete, oversized, uninformative or unsupported trees instead of guessing. It shows a title, branches, counts, an accessible text alternative and a table of the example rows. Counts and paths are calculated from those rows, but the model may have invented implausible rows or made contradictory claims elsewhere in the answer. A human must still review whether the example and explanation are sensible. `origin: hypothetical` is a presentation label, not evidence that the underlying data are true.

An answer mentioning a tree and using a free-form branching Mermaid graph is conservatively omitted because its source data cannot be checked by this renderer. The same applies to a branching graph with a short coded attribute like `I30`: in the absence of source-bound verification, the code alone does not establish a label or branch value. These pattern checks are intentionally limited and may omit a valid example or miss a disguised one. Other Mermaid process flows and supported charts and tables remain available. A rejected visual is reported in the delivery acknowledgement; the surrounding answer is retained. The renderer cannot verify claims in prose, chart values, a biological classification, or whether any generated visual aligns with the full conversation or retrieved slide. It cannot draw an exact course tree from raw slides; the user should inspect the original source for that task. Do not silently substitute hypothetical data for a requested source diagram.

Visuals remain restricted to written turns. A shared speech filter removes the new fence from spoken output across stream boundaries. Validation and drawing occur in the browser after the answer starts streaming, with no second model request. The written prompt has changed and may affect prefill time. There is no live latency measurement in this repository update.

## Evaluation and limits

The automated regression tests cover examples, derived counts, split selection, ties, unsafe/malformed data, abbreviated slide codes, omitted visual acknowledgements, streaming and all four teaching-style prompts. A protocol-stub test exercises the legacy Llama route and the four configured thinking-model routes through the shared pipeline. These are **not** tests of the live models, the complete retrieval pipeline, semantic correctness or a real browser.

To collect an opt-in sample from all currently reachable model tunnels, start StreamTutor normally, leave it idle, then run:

```bat
.venv\Scripts\python.exe scripts\check_visual_models.py --output visual-model-check.jsonl
```

This sends three fixed synthetic questions per reachable endpoint with thinking disabled, using the same two provider protocols as the application. It skips unavailable tunnels, does not start or stop services, limits each child request to 120 seconds, and refuses to overwrite an existing output file. The source case uses a fixed synthetic snippet rather than live RAG. Client-observed first-answer time includes network and server waits and is not the same metric as UI TTFT. Inspect each stored answer in the app as well as the file, and manually assess relevance, source fidelity, example/prose/visual agreement, arithmetic, and actual renderability. Fence presence alone is not a quality score. A successful software test is not a guarantee of correct or useful model output. Capture separate real-user latency and human usefulness/accuracy evaluations before claiming an improvement.

Design references: [Institute of Education Sciences, mathematical representations](https://ies.ed.gov/ncee/rel/math-support-grades-3-6/intro); [scikit-learn decision-tree documentation](https://scikit-learn.org/stable/modules/tree.html). These support using useful visual representations and explaining learned splits; neither establishes that a particular generated example is factually correct or that this interface improves learning.
