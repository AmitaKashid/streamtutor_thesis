# Worked examples and written visuals

## The problem

A valid-looking diagram does not make an answer correct. In a reported answer,
the computed tree predicted **Ill** for medium fever and cough, while the model's
next paragraph said all medium-fever cases were healthy. In another answer,
the model produced an unrelated 16-row decision-tree program for a confusion
matrix and then asked about increasing recall after stating that no positive
cases were missed. Both the explanation and the practice question matter.

The solution is deliberately bounded. In written turns, the model can provide
small hypothetical input data, but the application computes the illustration
and a short walkthrough from that data. For a recognized short introductory
Socratic request using the default teaching instructions, the application also
generates a practice question from another computed path. Unverified model text
after that worked example is withheld with a visible notice. A brief regular
expression can flag certain explicit contradictions in earlier prose; it does
not verify that prose in general. Complex, ambiguous or detailed requests,
other teaching styles and custom instructions retain subsequent model text,
preceded by an explicit warning that it is not checked against the example.
Thus those answers can still contain contradictions and need review.

## Trees

For a small hypothetical categorical example the model may emit a `tutor-tree`
JSON block containing a title, target, features and individual example rows.
The model does not choose the edges, counts or leaf predictions. Both the
server and browser validate the data and independently compute information
gain, breaking ties by declared feature order. A tie in the leading classes at
a leaf produces no prediction. Tests compare both implementations over many
datasets, including the reported example. The diagram, the generated example
walkthrough, practice question, and textual conversation-history alternative
are based on the same validated rows.

Bounds are 4–12 rows, up to 3 categorical features, and at most 7 nodes;
unsupported, malformed or uninformative trees are not displayed as verified.
Regression, continuous thresholds, missing values, pruning, weighted data and
unseen categories are outside this renderer. The model-generated rows may be
implausible, and a learned rule from a tiny hypothetical set is not a factual
claim about real patients, weather or course data. The renderer does not derive
an exact source tree from a slide. A source-specific request will not silently
substitute this hypothetical tree as course evidence.

A model sometimes emits a second Mermaid tree. The browser suppresses it only
if its full structure, branch labels and predictions match a validated tree
already displayed. Other branching trees in nearby tree context remain
unverified and are omitted with a visible reason. This matching is conservative
and cannot prove that arbitrary graphs or explanations are factually correct.

## Confusion matrices

The written prompt asks for a table when a matrix communicates the concept.
For the reported matrix-only request the shared pipeline removes an irrelevant
`tutor-tree` block and retains the actual matrix. A supported `tutor-matrix`
block produces a labeled table using its four nonnegative integer counts.
A standard Markdown 2×2 matrix is also recognized when its axes and cells are
unambiguous; its original values are retained, and a Socratic question can be
generated from the actual/predicted axes. Reversed axes, ambiguous or
non-binary tables are not silently reinterpreted. A malformed visual is
reported, not treated as delivered. For example, with actual classes as rows
and predictions as columns, an actual negative predicted positive is FP. This
axis convention is explicit; other valid conventions must label their axes.

## Streaming, delivery and limits

No additional model request is made. Ordinary answer text streams as it arrives;
only a potential visual block or candidate table is held until complete. If a
model starts with a visual/table, its visible output may wait for that block.
The model may continue generating text even after the application's bounded
filter stops displaying the continuation. The changed prompt can affect prefill,
and neither end-to-end TTFT nor visual quality is guaranteed without measuring
the actual deployed models and browser. Diagrams remain written-only; the
speech path filters visual programs. The tutor's normal launcher is unchanged.

Browser delivery acknowledgements distinguish an interrupted answer from a
visual that failed to render. For text-mode turns, conversation memory records
the browser-confirmed text and replaces hidden visual programs with an honest
textual projection: computed paths for a supported tree, a general placeholder
otherwise. The text judge receives a similarly marked projection only after a
successful delivery acknowledgement. It is not a screenshot and the text judge
cannot assess aesthetics or visual correctness.

## Testing deployed models

The suite covers the reported tree/matrix cases, streaming boundaries,
question suppression, custom instructions, delivery, unsupported visuals,
backend/browser tree parity and five configured provider routes across four
teaching styles using stubs. It does **not** establish that the real model
endpoints obey the requested schema or that real student outcomes improved.

To collect an opt-in sample, start the normal tutor and leave sessions idle:

```bat
.venv\Scripts\python.exe scripts\check_visual_models.py --output visual-model-check.jsonl
```

This sends six synthetic cases to each of five configured reachable endpoints
for the default Socratic style, with thinking disabled and a 120-second limit
per case. Skipped endpoints and errors are recorded. It creates a new file and
does not overwrite one. `--models`, `--cases`, and `--styles` can restrict or
expand the sample; all four styles multiply the number of requests. The source
case uses a fixed synthetic snippet, not live retrieval. The records contain raw
and processed answers, client-observed first model text and first processed text,
not browser TTFT. Human review is required for mathematical correctness,
answer completeness, consistency, source fidelity, diagram usefulness,
renderability and question quality. Inspect representative answers in the real
browser and measure live model and browser latency before claiming improvement.

The [Institute of Education Sciences guidance on representations](https://ies.ed.gov/ncee/wwc/Docs/PracticeGuide/WWC2021006-Math-PG.pdf)
supports selecting and explicitly connecting useful representations; its
evidence concerns the studied mathematics populations and does not establish
the effectiveness of this particular interface. The
[scikit-learn confusion matrix documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
uses actual rows and predicted columns, which is the explicit convention for
the supported generated binary matrix here.
