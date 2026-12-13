# Diagrams in written tutor answers

When Read aloud is off, the selected LLM chooses whether to include a visual while generating its answer. The application does not run a separate visual-classification model. The written prompt asks it to choose at most one visual if this makes a relationship, comparison, or process clearer, honor a request for no visual, and omit it when necessary data is unavailable. An explicit request for a visual is honored when feasible. The explanation should still make sense without the visual. These are instructions, not a deterministic policy: a model may still omit a useful visual, choose a poor one, or produce incorrect text or data.

## Selection guidance

| Learning need | Preferred visual | Example |
| --- | --- | --- |
| Sequence, dependency or decision path | Flowchart or branching tree | A decision tree or Naive Bayes prediction steps |
| Matrix or compact comparison | Markdown table | Confusion matrix, with actual and predicted axes identified |
| Relationship between two numeric variables | Scatter plot | Pairs of study hours and exam scores for a hypothetical correlation example |
| Comparison across categories | Bar chart | Clearly labeled class scores with their meaning explained |
| Simple fact, insufficient values, or student says not to draw | Prose | A short definition with no numeric example |

These are task-based heuristics, not a guarantee of learning improvement or a fixed topic-to-chart mapping. A flowchart should show the meaningful decisions or transformations, not just repeat headings. A scatter plot must plot paired values, without joining points or claiming causation. Bar charts use a zero baseline, including for negative values. Numeric plots use values from the explanation or the student's supplied numbers; made-up examples must be identified as hypothetical. Probability examples should distinguish priors, likelihoods, unnormalized scores and posteriors. For Naive Bayes, a class comparison normally includes class priors; products of feature likelihoods alone are not posterior probabilities.

The selection and layout are informed by the [What Works Clearinghouse practice guide](https://ies.ed.gov/ncee/wwc/Docs/PracticeGuide/20072004.pdf), which recommends relevant graphics with nearby verbal explanations, and by the [NIST scatter-plot guide](https://www.itl.nist.gov/div898/handbook/eda/section3/scatterp.htm), which discusses relationships, outliers, and why association does not establish causality. [scikit-learn's Naive Bayes formulation](https://scikit-learn.org/stable/modules/naive_bayes.html) shows the role of the class prior. The engineering rules above are our application of this guidance and have not yet been validated through a user study.

The frontend renders supported completed Mermaid code fences as accessible SVG using React text nodes. The application does not inject model-provided HTML or execute diagram scripts, load remote resources, or depend on a hosted diagram service. A diagram has a text description, a keyboard-focusable scrolling region, and a “Diagram as text” expansion. Its current renderer intentionally supports only a bounded subset: a single connected top-to-bottom (`flowchart TD`/`TB`) acyclic graph, up to 10 nodes and 12 edges, at most four nodes per level, with simple rectangular, rounded, or decision nodes. Edges should use one `-->` per line and may have `|label|` branches. Node labels can be quoted or plain text. Styles, links, clicks, subgraphs, complex Mermaid syntax, crossing edges, and diagrams exceeding the bounds are rejected rather than being rendered incorrectly.

A question-shaped box that branches is displayed as a decision node. Branches with duplicate labels are rejected; a question or decision with some labeled and some unlabeled branches is also rejected. These checks cover only structural ambiguity. They do not prove that the branch labels are exhaustive, that the diagram is factually plausible, or that its paths agree with surrounding prose and questions. The written prompt asks the model to explain the displayed branches and keep a follow-up in the same example, but a human or an evaluated verifier must still check semantic consistency.

A narrow quality check also omits a diagram if an unlabeled question has only one edge to an identically named terminal outcome, or if the model copies the exact three-node syntax template. It does not silently delete or rewrite nodes: the explanation and optional source view remain available. Distinct paths may legitimately end at identically named outcomes and are retained. The renderer colors decision nodes and end points differently and provides an expandable list of up to twelve complete paths derived from the same nodes and edges; if there are more, it shows individual connections instead. These checks do not determine whether an example is useful or true, whether its assumptions are sensible, or whether the answer's arithmetic is correct. The prompt asks the model to reconcile parent and child class counts and percentages, but this is not a numerical verifier.

## Tables

The written-answer renderer accepts compact pipe-delimited Markdown tables with a header and delimiter row, optional alignment markers, and inline emphasis, code and mathematics. Escaped pipes and pipes within balanced code or math remain in their cell. A partial streamed row is not placed into the table until complete. Extra cells are not silently dropped; unsupported or malformed syntax remains available as escaped text. Wide tables scroll horizontally and use HTML column headers. A recognizable two-by-two binary confusion matrix also uses row headers; when explicit TP/FP/FN/TN labels contradict the axes and their positive/negative labels, a warning appears. This narrow check does not validate numeric counts, unlabeled matrices, the surrounding explanation, multiclass tables, or all possible axis conventions. The application never silently changes model-generated values. Axis conventions vary, so students should read the stated labels rather than rely on position alone.

This is a supported subset of [GitHub-flavored Markdown tables](https://github.github.com/gfm/#tables-extension-). The header associations follow the [W3C table accessibility guidance](https://www.w3.org/WAI/tutorials/tables/). The binary-cell check follows the actual-versus-predicted meaning in [scikit-learn's confusion-matrix documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html); other conventions can swap the axes.

Diagrams are displayed at their intrinsic size instead of being enlarged to fill the answer. Unlabeled two- and three-step chains use a compact horizontal layout; branching trees and labeled edges stay vertical. Wide diagrams scroll horizontally, preserving text size on narrow displays. The written prompt requests specific labels and explicit assumptions for hypothetical examples. These instructions encourage useful diagrams but cannot verify their educational value or factual correctness.

The renderer also accepts a bounded `tutor-chart` JSON block for `scatter` or `bar` charts with `title`, `x`, `y`, and `data` fields. Scatter data consists of 2–10 numeric pairs; bars consist of 2–8 distinct category/value pairs. Titles are limited to 64 characters, axis labels to 24 and category labels to 18. Numbers must be finite and at most one billion in magnitude. The renderer rejects scales that it cannot label distinctly and accurately within its bounds. It plots the provided values without fitting a trend, inventing numbers, or computing a correlation. Chart values and an accessible description are provided as text. Unknown code, HTML and chart-library configuration are not executed. The application does not verify that model-generated chart values agree with the prose or course material; they remain subject to review.

For example:

````text
```mermaid
flowchart TD
A{"Is it raining?"} -->|Yes| B["Take an umbrella"]
A -->|No| C["Leave the umbrella"]
```
````

For example, the following chart data should be accompanied by prose that states these are hypothetical observations:

````text
```tutor-chart
{"type":"scatter","title":"Study time and score","x":"Hours","y":"Score","data":[[1,50],[2,60],[3,70]]}
```
````

While a response is still arriving, the interface waits for the closing fence. If the diagram is incomplete, invalid, or unsupported when generation finishes, the prose remains available and an optional escaped source view is provided. A diagram is shown only when the message was generated in text mode **and** Read aloud is currently off. Turning Read aloud on hides earlier diagrams; turning it off restores diagrams from written turns. A spoken turn never gains a diagram just because the switch changes later.

The model streams prose through the existing response path; rendering the diagram does not make a second model request or hold the earlier text for the diagram. Actual time to first token depends on the selected model, prompt, server and network; it must be measured on the target system. Compare several matched questions and the same model and settings using the existing LLM TTFT metric, including both warm and cold runs. No latency improvement is implied by a shorter instruction alone.

The browser reports a written turn as fully delivered only when every diagram in it was visible and successfully rendered. Hidden, malformed, or incomplete diagrams are reported as not fully delivered to the existing evaluation coordinator; ordinary text turns retain their existing acknowledgement behavior. Conversation history may still contain the original generated Mermaid source for a written turn.

In spoken mode, the prompt discourages tables and forbids diagrams. A streaming filter also removes fenced `mermaid` and `tutor-chart` blocks before text reaches TTS, captions, and conversation history, even when the fence arrives across token boundaries. An unclosed diagram is suppressed through the end of that spoken answer. This safeguard recognizes these two fenced formats; it is not a general detector for all possible ASCII art, ordinary Markdown tables, other diagram languages, or model errors.

## Checks

From the frontend directory, run `node --test tests/*.test.mjs tests/*.test.cjs` and `npm run build`. From the project root, run:

```text
python -m unittest discover -s tests/thinking_models -p "test_diagram*.py" -q
python -m unittest discover -s tests/thinking_models -p "test_spoken_diagram_filter.py" -q
```

The tests exercise the supported layouts, numeric positions and zero baseline, malformed and malicious input, incomplete streaming fences, both output modes, and splitting fences at arbitrary token boundaries. They do not measure whether a particular model decides to produce a visual, whether it is pedagogically useful, whether plotted values match its prose, or whether the underlying claims are true. Those require live model testing and human review.

## Optional model pilot

With a compatible llama-server endpoint already running and the tutor idle, the following performs 28 real generation requests: fourteen fixed synthetic questions, each with the earlier flowchart-only output instruction and with the current output instruction, in randomized order. It does not use live retrieval, TTS, or a judge, and it does not overwrite the output file. The paired prompts share the current common policy and differ only in their output-format section, so the baseline is not an exact reproduction of an older release. Thinking is disabled and server prompt caching is requested off. First-answer timing is client-observed and includes network and server waits. Do not compare it directly with UI TTFT without checking their timing boundaries.

```bat
.venv\Scripts\python.exe scripts\evaluate_visual_selection.py --url http://127.0.0.1:8008 --output visual-selection-pilot.jsonl
```

Each JSONL row includes the question, condition, model ID, answer, detected visual fences, completion status, timing, and a review cue. A detected fence is not proof of valid rendering or useful content. For each completed answer, inspect whether the chosen visual was appropriate, its labels and values agree with the prose, assumptions and sources are honest, the graphic renders, and any request to omit it was respected. Report counts over reviewed answers and separately report incomplete requests; do not score unreviewed output as correct. This small development set can reveal regressions but is not a representative benchmark or evidence of improved learning. Repeat on a held-out, human-labeled set and compare matched latency runs before drawing performance conclusions.
