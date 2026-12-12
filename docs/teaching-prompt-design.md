# Teaching prompts and response formats

## Purpose and scope

Prompt set `pedagogy-v1.7.0` separates three concerns: shared grounding and
conversation guidance; the selected spoken or written answer format; and one
editable teaching method. The method is a set of instructions to the LLM, not
headings for it to recite. User edits replace only that method for the current
style. The shared policy, retrieved evidence, history, and output mode remain
separate. These instructions are not a security boundary: model compliance and
the accuracy of an answer require evaluation.

The Read aloud switch determines the format for the **next turn**, regardless
of whether the student types or speaks their question. A running turn retains
its original settings. Spoken answers use connected, conversational sentences
and expand abbreviations where possible. Written answers can use meaningful
headings, bold terms, and flat bullet or numbered lists. Simple answers need
not have headings or lists. The interface renders this limited Markdown subset;
tables, complex nesting and raw HTML are not supported. The final output-format
reminder applies even to a customized teaching method. A conflicting custom
instruction can still confuse an LLM; the interface does not guarantee obedience.

The answer display renders common TeX mathematics: for example,
`$\rightarrow$`, `\(x_1 \leq 3\)`, and display equations delimited
by `$$` or `\[...\]`. Common bare TeX symbol commands and common
math HTML entities are displayed as Unicode symbols. Inline and fenced code
remain literal, and prices are not treated as equations. Incomplete,
unsupported, or invalid expressions remain visible as source rather than being
silently deleted. KaTeX renders locally, with untrusted commands disabled and
limits on expression length and expansion. This changes presentation only:
the model's answer, judge input, and speech pipeline are not rewritten.

Per-style custom drafts are preserved in browser session storage. If a draft
was saved before this update, it remains the student's own instruction rather
than being silently replaced. Use **Reset this style** to adopt the new default.
The `answer_format` field in the effective configuration identifies the mode
sent to prompt composition; the full prompt hash is recorded by the existing
judge pipeline. Neither field proves what the model ultimately generated.

## Design and evidence

| Style | Instructional decision | Research basis and limit |
| --- | --- | --- |
| Socratic | Answer the request, then normally ask one answerable reasoning question. Give a worked explanation when requested or when stuck. | Graesser and Person observed that the quality of **student** questions, rather than their frequency, was correlated with achievement in their tutoring study. This does not establish that one tutor question per turn improves learning. [Graesser & Person (1994)](https://doi.org/10.3102/00028312031001104). |
| Inquiry | Provide a small setup, prediction or check, and support; distinguish hypothetical predictions from observed results. | A meta-analysis of 72 studies found positive average effects of guidance during inquiry. Its settings were not this AI tutor, so the finding motivates scaffolding, not an expected effect size here. [Lazonder & Harmsen (2016)](https://doi.org/10.3102/0034654315627366). |
| Adaptive | Adjust hints and detail only to evidence visible in the conversation; do not infer a mastery score or fabricate history. | In a series of algebra experiments, novices benefited from worked examples on subsequent structurally similar problems. This motivates modeling a step when needed, not a claim that the tutor can measure mastery. [Sweller & Cooper (1985)](https://doi.org/10.1207/s1532690xci0201_3). |
| Collaborative | Engage the student's actual idea, contribute a useful next step, and correct errors respectfully. | Chi, Roy and Hausmann studied human tutoring and students jointly observing tutorials, finding benefits in their particular physics tasks. AI conversation is not automatically equivalent to peer collaboration. [Chi, Roy & Hausmann (2008)](https://doi.org/10.1080/03640210701863396). |

For written output, [W3C's writing guidance](https://www.w3.org/WAI/tips/writing/)
recommends concise content and headings that convey structure. Semantic lists
in the renderer support assistive technologies. Spoken formatting is a design
choice for this interface; these sources do not establish that a specific prompt
or voice sounds human, improves learning, or works equally well across models.

## How to evaluate

With the same idle LLM endpoint and teaching style, compare spoken and written
responses for: a short concept question; a request for a self-contained
example; a follow-up; a detailed worked example; and a request for no questions.
Review correctness, grounding, relevance to the request, unnecessary length,
and the style's intended behavior. For written output, inspect rendered headings
and lists. For spoken output, listen for pronunciation, pacing and pauses. A
short answer, question mark, Markdown count or synthetic TTS probe alone is not
a measure of learning, factuality, naturalness or satisfaction.

For a quick two-request comparison using the Qwen LLM tunnel, run this from a
Windows Command Prompt while the tutor is idle:

```bat
.venv\Scripts\python.exe scripts\evaluate_answer_formats.py --url http://127.0.0.1:8008 --style socratic --case intro --output answer-formats-intro.jsonl
```

Omit `--case intro` for five paired cases (10 requests), or use `--style all`
as well for 40 requests. The output path must be new. The script records the
model IDs reported by the endpoint, prompt hashes, delivery mode, complete or
truncated status, and answers. It uses a fixed slide, not live retrieval, and
calls the LLM only; listen in the application to assess speech. The cases and
the simulated follow-up are synthetic. Read the answers rather than treating
the script as an automatic quality score.

Prompt version and output mode must be kept separate when comparing study
results; changing the prompts can change outcome distributions. The automated
tests use fake providers and check routing, format instructions, and rendering;
they do not evaluate the real remote LLM, TTS, or students' learning.
