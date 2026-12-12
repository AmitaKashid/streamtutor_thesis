# Spoken-answer quality: decision-tree example

This document records the `pedagogy-v1.4.0` change. Its optional-question
policy has been superseded by `pedagogy-v1.5.0`; see
`docs/focused-spoken-tutoring.md` for the current behavior and limitations.

## Findings

In the classification lecture, PDF page 6 has separate `Id` and `I2`
columns. It lists `f` and `m` under `I2`, but the examined slide does not
define those labels or say that `I2` is a patient identifier. PDF page 9
shows `I2` and `I22` as candidate splits; that alone does not establish a
chosen root or a particular path. The sampled answer's gender and medical
interpretations and its chosen-path claims are therefore not supported by
those excerpts. A hypothetical medical example must not be presented as a
fact from the course slides.

A decision tree can predict categories or numerical values. A tree can stop
before every leaf is pure, for example because of a depth or sample-size
limit. See the scikit-learn documentation for
[classification](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
and [regression](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html).

The retrieved metadata was labelling PDF page positions as slide numbers,
although a PDF page and the number printed on a slide can differ. The
retriever now calls these positions `PDF page`; it does not change retrieval
ranking or claim that the printed slide has the same number.

## Runtime changes and boundaries

The shared teaching prompt asks for a concise, complete first explanation,
one clearly hypothetical example when helpful, natural spoken wording and
grounding of course-specific details. It still permits a detailed answer when
requested. Its version is `pedagogy-v1.4.0`: results made with this prompt are
a different experimental condition from the previous prompt. Prompt wording
is guidance, not a factuality verifier or a guarantee of length or quality.

The streaming speech-text transformation expands `e.g.`, `i.e.`, `vs.` and
`etc.` into common English wording, reads `yes/no` as “yes or no”, and reads
an isolated `#1`-style reference as “number 1”. It protects complete inline-code spans,
email addresses and URLs appearing within a speech segment, and it does not
guess the meaning of identifiers such as `I2`. The segmenter avoids cutting
the tested dotted abbreviations at token boundaries. An abbreviation or code
span split across other, unhandled boundaries can still need review; this is
not a general text-normalization or pronunciation engine.

The generated answer remains available as raw LLM events. Speech and
speech-synchronized captions use the same normalized text, so a spoken
caption displays “for example” rather than `e.g.`. Text-only mode uses the
original streamed text. The delivery judge currently records the original
generated answer for a fully delivered turn; punctuation and spoken-word
expansions can therefore differ from that recorded text. Exact spoken
transcript provenance would require a separately designed change to the
delivery/evaluation contract.

No new audio.cpp backend, model parameters, retrieval algorithm, or audio
buffering policy is required by these changes. They address answer content
and a limited set of pronunciation inputs; they do not prove that a given
voice sounds human or that each generated answer is grounded.

## Evaluation on the target system

After restarting the API, use the same model, RAG settings and teaching
style in a fresh conversation. Ask for a short definition, a detailed
step-by-step answer, and a course-specific question whose source contains
undefined codes. Check that the first answer is useful and not padded, the
requested detailed answer remains complete, and code meanings or selected
splits are not invented. Include the same `e.g.` example in a deterministic
test and listen for “for example”; check synchronized captions, voice
identity, interruptions and gaps for each selected TTS model.

For thesis comparisons, keep the old and new prompt versions distinct,
record the LLM/TTS model and settings, save the retrieved evidence and
generated/spoken forms, and evaluate paired answers and recordings with
human raters. Report correctness, unsupported claims, intelligibility,
naturalness and latency separately. A short local listening test or a unit
test does not establish a general improvement in naturalness.
