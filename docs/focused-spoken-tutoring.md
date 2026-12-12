# Focused spoken tutoring and evidence

## What the reported conversation shows

The answer to “What is a decision tree?” was long for a first spoken turn.
In the next answer, the tutor described `I9` as a yes/no column and attributed
`no` to patient `#4`. The decision-tree lecture's page 6 instead has `I9`
values `r`, `b`, and `l`; the `Response` for `#4` is `yes`. The four rows
with `I26=yes` have responses `no`, `yes`, `yes`, `no`, so that condition
alone is not a pure group. The answer's claims about the path and labels
cannot be inferred from that slide table.

The previous `pedagogy-v1.4.0` Socratic method made a follow-up question
optional and the shared voice policy discouraged closing questions. That
conflicted with the selected mode. A prompt instruction alone cannot
guarantee that an LLM follows a style or uses a table correctly.

## Changes

* `pedagogy-v1.6.0` distinguishes a student's source request from a table
  that happened to be retrieved. General questions and examples receive a
  prompt cue to use a self-contained, familiar hypothetical example. A
  source-related request receives a cue to explain the necessary context and
  stay within available evidence. The cue uses the current student words and,
  for an anchored follow-up, one previous visible **student** question; the
  assistant's own example and retrieved text cannot select it. This small
  English-language heuristic is fallible. It does not remove course material,
  verify the LLM's claims, or guarantee that the model follows the prompt.
* Socratic questions should be answerable from what the student was told or
  ordinary knowledge, without unexplained codes or an unseen slide. Detailed
  explanations, source requests and requests for no question remain supported.
* `pedagogy-v1.5.0` aims for a short first answer rather than a lecture. The
  guide is roughly 40–80 words, not a cut-off. Explicit requests for a full
  or detailed answer remain supported.
* Socratic mode normally asks one short, topic-specific reasoning question
  after providing the requested explanation or example. It avoids generic
  “Do you understand?” or permission questions, and honors requests for no
  question. Inquiry, adaptive, and collaborative modes have their own cues.
  Their instructions are guidance; actual model outputs still need review.
* The existing follow-up retriever uses a previous visible **user turn** as
  additional context for topic-free questions such as “explain with example”.
  The helper does not copy the assistant's possibly incorrect answer. Explicit
  topic changes, unrecognized follow-ups, interruptions, absent history and
  history truncated before a complete user question retain the original
  query. The `[RAG] follow-up anchored` log reports the choice. This heuristic
  can still select the wrong earlier topic and needs evaluation on dialogues.
* Page 6's table has one reviewed row/column transcription in
  `data/kb/reviewed_tables.json`. The retrieval formatter adds labeled cells
  and observed values only if the PDF name and exact indexed slide text match
  the recorded SHA-256. It reserves the original retrieved hits first and
  skips the extra table if it would exceed the context budget. The other
  slides have **not** been verified by this mechanism. If the PDF or index
  changes, independently review and regenerate the transcription and hashes.
* Previous assistant answers are not treated as source evidence in the
  prompt. There is no general claim checker: the model may still invent a
  source value or produce an irrelevant question. Nothing can retroactively
  retract unsupported audio already streamed to a listener.
* The first Qwen CUDA phrase keeps its existing fast threshold. Later
  punctuation boundaries allow more text context, and punctuation within
  unmatched parentheses does not by itself force a break. Time and hard
  limits still prevent unbounded buffering. CPU and buffered Qwen keep their
  existing thresholds. This is a hypothesis to test with listeners, not a
  measured guarantee of natural speech or lower end-to-end latency.

The shared voice guidance asks for conversational sentences instead of
formatting, long enumerations, and unexplained symbols. The existing speech
normalizer handles a small set of abbreviations and simple references; it
does not convert every mathematical expression or rewrite every response.
Spoken captions still follow the speech transcript. The judge stores the
original generated answer, which can differ in wording from normalized speech.

The installed Qwen3 0.6B CustomVoice follows its model-native voice behavior:
Qwen's reference Python implementation disables `instruct` for its 0.6B
model. Changing the tutor's text instructions therefore does not prove that
the acoustic voice has changed. Qwen lists Vivian and Serena as Chinese-native
voices and Aiden and Ryan as English-native voices; it recommends using a
speaker's native language. This is a starting point for listening, not proof
that a particular voice is best or that the audio.cpp GGUF conversion behaves
identically.

audio.cpp v0.9.7 accepts instruction options in its CustomVoice code, but the
upstream Qwen 0.6B implementation explicitly disables them. We do not assume
that sending an instruction to this particular conversion produces the
intended tone, and do not silently change the selected voice. Voice identity,
reference recordings, model sampling, phrasing, timing and speaker perception
can all affect the result. A prompt change alone is not an acoustic evaluation.
Kokoro's native speed is configurable only when the installed model declares
the control. Chatterbox's original implementation exposes exaggeration and
guidance settings; audio.cpp uses its own `guidance_scale` spelling. Their
default values are not proof that a different value will sound better on this
computer. Voxtral has preset voices; Breeze has a persistent reference and a
style instruction. Do not copy one model's settings to another.

## Check the live tutor

After restarting the API and frontend:

1. Select the same LLM, Qwen3 TTS and Socratic mode; clear the conversation.
   The API's `[FRONTEND CONFIG APPLIED]` log shows the teaching prompt version.
2. Ask “What is a decision tree?” Check that it answers briefly and normally
   ends with a relevant reasoning question.
3. Ask “Explain with an example.” Check that it gives a concrete example rather
   than repeating the definition. If it claims to use the course table, check
   every quoted row and column. The `[RAG]` log says whether the reviewed
   table was actually supplied on that turn.
4. Ask for a detailed worked example and, separately, ask for a brief answer
   without a question. Check that those explicit requests are respected.
5. Listen for intonation, pronunciation, interruptions and gaps. Compare
   identical utterances and the same voice/backend. Browser `[AUDIO UNDERRUN]`
   and backend `[TTS SYNTHESIS]` logs help distinguish late audio from
   unnatural prosody.

To compare the old and new **punctuation thresholds** on fixed Qwen speech,
with the tutor idle and the CUDA audio.cpp server on port 8098:

```cmd
.venv\Scripts\python.exe scripts\compare_tts_phrasing.py --model qwen3 --comparison qwen-policy
```

Listen to A and B before opening the key. Both samples have the same words and
the first phrase. The default speaker comes from the Qwen catalog; add, for
example, `--voice Aiden` to compare that English voice. Text is supplied all
at once and the WAVs concatenate
generated PCM, so they cannot measure live token timing, browser underruns,
or end-to-end latency.

To compare two Qwen voices using identical text and phrase boundaries, keep
the tutor idle and the CUDA audio.cpp server on port 8098, then run:

```cmd
.venv\Scripts\python.exe scripts\compare_tts_phrasing.py --model qwen3 --comparison qwen-voices --voice Vivian --second-voice Aiden
```

The command saves two WAVs and a key in a temporary directory, does not change
the default speaker, and makes real speech requests. Rate A and B before
opening the key, then select your preferred voice in the tutor. This comparison
changes speaker identity as well as native-language preference and does not
measure conversational latency. The synthesizer samples stochastically, so a
single comparison is insufficient for a research conclusion. Keep Qwen selected
while comparing; loading it on the shared CUDA server can evict an idle model.

To compare the historical and current **prompts** on fixed synthetic cases
and the retrieved slide, using an idle Qwen llama-server tunnel:

```cmd
.venv\Scripts\python.exe scripts\evaluate_teaching_dialogue.py --url http://127.0.0.1:8008 --output judge_outputs\socratic-comparison.jsonl
```

Use a new output filename on each run. `--style all` evaluates all four
styles and makes 40 requests instead of 10. The pilot holds the question and
evidence fixed, uses temperature zero and thinking off, randomizes order, and
records model ID, prompt hash, completion status, answer length and terminal
question mark. It uses fixed slide text, not the live retriever, voice or
browser. Counts are descriptive signals, not ratings of correctness,
pedagogy, naturalness, retention, or engagement. Review answers and evidence
manually, expand the scenario set, and use blinded human judgments before
reporting a quality improvement in the thesis. Save prompt-version and
retrieval-policy details as new experimental conditions.

## References

* Qwen3-TTS implementation: https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py
* Qwen3-TTS voices and native languages: https://github.com/QwenLM/Qwen3-TTS/blob/main/README.md
* Multi-sentence context and TTS prosody: https://assets.amazon.science/d8/26/89786a9c493ebcd6fd926f4d5f3e/simple-and-effective-multi-sentence-tts-with-expressive-and-coherent-prosody.pdf
* Streaming text lookahead and prosodic boundaries: https://arxiv.org/abs/2603.06444
* An educational study where some learners preferred full worked examples:
  https://link.springer.com/article/10.1186/s40594-018-0109-4
