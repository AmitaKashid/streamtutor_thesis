# Editable teaching instructions

## Prompt inventory and ownership

The voice tutor builds its LLM input from several components:

| Component | Purpose | Student editable? |
| --- | --- | --- |
| `prompts/{socratic,adaptive,inquiry,collaborative}.py` `METHOD` | How the selected teaching style guides the student | Yes, one method per style |
| `prompts/common.py` | Shared grounding, honesty and spoken-answer guidance | No |
| `app/conversation_context.py` and `app/example_context.py` | Represent visible conversation and guide example selection | No |
| RAG context | Retrieved course evidence for the current question | No; it is selected by retrieval |
| `TURN_CUE` and example cues in `prompts/registry.py` | Reinforce the default method on a turn | No; replaced by a neutral cue for a custom method |
| Provider system messages | Model/server-specific tutor instructions | No |
| `judge/scalar_evaluator_v3.py`, frozen rubric, legacy judge prompt | Score delivered tutor answers consistently | No |
| TTS voice instructions and reference audio | Control model-specific speech generation and voice identity | No; this editor controls what the tutor says, not its acoustic voice |

The editor is intended for teaching preferences such as explanation depth,
familiar examples, hints, and how often the tutor asks a question. Editing a
style replaces its method; it does not edit the rubric or other students'
settings. The built-in, style-specific cue is not appended for a custom
method, because it could contradict the student's changes. Shared wording is
still sent, including evidence and accuracy guidance. The model may ignore or
misinterpret any of these instructions; prompt text is not an enforced
security or factuality boundary.

## Usage

Open **Customize teaching instructions** under Runtime configuration. The
editor shows the current style's actual built-in method, fetched from the API.
Edit it directly; changes are sent automatically for the next answer. Selecting
another style displays that style's method and keeps the previous draft for
the tab. **Reset this style** deletes its draft; an empty field also uses the
built-in method. The existing **Reset setup** button resets model settings and
style selection but keeps per-style drafts; use the editor's reset for those.

Drafts are kept in the current tab's `sessionStorage` when browser storage is
available; they generally survive a page refresh but not closing that tab.
They are not a server-wide setting. Each connected WebSocket has its own
active method. The instructions are sent to the backend and selected LLM as
part of its prompt. Existing diagnostic paths can print a full prompt, such as
when processing an interruption, so do not treat this field as a secret store.

The editor and API limit the method to 3,000 characters, and the API rejects
invalid types and control characters without silently truncating. Long
methods consume model context and can increase prefill latency. If the editor
cannot load the defaults, the rest of the tutor remains usable; retry the
editor once the backend is available.

## Runtime and evaluation

`GET /teaching/prompts` returns the four default methods, their version and the
maximum length. Typed questions include the selected method in their normal
configuration. On every edit or style change the frontend also sends a
`set_teaching_profile` WebSocket message; this updates the session's immutable
argument snapshot without reloading STT/TTS or restarting continuous listening.
The server acknowledges the revision and a SHA-256 digest of the effective
method, without echoing the text. Once acknowledged, a turn launched after the
update uses it; an already-started or already-queued turn retains the snapshot
captured at launch. A disconnected browser replays its current method on
reconnection. Error responses leave the previous session setting intact.

The current full composed tutor prompt continues to be hashed for the
delivery-gated judge. The method digest is visible in the configuration event,
but is not a replacement for saving an experimental prompt and configuration:
the runtime judge record does not store enough information to reconstruct a
custom method from the hash. For thesis comparisons, record the exact custom
method, prompt-set version, model, retrieval settings and evaluation protocol.
Do not compare scores across different teaching instructions as though the
conditions were identical. The judge's frozen prompt and rubric are unchanged.

## Verification

Automated checks cover default and custom methods, per-style selection,
validation, immutable turn snapshots, and the WebSocket update while
continuous listening is enabled. Frontend state checks cover defaults,
malformed catalog/storage, per-style drafts, and blank resets. Model behavior,
microphone hardware, latency, and subjective teaching quality still require a
live test on the target machine.
