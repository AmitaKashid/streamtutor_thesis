# Speech streaming and latency

## Runtime route

Every TTS model offered by the web UI is resolved through
`tts/audio_cpp_models.json`, `tts/audio_cpp_factory.py`, and `AudioCppEngine`.
The legacy in-process engines remain available to older experiments; they are
not selected by the current web TTS factory. The speech server is an HTTP/SSE
service; audio.cpp does not automatically implement the Model Context Protocol.
Adding a model still requires a supported audio.cpp family, a compatible model
package, and a verified catalog/configuration entry.

| UI selection | audio.cpp model | Server mode |
| --- | --- | --- |
| Kokoro | `streamtutor-tts` | streaming |
| Chatterbox | `streamtutor-chatterbox` | offline WAV |
| Chatterbox Stream (segments) | `streamtutor-chatterbox` | offline WAV per text segment |
| Voxtral | `streamtutor-voxtral` | streaming |
| Qwen3 TTS | `streamtutor-qwen3` | streaming |
| BreezeTTS 2 | `streamtutor-breeze2` | streaming |

The pipeline consumes incremental output from the selected LLM, buffers it
into short, word-safe phrases, and sends each phrase to the selected audio.cpp
model while subsequent LLM output is still arriving. The streaming models can
return PCM before a phrase has fully synthesized. Chatterbox returns its entire
phrase as WAV and cannot provide intra-phrase audio with this installed mode.
Output delivery and text captions remain synchronized to browser playback.

## Voice preparation

When a user selects a voice, the browser asks the API to prepare it. After a
700 ms debounce, the API can synthesize and discard the short phrase `Hello
there.` through that exact registered model. This primes lazy loading and some
first-inference work before the student's next question. The UI shows whether
preparation is in progress or completed; completion is not a permanent promise
that the model remains resident. Starting a tutoring turn cancels or defers
preparation, and preparation will not wait for an in-process busy server.
Audio.cpp may continue native inference after a client disconnects, so this
priority is best effort, not a hard preemption guarantee. Multiple browsers
share a single coalescing preparation worker and server admission locks.

Preparation consumes local CPU/GPU resources and may evict an idle model when
the server allows only one resident model. The first question after a rapid
selection may still pay model load and inference costs. Set
`AUDIOCPP_PREWARM=0` in the API process to disable the optional preparation.
The generated preparation audio is not played, stored in the conversation, or
submitted to the judge.

On Windows, start the installed stack by double-clicking `Start_StreamTutor.cmd`
in the project root. It runs `scripts/start_streamtutor_resume.py` with the
project environment; the main window and its service windows must remain open.

It reuses current cluster jobs, submits only missing jobs, and connects them
independently. The API can start while FARE is queued; eligible delivered
evaluations remain in the local bounded spool until FARE is ready. Stop an older
launcher before starting it; keep the service windows open. These Windows and
cluster processes require an end-to-end test in the target environment.

## BreezeTTS 2

The launcher provisions the official audio.cpp Q4_0 package (3.79 GB) in the
background, checks its pinned SHA-256, and starts a separate CPU audio.cpp
instance on localhost port 8099. Existing CPU and CUDA server configurations,
weights, running processes, and Slurm jobs are not replaced. A failed or
interrupted download can be retried by restarting the launcher. Breeze may
appear unavailable until the server is ready; refresh the page after the
launcher reports `[BREEZE] Registered on CPU`. Registration and `/health` are
not proof that the model loads, sounds correct, or runs fast enough.

The laptop's previously observed free GPU memory was below the model file's
size, so this configuration does not automatically put Breeze on CUDA. CPU
inference may be slow and needs measured first-audio latency and real-time
factor on the target machine. The selected model accepts complete short text
phrases and streams audio for each phrase; it does not consume LLM tokens
individually. Within each answer, the first complete, sufficiently long Breeze
phrase becomes a reference WAV and matching text for later phrases. This keeps
the reference local to that answer and avoids sharing it between browser
sessions. It is an attempt to improve speaker consistency, not a guarantee of
identical timbre; a short, interrupted, or excessively long phrase is not used.
The model weights and self-hosted output use the [BreezeBlue Research and
Non-Commercial License](https://huggingface.co/BreezeBlue/Breeze-TTS-2).

For a CUDA measurement, use `scripts/probe_breeze_cuda.py` only while the tutor
is idle and Faster-Whisper is selected. With the user's permission, the probe
temporarily stops verified Mega-ASR/Parakeet listeners, unloads idle models on
the existing CUDA speech server, checks VRAM, and starts an isolated test
server. It attempts to restart the services afterward; an abrupt termination
of the entire process or Windows can prevent cleanup. Check the printed
restoration status. A successful health check is not sufficient: the script
then requests real synthesis and reports first-chunk latency and real-time
factor. The memory threshold is a conservative heuristic, not an assurance
that the model will fit or run in real time. A successful test does not change
the normal launcher or automatically route Breeze to CUDA.

If the older supervisor is already running and only the API is missing,
`scripts/start_streamtutor_resume.py --api-only` starts that API with the same
audio routes while the older supervisor continues monitoring Slurm jobs.
After the judge connects, queued work is processed without restarting the API.
The spool remains bounded at 32 evaluation entries, not 32 conversations; one
fully delivered response can generate up to seven entries. Additional eligible
entries are recorded as `skipped` with reason `queue_full` and logged. Questions
without an exact independently verified reference are also skipped rather than
assigned a score. An unavailable judge therefore does not guarantee that all
future turns will eventually receive scores. If FARE becomes unavailable during
an inference attempt, the worker records the outage in the SQLite
`availability_events` table and requeues the evaluation without consuming a
scoring attempt. Normal scoring errors retain the existing failure handling.

## What the measurements mean

* LLM TTFT is the time to the first response text. Thinking models can spend
  additional time generating reasoning before response text.
* `Chunk -> TTS synth start` measures how long the first completed text phrase
  waits before the TTS worker begins its request.
* `Text segment -> first PCM sent to browser` includes audio.cpp admission,
  model loading where needed, inference, and the backend's first PCM emission.
  It does not measure sound arriving at the loudspeaker.
* `First audio from pipeline` is measured on the backend, from pipeline start
  to the first PCM event sent toward the browser. It excludes time before the
  backend pipeline begins and excludes browser/device output delay.
* Per-segment `rtf` is request wall time divided by synthesized audio duration;
  cold loads and server admission can be included. Values below one for every
  segment are helpful but do not alone guarantee gap-free playback.

The 8 December user log reported the first Kokoro request at 3.094 s to first
PCM and a later request at 0.498 s; Qwen3 reported 4.506 s and then 0.303 s.
These are different phrases, not controlled cold-versus-warm benchmarks.
Chatterbox's first offline phrase took 8.055 s in that log, with later phrases
still taking several seconds. The selected LLM's first response token was
about 0.1 s in those turns. Only a new controlled test on the target machine
can quantify the effect of preparation, including GPU contention, model
switching, browser playback, and speech quality. No subsecond guarantee is
made for all models or hardware.
