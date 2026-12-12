# Speech model routing through audio.cpp

## Architecture and migration decision

StreamTutor's browser already sends `tts_backend` with a model choice. Previously,
`frontend_api.py` constructed a different Python/HTTP implementation for each
choice: Kokoro in-process, Chatterbox in-process or via a separate HTTP server,
and Qwen via its own WebSocket server. The first audio.cpp patch added another
choice that pointed at one server-configured model. Consequently, selecting
Kokoro or Qwen still chose their old implementations, and selecting audio.cpp
did not identify which model was actually speaking.

The new route keeps the browser's model selector and existing wire field, but
routes every selection through one model catalog, factory and audio.cpp HTTP
adapter:

```mermaid
flowchart TD
  UI[Existing TTS model selector] --> API[StreamTutor frontend API]
  API --> C[Speech model catalog]
  C --> F[Audio.cpp engine factory]
  F --> A[Common speech adapter]
  A --> S[Audio.cpp server]
  S --> M[Selected registered model]
```

The catalog is `tts/audio_cpp_models.json`. Each entry binds a UI model ID and
label to a **specific** audio.cpp server ID, family, task, mode, sample rate,
channels, voice and optional model-specific request options. `GET /tts/models`
exposes the catalog to the existing selector, so adding a catalog entry does not
require a frontend code change. The API checks registration, family, task and
mode against `/v1/models`; unregistered or incompatible choices are marked
unavailable. Refresh the browser after the audio.cpp server restarts. These
checks do not load a model or verify that it can synthesize speech.

The adapter checks `/health` and `/v1/models`, including server ID, family, task
and mode. These checks do **not** prove that model weights load or speech sounds
correct: run the per-model probe. Streaming entries emit SSE PCM while each text
segment is synthesized. Offline entries emit a complete WAV per segment; the
adapter validates its format and streams segments through the existing pipeline,
but cannot make the model stream inside a segment. A per-turn adapter carries its
own cancellation event, and Qwen speaker/language settings are copied per turn
rather than changing a cached engine shared with other sessions.

The adapter retains the browser audio, interruption, caption and TTS on/off
protocol. English speech uses the existing CPU acoustic word tracker for all
model selections by default. It requires the local `onnxruntime`, `num2words`
and `runtime/word-alignment` assets; if they are missing or cannot align a
segment, the unaligned text appears after its speech instead of being shown
ahead of the audio. Word times are estimates, not ground-truth alignment.
Output, voices and latency can differ from the legacy engines;
repeat measurements before comparing research results. A model can keep computing
on the server after the client disconnects. Switching models may load or evict
weights, depending on audio.cpp's residency settings.

## Model choices and requirements

| UI choice | audio.cpp server ID | Behavior | Download |
| --- | --- | --- | --- |
| Kokoro | `streamtutor-tts` | Streaming | Installed by the earlier Windows setup. |
| Chatterbox | `streamtutor-chatterbox` | One complete WAV per text segment | 2.09 GB Q8 plus reference WAV. |
| Chatterbox Stream (segments) | `streamtutor-chatterbox` | Same offline Chatterbox engine, delivered per text segment | Uses the same Chatterbox files. |
| Voxtral | `streamtutor-voxtral` | Streaming | 4.72 GB Q8. |
| Qwen3 TTS | `streamtutor-qwen3` | Streaming | 1.71 GB CustomVoice Q8. |

**Chatterbox Stream (segments)** is a compatibility choice. audio.cpp v0.9.7
runs Chatterbox in offline mode, so audio becomes available only when each text
segment is complete. It is not native streaming and has the same underlying
behavior as **Chatterbox**. Compare its latency accordingly.

Only Kokoro was installed by the original setup. Catalog entries alone do not
install model files. audio.cpp supports many, not all, TTS families; each
package must match its documented task, options, format and runtime. The Windows
portable server installed here uses **CPU** even if the machine has an NVIDIA
GPU. Inference, especially Voxtral, can take a long time and needs additional
RAM beyond the model size. Voxtral's weights and presets are CC BY-NC 4.0; its
released checkpoint supports preset voices, not arbitrary voice cloning. Qwen's
0.6B CustomVoice package is a pinned third-party GGUF conversion. Record the
model file hashes and exact version for research reproducibility.

This integration uses audio.cpp's HTTP API. It is not a Model Context Protocol
implementation; an MCP adapter would be a separate component if required.

## Install the missing models on Windows

The all-model setup assumes the earlier audio.cpp setup and model-routing patch
have already been applied. Apply the new patch from Command Prompt, substituting
your project path as appropriate:

```bat
cd /d C:\Users\shaik\Desktop\llmtutor
git apply --check "%USERPROFILE%\Downloads\streamtutor-install-all-tts.patch" && git apply "%USERPROFILE%\Downloads\streamtutor-install-all-tts.patch"
.venv\Scripts\python.exe -m unittest discover -s tests\thinking_models -p test_audio_cpp_catalog.py -v
.venv\Scripts\python.exe -m unittest discover -s tests\thinking_models -p test_audio_cpp_setup_all.py -v
.venv\Scripts\python.exe -m unittest discover -s tests\thinking_models -p test_audio_cpp_segment_alias.py -v
```

Keep the existing audio.cpp server with Kokoro running while you install:

```bat
.venv\Scripts\python.exe scripts\setup_audio_cpp_all_models.py
```

A complete first installation downloads approximately **8.52 GB**. Downloads
use pinned revisions, sizes and SHA-256 hashes, and an interrupted partial can
be resumed by rerunning the command. The script preserves other config entries,
makes numbered backups, and does not replace incompatible existing files or
model registrations. It processes the three models independently and returns a
nonzero status if any fail. Fix the reported problem and rerun it; already
compatible registrations are retained.

Chatterbox needs a reference voice. By default the script generates a short
reference WAV locally using the running Kokoro server. To use your own existing
PCM WAV instead, add `--voice-ref "C:\path\to\reference.wav"`. The script
never replaces an existing voice file. You can install a subset with, for example,
`--models qwen3` or `--models chatterbox voxtral`.

Restart **only** the audio.cpp server: press Ctrl+C in its window. Open a new
Command Prompt and run the following, leaving that window open:

```bat
cd /d C:\Users\shaik\Desktop\llmtutor
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_audio_cpp_windows.ps1
```

The server reads its updated configuration on startup.
Restart **only** the frontend API window so it reads the updated model catalog
and discovery code; press Ctrl+C there, then open another new Command Prompt
and run:

```bat
cd /d C:\Users\shaik\Desktop\llmtutor
.venv\Scripts\python.exe task5_acceptance.py serve
```

These steps do not need `start_all_models.py` and do not cancel or resubmit
cluster jobs. Reload the browser after the API connects. Confirm registration:

```bat
curl.exe -fsS http://127.0.0.1:8097/v1/models
```

The returned model IDs should include `streamtutor-tts`, `streamtutor-qwen3`,
`streamtutor-chatterbox`, and `streamtutor-voxtral`. Registration alone does
not prove that weights can be loaded or synthesis works. Probe the actual audio:

```bat
.venv\Scripts\python.exe scripts\probe_audio_cpp.py --model qwen3 --output "%TEMP%\qwen3-test.wav"
.venv\Scripts\python.exe scripts\probe_audio_cpp.py --model chatterbox --output "%TEMP%\chatterbox-test.wav"
.venv\Scripts\python.exe scripts\probe_audio_cpp.py --model chatterbox_stream --output "%TEMP%\chatterbox-stream-test.wav"
.venv\Scripts\python.exe scripts\probe_audio_cpp.py --model voxtral --output "%TEMP%\voxtral-test.wav"
```

Each probe makes two complete synthesis requests: the first validates the WAV
format and warms the model; the second exercises the adapter. These may take
several minutes on CPU. Play the saved WAV files to check them. If a valid model
takes longer than the default 180 seconds between events, set
`AUDIOCPP_IDLE_TIMEOUT_S` in the Command Prompt that runs the probe, and in the
frontend API process environment, before launching each process. For example,
`set AUDIOCPP_IDLE_TIMEOUT_S=900`. This allows more time; it does not speed up
inference or establish real-time performance.

## Add another supported model

1. Download a model package supported by the installed audio.cpp version and
   confirm its family, task, mode, voice/reference requirements and PCM format
   in its upstream model guide.
2. Add an entry to `tts/audio_cpp_models.json`. IDs must be unique lowercase
   letters, digits or underscores and start with a letter. For example:

   ```json
   {"id":"new_model","label":"New model","server_model":"streamtutor-new-model",
    "family":"example_family","task":"tts","mode":"streaming",
    "sample_rate":24000,"channels":1,"voice":"example_voice","options":{}}
   ```

   This is a schema example, not a claim that `example_family` exists. The
   `family`, task, mode, rate, voice and options must be real for your model.
   Use `mode: "offline"` for a model that only generates complete WAVs. The
   file must retain its `kokoro` entry because that is the frontend default.
3. Run `scripts\register_audio_cpp_model.py new_model --model-path "C:\path\to\model.gguf"`.
   Add `--voice-ref` and, where required, `--reference-text`. The helper appends
   one server entry and makes a backup; it refuses conflicts instead of changing
   existing entries. If you need family-specific load/session settings, edit the
   new server entry following the upstream documentation while the server is stopped.
4. Restart audio.cpp and the frontend API, reload the page, then run
   `scripts\probe_audio_cpp.py --model new_model`. The new label appears in the
   existing selector after the frontend reconnects.

An optional `AUDIOCPP_MODEL_CATALOG` environment variable can point to an
alternative catalog. Set it before starting the API and registration/probe
commands; catalog changes take effect after restarting those processes.

## Configuration and reproducibility

`AUDIOCPP_BASE_URL` defaults to `http://127.0.0.1:8097`;
`AUDIOCPP_CONNECT_TIMEOUT_S` and `AUDIOCPP_IDLE_TIMEOUT_S` configure connection
and idle timeouts. `AUDIOCPP_CAPTIONS` accepts `segment`, `acoustic` or
`whisper`; `AUDIOCPP_CAPTION_LANGUAGE` controls the non-Qwen caption language.
These settings must exist in the API process environment. The previous global
`AUDIOCPP_MODEL`, voice, rate, channels and options settings are superseded by
per-model catalog entries for tutor routing.

`AUDIOCPP_PLAYBACK_BUFFER` accepts `auto` (default), `segment`, or `immediate`.
In `auto`, CPU-served audio is buffered in the browser until its current text
segment is complete; on other backends, chunks start immediately. `segment`
forces buffering and `immediate` opts out. Speech and acoustic word tracking
continue concurrently while the browser waits. Buffering avoids gaps *inside*
the segment when CPU synthesis is slower than playback, but increases the wait
for first audible speech and cannot remove gaps between segments when the
model's real-time factor exceeds one. A segment exceeding 45 seconds of audio
is released early to bound buffering. Chatterbox already returns complete WAVs.
After changing the backend or this setting, restart the frontend API.

For buffered Qwen, the pipeline uses shorter phrases to limit individual waits.
This changes phrase boundaries, not synthesis throughput; slow CPU synthesis
can still cause pauses. The API logs `[TTS SYNTHESIS ...]` with synthesis time,
generated audio duration, and real-time factor (RTF). An RTF over 1 for a
sustained response means audio is produced slower than it is played.

### Optional Qwen CUDA test on Windows

`scripts/setup_audio_cpp_cuda_qwen.py` installs the pinned audio.cpp 0.9.7 CUDA
binary and runtime (about 1.08 GB compressed) in a separate directory and creates
a separate localhost config on port 8098. It reuses the already installed Qwen
weights and leaves the CPU server and configuration intact.
`scripts/benchmark_audio_cpp_cuda_qwen.ps1` checks process identity, temporarily
stops the local Mega-ASR and Parakeet services if they are running, benchmarks
Qwen, stops the test server, and attempts to restart those services. Only run it
when interrupting those STT services is acceptable. Check their new windows for
successful startup. It does not stop cluster jobs or SSH tunnels.

For a separately validated persistent deployment, the frontend API can route
only Qwen to an alternate audio.cpp server by setting
`AUDIOCPP_QWEN3_BASE_URL=http://127.0.0.1:8098`; other model selections continue
to use `AUDIOCPP_BASE_URL` (default port 8097). Both model discovery and speech
synthesis use the same per-model route. An unavailable Qwen server disables
Qwen rather than silently falling back to another server. Measure GPU memory
and speech performance with all intended STT services active before relying on
this arrangement; the isolated benchmark alone does not establish coexistence.

### Test more installed models on the same CUDA server

`scripts/prepare_audio_cpp_cuda_multi.py` reads the existing CPU and Qwen CUDA
configs and writes a separate `server-cuda-multi.json`. It retains the Qwen
CUDA session options, Kokoro voice, Chatterbox reference, and Voxtral preset;
neither input config is overwritten. `scripts/start_audio_cpp_cuda_multi.ps1`
starts this config on port 8098 after the Qwen-only server has been stopped.
It loads models lazily and keeps at most one TTS model resident. Model switches
evict an idle model and can have a substantial cold-load delay.

Run `scripts/probe_audio_cpp_cuda_multi.py` only while the tutor is idle. It
unloads this server's TTS models between probes, checks NVIDIA free memory,
and uses the existing real synthesis probe. Its file-size-plus-256-MiB guard
is conservative, not a measurement of peak VRAM: a skipped model remains
unverified. The script does not stop or change STT services. It attempts to
warm Qwen afterward. A probe pass demonstrates local synthesis for that sample,
not real-time performance under all workloads. Chatterbox's configured mode is
offline; CUDA can reduce its synthesis time but does not make it stream within
a segment. Do not select a model for the GPU route solely because it is listed.

After measuring a model, `scripts/start_tutor_with_cuda_audio.py` can route it
to CUDA using `--gpu-model kokoro`, `--gpu-model chatterbox`, or
`--gpu-model voxtral`; the option can be repeated. Qwen always uses CUDA, and
the Chatterbox option covers both UI aliases. Models not specified use the CPU
server on 8097. `--check` verifies registration only, not synthesis. If a
GPU-selected model later runs out of memory there is no silent fallback; remove
that `--gpu-model` option and restart the API to use its CPU route.

### Responsiveness, cancellation, and model switching

The recorded 8 December warm CUDA probes on this installation produced RTF
0.100 for Kokoro, 1.692 for Chatterbox, and 0.607 for Qwen3. These short
standalone samples are not end-to-end tutor measurements; Chatterbox is still
slower than real time and generates each segment offline. Voxtral was skipped
by the conservative memory guard (about 2.5 GiB free versus a 4.4 GiB weight
file), so its CUDA performance is unknown. Record GPU/STT load and listen to
the output when comparing configurations. Model switches evict the previous
GPU model and incur cold-load time.

The application serializes its own requests per audio.cpp endpoint. When the
server reports a recognized model-busy admission failure, it retries for up
to 30 seconds; cancellation interrupts the wait. `AUDIOCPP_BUSY_WAIT_S` can
change this limit. A stream is never retried after it emitted audio, avoiding
duplicate speech. This cannot cancel another application's server request.

Browser playback normally buffers a full CPU segment. In `auto` mode,
streaming Kokoro on CPU instead starts after 0.6 seconds of received audio,
or at segment end if it is shorter. Captions still follow the playback clock;
this smaller buffer can underrun if synthesis becomes slower than playback.
Set `AUDIOCPP_PLAYBACK_BUFFER=segment` to restore full-segment buffering.
The first phrase is shorter for offline Chatterbox and buffered CPU Voxtral;
later phrase boundaries still preserve whole words. Real latency and naturalness
must be checked with the actual tutor and selected model.

Closing a browser session cancels its pending turn requests. The legacy LLM
HTTP client also interrupts a wait for response headers or tokens. The local
full-stack launcher publishes a SHA-256-verified, versioned copy of the legacy
remote server and Slurm script before its normal cleanup and job submission.
Newly launched jobs use that copy; already running jobs keep their old server.
The remote stream discards requests cancelled while waiting for the model lock
and reports `queue_wait_s`, `generation_s`, and cancellation in the job log.
Cancellation during a native model call takes effect after that call returns.
A first-token wait longer than eight seconds produces a user-facing notice;
it is not evidence that speech synthesis caused the delay.
For browser streaming, `ttsTotal` is now the sum of speech-request wall
times, excluding idle time waiting for LLM text. It can include server queueing
and network transfer and can overlap LLM generation; it is not pure GPU or CPU
compute time. Historical measurements using the former stream timer are not
directly comparable.

## Language-model output limits

The legacy Llama server reports `finish_reason=length` when generation stops
at a limit. The tutor now preserves generated text and queued audio, marks the
answer incomplete, and excludes it from completed-answer judging; it does not
invent a continuation. The currently running server keeps its existing limits.
On the next normal full-stack submission, the local startup script requests
Llama `--n-ctx 4096 --max-new-tokens 768` instead of the legacy defaults of
2048/360. Record this configuration change in experiments; a larger limit is
not a guarantee that every answer will end naturally. Do not run the full-stack
launcher just to change this setting: its normal cleanup stops and resubmits
jobs. The larger limits require a newly started Llama job and available GPU
memory.

The existing `firstAudio` and `ttsFirstChunk` measurements describe audio emitted
by the backend; browser buffering means they do not measure audible onset. Do
not report them as speaker time-to-first-audio without a separate browser or
device-clock measurement. Record the buffering mode in latency comparisons.

To repair missing local thinking-model connections, `start_all_models.py`
connects each ready job independently instead of waiting for all four jobs to
be assigned. `--reuse-stack` avoids the older full-stack cleanup, but can submit
a missing thinking-model job; it does not cancel existing jobs. A pending Slurm
job cannot serve requests until resources are assigned. A healthy local port
and correct model identity are checked before a connection is considered ready.

SSE audio has no sample-rate or channel metadata, so catalog values must be
correct. The probe checks a WAV response against those settings before checking
streaming. Compare the same input, model weights/quantization, server version,
voice, hardware, caption mode, cold/warm state and concurrency. Measure TTFA,
RTF, p50/p95, interruptions and perceptual quality rather than treating a
single smoke test as a thesis benchmark.

Upstream references: [server API](https://github.com/0xShug0/audio.cpp/blob/v0.9.7/app/server/api.md),
[server configuration](https://github.com/0xShug0/audio.cpp/blob/v0.9.7/app/server/README.md),
[Voxtral model](https://github.com/0xShug0/audio.cpp/blob/v0.9.7/docs/models/voxtral_tts.md),
[Qwen3 TTS model](https://github.com/0xShug0/audio.cpp/blob/v0.9.7/docs/models/qwen3_tts.md),
and [Chatterbox model](https://github.com/0xShug0/audio.cpp/blob/v0.9.7/docs/tts.md#chatterbox).

## BreezeTTS 2 on the desktop GPU

`Start_StreamTutor.cmd` starts the existing resume supervisor. It reuses active
cluster jobs rather than cancelling them. If Breeze's verified weights were
installed before startup, the supervisor prepares a separate
`server-cuda-multi-breeze2.json` and starts one CUDA audio.cpp server on port
8098. The original CPU, Qwen and four-model configs are not overwritten. If
installation finishes for the first time in the background, restart the
supervisor and its service windows to enable the five-model CUDA config.
A pre-existing four-model server is reused without replacement and Breeze
remains on CPU until the server is restarted.

With managed Breeze enabled, Mega-ASR and Parakeet start when selected. On an
existing installation their already-running, verified services may be paused
for Breeze only when no tracked session selects them, neither is handling an
established connection, and the managed CUDA server is idle. The app verifies
the server process/config and checks free GPU memory after evicting an idle TTS
model. The threshold is the model-file size plus 768 MiB; it is a heuristic,
not a reservation, and other software can change free memory at any time. If
these checks cannot pass, Breeze uses the existing CPU server on port 8099 and
the API log explains why. An STT service paused by this process is started
again when selected; a normal API shutdown also attempts restoration. Other
sessions can prevent eviction or service changes. Selecting an STT that needs
GPU memory may require waiting for another session using Breeze to finish.
Turn the microphone off before changing the transcription model.

Breeze sends PCM chunks while a phrase is synthesized and the browser follows
the audio clock. On first preparation the app synthesizes a fixed, non-user
bootstrap sentence and saves the completed 24 kHz mono reference and exact
transcript to `%USERPROFILE%\audio-cpp-streamtutor\voices\streamtutor-breeze2-reference-v1.json`.
It uses that same synthetic reference for all phrases and later turns, including
after a restart; the audio is generated by Breeze and does not use a student's
question, answer, microphone or personal recording. A real user's reference
audio requires that person's permission. The model may still produce small
differences in delivery. If the file is corrupt, the app reports the problem
instead of silently changing the speaker. Move it aside while the system is
stopped to intentionally create a new voice on the next preparation.

The selected STT and TTS, server route, caption mode, and browser buffering are
printed under `[FRONTEND CONFIG APPLIED]`.
When Breeze and Faster-Whisper are selected, the browser supplies the STT
selection to the background preparation request. Preparation is deferred if
the applied STT configuration differs or another session is active. The first
real turn takes priority and cancels in-progress preparation. Starting the
microphone after applying the configuration retries a deferred preparation.
A typed question
sent before preparation finishes can still pay model-loading time. The first
phrase uses a shorter whole-word target and a shorter wait; the rest of the
answer continues to stream as natural phrases. `queue_s` in each `[TTS
SYNTHESIS]` line measures time waiting behind earlier synthesized segments;
`first_s` measures time from starting that segment to receiving its first PCM.

If CUDA synthesis reports an out-of-memory or connection failure **before**
the segment has emitted any audio, the adapter can retry that segment on the
CPU server. It retains the answer's existing reference voice. Once any audio
from a segment has been emitted, the segment is not replayed; errors are
reported to avoid duplicated speech. A CPU fallback is shown in the UI because
it can cause very long waits, even though the answer remains available.

The 8 December local CUDA probe produced 3.44 s and 3.52 s of audio in 1.81 s
and 2.06 s respectively after warmup, with the same reference for phrase 2.
The listener described these two phrases as natural and consistent. This is a
small local test, not a guarantee of audible first-response time, sustained
real-time performance under STT load, voice quality across all text, or latency
in the browser. Measure the actual tutor response including retrieval, LLM,
model loading, transfer and playback. The CPU route is substantially slower.
Breeze model weights are research/non-commercial; verify their license for the
intended use before distribution or deployment.

## Natural delivery and speech rate

For unbuffered Qwen CUDA, later phrases now use minimum punctuation thresholds
of 75 characters for sentences and 95 for commas, while the first-phrase
threshold is unchanged. The segmenter also avoids a punctuation-only break
inside unclosed brackets, subject to its existing time/length limits.
The listening probe can compare the old and new thresholds on fixed text;
see `docs/focused-spoken-tutoring.md`. Actual prosody and gaps remain to be
measured on the user's machine.

The segmenter avoids ending a timed phrase immediately after common function
words when another word can arrive within the existing hard character limit.
Punctuation and complete words are preserved; this cannot guarantee natural
intonation, and a slow LLM can still delay the next phrase. Breeze receives a
conversational pacing/intonation instruction. The prompt influences the model;
it is not a guaranteed words-per-minute setting. Streaming and the existing
playback clock remain in use. No global waveform speed or pitch modification
is applied.

Kokoro retains its default speed of `1.0`. To experiment, set
`AUDIOCPP_KOKORO_SPEED` in the environment **before** starting StreamTutor;
values from `0.5` to `2.0` are accepted by the application, with `0.95` a
conservative starting point rather than a universal optimum. The API checks
that the installed model declares `speed` before sending a non-default value;
older GGUFs lacking that declaration require an update or a return to `1.0`.
Changing this setting requires restarting the backend. The other model
families do not receive this Kokoro-specific parameter. In particular, the
installed Qwen3 0.6B CustomVoice does not support instruction control in the
upstream implementation. Chatterbox remains offline per segment. Voxtral keeps
its configured preset. Model sampling settings remain at their native defaults
because a single temperature or speed cannot be assumed best for all speakers.

Compare identical short answers across the same model, voice, quantization and
hardware using headphones and multiple listeners where possible. Rate
intelligibility, voice consistency, pacing, phrasing, expressiveness and audio
artifacts separately; also record cold/warm first-audio latency and underruns.
Do not treat reference conditioning, an instruction, or a single listener's
preference as proof of human-equivalent speech.
