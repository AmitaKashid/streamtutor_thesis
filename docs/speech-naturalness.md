# Naturalness, continuity and low-latency speech

## Evidence and limits

StreamTutor sends each text segment as a separate audio.cpp request. A model
cannot condition on future text it has not received. Research on incremental
and multi-sentence speech reports that missing context can harm prosody; its
model-specific retraining and speech-token context are **not** implemented by
the simple queue joining below. Context can help, but increased lookahead can
also delay speech or fail to improve a particular voice. Compare actual audio
with listeners rather than calling a setting universally human-like.

* [Prosodic Boundary-Aware Streaming Generation, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/liu26i_interspeech.html)
* [Simple and effective multi-sentence TTS with expressive and coherent prosody](https://www.amazon.science/publications/simple-and-effective-multi-sentence-tts-with-expressive-and-coherent-prosody)
* [Chatterbox's official guidance on references and expressive settings](https://github.com/resemble-ai/chatterbox/blob/master/README.md)
* [Qwen3-TTS inference source](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py)
* [audio.cpp server API](https://github.com/0xShug0/audio.cpp/blob/b913f2e4/app/server/api.md)

The system already asks the language model for conversational explanations.
That does not guarantee conversational prosody: the installed weights,
reference voice, punctuation, generation settings, segment boundaries, audio
underruns and output device all affect the result. Improving one factor cannot
establish that every model sounds like a human speaker.

## Changes in this version

1. The first phrase is still sent as soon as the existing chunker produces it.
   For **streaming CUDA** models only, later fragments already waiting in the
   queue are joined, without waiting for more tokens, while the combined text
   remains within 180 characters and four fragments. A completed sentence,
   empty/non-spoken segment or final event ends joining. CPU and offline models
   retain their existing sizes: a larger offline request can delay all output.
   Captions and interruption accounting use the same combined spoken text.
2. Markdown headings and consecutive list items without terminal punctuation
   gain a spoken boundary so they are not read as one run-on sentence. This is
   punctuation-only cleanup of TTS text; the stored generated answer remains
   the original model output. No new numeric conversion is introduced.
3. Streaming CUDA speech uses a 0.25-second **audio** prebuffer. It releases
   earlier when the segment completes, or after a target maximum wait of 300 ms
   from its first packet; the actual timer depends on browser scheduling. Audio
   and words remain scheduled on the output clock. This can absorb small packet
   jitter but cannot compensate indefinitely for a model whose real-time factor
   is above 1. Set `AUDIOCPP_PLAYBACK_BUFFER=immediate` before starting the
   supervisor to disable the prebuffer. Logs show `browser_prebuffer_s` and
   `prebuffer_max_wait_ms`; `[AUDIO UNDERRUN]` is reported in the frontend log.
4. Breeze continues to use the persistent synthetic reference introduced in
   the prior update. It is not replaced when installing this update. Both
   Breeze and Chatterbox can be influenced by reference quality; the existing
   default Chatterbox setup uses a synthetic Kokoro reference. A clean human
   reference with appropriate permission and an accurate transcript is worth
   evaluating separately, but it is not installed or cloned automatically.
   Qwen3's installed 0.6B CustomVoice does not implement instruction control in
   the upstream inference code. Model-native temperatures and speed defaults
   remain unchanged; more exaggeration or slower playback is not automatically
   more natural. Chatterbox in this setup is offline per segment.

## Listening comparison

Start the application, select and prepare the desired model, and leave the
tutor idle while testing. The script sends actual requests to the specified
server, so do not run it during a conversation. For Breeze on CUDA:

```bat
cd /d C:\Users\shaik\Desktop\llmtutor
.venv\Scripts\python.exe scripts\compare_tts_phrasing.py --model breeze2
```

The command writes `sample-A.wav`, `sample-B.wav`, and `comparison-key.json`
in a newly created temporary directory. Both samples use the same fixed text,
voice and first segment; one splits later text and the other joins available
fragments. Listen before opening the key. Rate overall naturalness, phrasing,
voice stability, pronunciation and unwanted pauses independently, preferably
with multiple listeners and several passages. The script warms the model first
and reports synthesis time, first PCM and RTF. Its concatenated WAVs do **not**
reproduce real-time browser gaps or measure microphone-to-speaker latency.
The synthetic text, rather than a student conversation, is saved in the key.

Use `--model kokoro`, `--model qwen3`, or `--model chatterbox` to compare other
models on port 8098 if the selected server has them registered. For Voxtral or
another model registered on a different server, provide
`--url http://127.0.0.1:8097` or the correct local URL. CPU synthesis and offline
Chatterbox can take substantially longer. These direct probe requests do not
manage GPU memory or pause speech-recognition services; if the server is busy
or the model does not fit, retry only after the current turn has finished.

The original CUDA probes on the user's laptop were small warm-model tests:
Kokoro generated 4.675 seconds of audio in 0.467 seconds, whereas Chatterbox
generated 4.360 seconds in 7.376 seconds for that particular sample. A CPU
Voxtral probe generated 6.720 seconds in 23.258 seconds. These samples do not
represent every passage, setup, model switch or concurrent GPU load. A stable
interactive system needs both acceptable subjective quality and synthesis
throughput that can sustain playback.
