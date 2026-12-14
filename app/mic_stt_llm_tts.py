from __future__ import annotations

import sys
import argparse
import queue
from contextlib import nullcontext
import threading
import time
import uuid
import copy
import re
from pathlib import Path
from time import perf_counter
from collections import deque
import itertools
import base64
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ---- STT ----
from stt.vad_segmenter import VADSegmenter, TARGET_SR
from stt.stt_backends import create_backend
from stt.audio_file import load_audio_mono_16k

# ---- LLM ----
from llm.llmcli.models.registry import get_model_spec
from llm.llmcli.providers.llamacpp import LlamaCppProvider
from llm.llmcli.providers.remote_http import RemoteHTTPProvider

# ---- TTS ----
from tts.base_engine import BaseTTSEngine, StreamingTextChunk

from tts.tts_queue import TTSRequest  # reuse dataclass for consistency
from tts.config import TTS_BACKEND
from tts.audio_cpp_catalog import speech_models
from tts.audio_cpp_factory import build_audio_cpp_engine
# ---- Streaming helpers ----
#from llm.llmcli.common.text_chunker import TextChunker, ChunkerConfig
from llm.llmcli.common.prosody_chunker import ProsodyChunker, ProsodyChunkerConfig
from llm.llmcli.common.speech_text import speech_text
from llm.llmcli.common.speech_batching import join_ready_fragments
from llm.llmcli.common.audio_smoother import AudioCrossfader, CrossfadeConfig
from llm.llmcli.common.audio_output import AudioOutput, AudioOutputConfig

# ---- Prompt / RAG ----
from prompts.registry import compose_prompt
from prompts.common import PROMPT_SET_VERSION
from rag.rag_retrieve import RagRetriever

from judge.judge import LocalLLMJudge

from dataclasses import dataclass

@dataclass
class TTSAudioChunk:
    text: str
    audio: np.ndarray
    sr: int
    duration_s: float
# ---------------- Timing ----------------
class Timer:
    def __init__(self):
        self.t0 = perf_counter()

    def elapsed(self) -> float:
        return perf_counter() - self.t0

# ---------------- Conversation Context Memory ----------------
class ConversationMemory:
    """
    Stores the full User/Assistant conversation history.

    Purpose:
      - Every new user question is sent together with previous turns.
      - Context length grows over time.
      - This allows latency experiments with increasing prompt size.

    Notes:
      - max_turns=None means unlimited turns.
      - max_chars=None means unlimited characters.
      - For thesis latency experiments, use unlimited first.
    """

    def __init__(self, max_turns: int | None = None, max_chars: int | None = None):
        self._lock = threading.Lock()
        self.turns: list[dict[str, str]] = []
        self._earlier_turns_discarded = False
        self.max_turns = max_turns
        self.max_chars = max_chars

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        user_text = (user_text or "").strip()
        assistant_text = (assistant_text or "").strip()

        if not user_text or not assistant_text:
            return

        with self._lock:
            self.turns.append(
                {
                    "user": user_text,
                    "assistant": assistant_text,
                }
            )

            if self.max_turns is not None and self.max_turns > 0:
                if len(self.turns) > self.max_turns:
                    self._earlier_turns_discarded = True
                self.turns = self.turns[-self.max_turns:]

    def clear(self) -> None:
        """Clear only this session's conversation history."""
        with self._lock:
            self.turns.clear()
            self._earlier_turns_discarded = False

    def snapshot_with_omission(self) -> tuple[list[dict[str, str]], bool]:
        """Atomically capture selected turns and whether earlier turns were omitted."""
        with self._lock:
            turns = [dict(turn) for turn in self.turns]
            max_turns = self.max_turns
            omitted = self._earlier_turns_discarded
        if max_turns is not None and max_turns > 0 and len(turns) > max_turns:
            turns = turns[-max_turns:]
            omitted = True
        return turns, omitted

    def snapshot(self) -> list[dict[str, str]]:
        return self.snapshot_with_omission()[0]

    def format_history_snapshot(self, turns: list[dict[str, str]]) -> tuple[str, int]:
        """Format selected turns and count turns with any text in the result."""
        if not turns:
            return "", 0
        blocks = [f"Turn {i}\nUser: {turn['user']}\nAssistant: {turn['assistant']}"
                  for i, turn in enumerate(turns, 1)]
        history = "\n\n".join(blocks)
        if self.max_chars is None or self.max_chars <= 0 or len(history) <= self.max_chars:
            return history, len(blocks)
        cutoff = len(history) - self.max_chars
        offset = 0
        included_turns = 0
        for block in blocks:
            if offset + len(block) > cutoff:
                included_turns += 1
            offset += len(block) + 2
        return "[Conversation history truncated to most recent characters]\n" + history[cutoff:], included_turns

    def format_history(self, turns: list[dict[str, str]] | None = None) -> str:
        history, _ = self.format_history_snapshot(self.snapshot() if turns is None else turns)
        return history

    def build_contextual_user_query(self, current_user_query: str, history: str | None = None,
                                    *, earlier_omitted: bool | None = None) -> str:
        from app.conversation_context import contextual_user_query
        if history is None:
            turns, snapshot_omitted = self.snapshot_with_omission()
            history, _ = self.format_history_snapshot(turns)
            if earlier_omitted is None:
                earlier_omitted = snapshot_omitted
        if history.startswith("[Conversation history truncated to most recent characters]\n"):
            earlier_omitted = True
        return contextual_user_query(current_user_query, history, earlier_omitted=bool(earlier_omitted))

    def stats(self) -> dict:
        history = self.format_history()
        turns_count = len(self.snapshot())

        return {
            "turns": turns_count,
            "chars": len(history),
            "approx_words": len(history.split()),
        }

def start_terminal_dots(message: str = "Preparing your explanation"):
    """
    Show animated dots in terminal until stop_event is set.
    Returns (stop_event, thread).
    """
    stop_event = threading.Event()

    def _worker():
        for dots in itertools.cycle(["", ".", "..", "..."]):
            if stop_event.is_set():
                break
            sys.stdout.write("\r" + message + dots + "   ")
            sys.stdout.flush()
            time.sleep(0.4)

        # clear the line when stopping
        sys.stdout.write("\r" + " " * (len(message) + 6) + "\r")
        sys.stdout.flush()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return stop_event, t
# ---------------- LLM ----------------
def build_llm(args):
    if args.llm_backend == "remote":
        if args.llm_model in {"gemma4_e4b_thinking", "bonsai2_9b_thinking", "gemma4_26b_q3", "qwen3_5_9b_q6"}:
            from llm.llmcli.providers.thinking_http import ThinkingHTTPProvider
            provider = ThinkingHTTPProvider(args.llm_server_url, args.llm_read_timeout)
            if not provider.healthcheck():
                raise RuntimeError(f"Remote LLM server not reachable at {args.llm_server_url}")
            return provider
        if not args.llm_server_url:
            raise ValueError("--llm_server_url is required when --llm_backend remote")

        provider = RemoteHTTPProvider(
            base_url=args.llm_server_url,
            connect_timeout=args.llm_connect_timeout,
            read_timeout=args.llm_read_timeout,
        )
        if not provider.healthcheck():
            raise RuntimeError(f"Remote LLM server not reachable at {args.llm_server_url}")
        return provider

    spec = get_model_spec(args.llm_model)

    model_key = args.llm_model.lower()

    temp = 0.2
    top_p = 0.9
    n_ctx = 2048

    if "qwen" in model_key:
        temp = 0.6
        top_p = 0.95

    elif "ministral" in model_key:
        temp = 0.3
        top_p = 0.9
        n_ctx = 4096

    elif "gemma" in model_key:
        temp = 1.0
        top_p = 0.95
        n_ctx = 4096

    return LlamaCppProvider(
    model_path=spec.gguf_path,
    chat_format=spec.chat_format,
    system_prompt=spec.system_prompt,
    n_ctx=n_ctx,
    n_threads=12,
    n_gpu_layers=-1,
    n_batch=512,
    n_ubatch=512,
    flash_attn=True,
    offload_kqv=True,
    max_new_tokens=360,
    temperature=temp,
    top_p=top_p,
    seed=0,
)
# ---------------- LLMJudge ----------------
def build_judge_llm(model_key: str) -> LlamaCppProvider:
    spec = get_model_spec(model_key)
    return LlamaCppProvider(
        model_path=spec.gguf_path,
        chat_format=spec.chat_format,
        system_prompt="You are a strict educational judge that outputs JSON only.",
        n_ctx=2048,
        n_threads=8,
        n_gpu_layers=-1,
        max_new_tokens=180,
        temperature=0.0,
        top_p=0.9,
        seed=0,
    )

# ---------------- Helpers ----------------
def drain_queue(q: "queue.Queue[tuple[bytes, float]]") -> int:
    n = 0
    try:
        while True:
            q.get_nowait()
            n += 1
    except queue.Empty:
        return n


# ---------------- Strict Built-in Barge-in Policy ----------------
# This is NOT user-configurable.
# The system must always allow real user interruption,
# but must not interrupt itself from its own TTS echo.

STRICT_BARGE_IN_MIN_WORDS = 3
STRICT_BARGE_IN_ECHO_OVERLAP = 0.55

# For backend microphone mode, raw RMS is not reliable enough to stop TTS.
# The professional path is frontend/browser AEC or a real backend AEC pipeline.
ALLOW_RAW_BACKEND_RMS_BARGE_IN = False
# ---------------- Runtime Configuration ----------------

ALLOWED_LLM_MODELS = {
    "llama3_8b_q4",
    "gemma4_26b_q3",
    "qwen3_5_9b_q6",
}

ALLOWED_TEACHING_STYLES = {
    "socratic",
    "adaptive",
    "inquiry",
    "collaborative",
}


def _safe_int(value, default: int, min_value: int = 0, max_value: int | None = None) -> int:
    try:
        out = int(value)
    except Exception:
        out = default

    out = max(min_value, out)

    if max_value is not None:
        out = min(out, max_value)

    return out


def apply_runtime_config(base_args, config: dict | None):
    """
    Create a per-request copy of argparse args and apply frontend overrides.

    This does not mutate the global startup args.
    It is safe to call for every websocket request.
    """
    runtime_args = copy.copy(base_args)

    if not isinstance(config, dict):
        return runtime_args

    llm_model = config.get("llm_model")
    if llm_model in ALLOWED_LLM_MODELS:
        runtime_args.llm_model = llm_model

    tts_backend = config.get("tts_backend")
    if tts_backend in speech_models():
        runtime_args.tts_backend = tts_backend

    teaching_style = config.get("teaching_style")
    if teaching_style in ALLOWED_TEACHING_STYLES:
        runtime_args.teaching_style = teaching_style

    if "rag" in config:
        runtime_args.rag = bool(config.get("rag"))

    runtime_args.rag_top_k = _safe_int(
        config.get("rag_top_k", getattr(runtime_args, "rag_top_k", 3)),
        default=getattr(runtime_args, "rag_top_k", 3) or 3,
        min_value=1,
        max_value=10,
    )

    if "conversation_context" in config:
        runtime_args.conversation_context = bool(config.get("conversation_context"))

    runtime_args.conversation_max_turns = _safe_int(
        config.get("conversation_max_turns", getattr(runtime_args, "conversation_max_turns", 0)),
        default=getattr(runtime_args, "conversation_max_turns", 0),
        min_value=0,
        max_value=50,
    )

    return runtime_args


def effective_config_payload(args) -> dict:
    """
    Configuration confirmation sent back to frontend.
    This is useful for proving that frontend config was actually applied.
    """
    from prompts.teaching_profiles import profile_metadata
    prompt_info = profile_metadata(getattr(args, "teaching_style", None) or "socratic",
                                   getattr(args, "teaching_prompt", None))
    return {
        "llm_model": getattr(args, "llm_model", None),
        "reasoning_budget_tokens": getattr(args, "reasoning_budget_tokens", None),
        "llm_backend": getattr(args, "llm_backend", None),
        "llm_server_url": getattr(args, "llm_server_url", None),
        "tts_backend": getattr(args, "tts_backend", None),
        "rag": bool(getattr(args, "rag", False)),
        "rag_top_k": getattr(args, "rag_top_k", None),
        "teaching_style": getattr(args, "teaching_style", None),
        "answer_format": "spoken" if getattr(args, "tts_enabled", True) else "written",
        "teaching_prompt_version": PROMPT_SET_VERSION,
        "teaching_prompt_custom": prompt_info["custom"],
        "teaching_method_sha256": prompt_info["method_sha256"],
        "conversation_context": bool(getattr(args, "conversation_context", False)),
        "conversation_max_turns": getattr(args, "conversation_max_turns", 0),
    }


def print_effective_config(args) -> None:
    print("\n[EFFECTIVE RUNTIME CONFIG]")
    print(f"  llm_backend          : {getattr(args, 'llm_backend', None)}")
    print(f"  llm_server_url       : {getattr(args, 'llm_server_url', None)}")
    print(f"  llm_model            : {getattr(args, 'llm_model', None)}")
    print(f"  tts_backend          : {getattr(args, 'tts_backend', None)}")
    print(f"  rag                  : {getattr(args, 'rag', None)}")
    print(f"  rag_top_k            : {getattr(args, 'rag_top_k', None)}")
    print(f"  teaching_style       : {getattr(args, 'teaching_style', None)}")
    print(f"  answer_format        : {'spoken' if getattr(args, 'tts_enabled', True) else 'written'}")
    print(f"  teaching_prompt_version: {PROMPT_SET_VERSION}")
    print(f"  conversation_context : {getattr(args, 'conversation_context', None)}")
    print(f"  conversation_max_turns: {getattr(args, 'conversation_max_turns', None)}")


def torch_to_np_tc(wav_torch) -> np.ndarray:
    """
    Convert torch waveform [C, T] or [T] to numpy float32 [T, C].
    """
    w = wav_torch.detach().cpu()
    if w.dim() == 1:
        w = w.unsqueeze(0)
    w = w.transpose(0, 1).contiguous()
    return w.numpy().astype(np.float32, copy=False)
def np_audio_to_pcm16_base64(audio_np: np.ndarray) -> tuple[str, int]:
    """
    Convert float audio [-1, 1] to PCM16 base64 for browser playback.
    Returns base64 string and number of channels.
    """
    if audio_np.ndim == 1:
        audio_np = audio_np[:, None]

    audio_np = np.clip(audio_np, -1.0, 1.0)
    pcm16 = (audio_np * 32767.0).astype(np.int16)

    return base64.b64encode(pcm16.tobytes()).decode("ascii"), audio_np.shape[1]

def frame_rms(frame_bytes: bytes) -> float:
    if not frame_bytes:
        return 0.0
    a = np.frombuffer(frame_bytes, dtype=np.int16)
    if a.size == 0:
        return 0.0
    a = a.astype(np.float32)
    return float(np.sqrt(np.mean(a * a) + 1e-12))

def normalize_words_for_echo_check(text: str) -> list[str]:
    """
    Normalize text for comparing a candidate interruption
    against recently spoken assistant chunks.
    """
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [w for w in text.split() if len(w) > 1]


def is_likely_assistant_echo(
    candidate_text: str,
    spoken_chunks: list[str],
    *,
    min_words: int = STRICT_BARGE_IN_MIN_WORDS,
    overlap_threshold: float = STRICT_BARGE_IN_ECHO_OVERLAP,
) -> bool:
    """
    Reject barge-in if the recognized text mostly matches what the assistant
    was just speaking.

    Example:
      assistant said: "Decision trees split data based on attributes..."
      microphone hears: "decision trees split data..."
      -> reject as assistant echo.
    """
    candidate_words = normalize_words_for_echo_check(candidate_text)
    spoken_words = set(normalize_words_for_echo_check(" ".join(spoken_chunks)))

    if len(candidate_words) < min_words:
        return True

    if not spoken_words:
        return False

    overlap = sum(1 for w in candidate_words if w in spoken_words) / max(1, len(candidate_words))
    return overlap >= overlap_threshold


def is_valid_barge_in_text(candidate_text: str, spoken_chunks: list[str]) -> bool:
    """
    Single strict validation gate for all interruption text.
    This should be used for frontend barge-in and backend interruption STT.
    """
    candidate_text = (candidate_text or "").strip()
    if not candidate_text:
        return False

    if is_likely_assistant_echo(candidate_text, spoken_chunks):
        print(f"[BARGE-IN FILTER] Rejected assistant echo: {candidate_text}")
        print("[BARGE-IN FILTER] Recently spoken chunks:")
        for i, ch in enumerate(spoken_chunks, 1):
            print(f"  {i}. {ch}")
        return False

    return True



class PlaybackControl:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.audio_out = None
        self.interrupted = threading.Event()
        self.finished_chunks = deque(maxlen=3)
        self.current_chunk = None
        self.current_chunk_started_at = 0.0
        self.interrupt_snapshot = []

        # Speaker-safe mode state
        self.tts_started_at = 0.0
        self.tts_active = threading.Event()

    def attach_audio_out(self, audio_out) -> None:
        with self._lock:
            self.audio_out = audio_out

    def clear_audio_out(self) -> None:
        with self._lock:
            self.audio_out = None

    def reset_interrupt(self) -> None:
        self.interrupted.clear()

    def mark_tts_started(self) -> None:
        self.tts_started_at = perf_counter()
        self.tts_active.set()

    def mark_tts_stopped(self) -> None:
        self.tts_active.clear()

    def seconds_since_tts_start(self) -> float:
        if self.tts_started_at <= 0:
            return 999.0
        return perf_counter() - self.tts_started_at

    def stop_now(self) -> None:
        """
        Stop both batch playback (sounddevice) and stream playback (AudioOutput).
        Capture interruption context before clearing playback state.
        """
        self.interrupted.set()

        # Freeze the interruption context immediately:
        self.capture_interrupt_snapshot()

        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

        with self._lock:
            ao = self.audio_out

        if ao is not None:
            try:
                if hasattr(ao, "interrupt"):
                    ao.interrupt()
                else:
                    ao.stop()
            except Exception:
                pass

        self.clear_chunk_tracking()
        self.mark_tts_stopped()

    def mark_chunk_started(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            self.current_chunk = text
            self.current_chunk_started_at = perf_counter()

    def mark_chunk_finished(self) -> None:
        with self._lock:
            if self.current_chunk:
                self.finished_chunks.append(self.current_chunk)
            self.current_chunk = None
            self.current_chunk_started_at = 0.0

    def clear_chunk_tracking(self) -> None:
        with self._lock:
            self.current_chunk = None
            self.current_chunk_started_at = 0.0

    def capture_interrupt_snapshot(self) -> list[str]:
        with self._lock:
            prev_chunk = self.finished_chunks[-1] if self.finished_chunks else None
            curr_chunk = self.current_chunk

            out = []
            if prev_chunk:
                out.append(prev_chunk)
            if curr_chunk:
                out.append(curr_chunk)

            self.interrupt_snapshot = out[:]
            return out[:]

    def get_interrupt_snapshot(self) -> list[str]:
        with self._lock:
            return list(self.interrupt_snapshot)

    def clear_interrupt_snapshot(self) -> None:
        with self._lock:
            self.interrupt_snapshot = []
    def get_interrupt_context(self, n_finished: int = 2) -> list[str]:
        with self._lock:
            out = list(self.finished_chunks)[-n_finished:]
            if self.current_chunk:
                out.append(self.current_chunk)
            return out


def set_tts_state(
    active: bool,
    tts_busy: threading.Event | None,
    drain_after_tts: threading.Event | None,
) -> None:
    """
    Mic mode uses half-duplex gating. File mode passes None and becomes a no-op.
    """
    if active:
        if tts_busy is not None:
            tts_busy.set()
    else:
        if tts_busy is not None:
            tts_busy.clear()
        if drain_after_tts is not None:
            drain_after_tts.set()


def build_interrupt_user_query(interruption_text: str, interrupted_chunks: list[str]) -> str:
    interrupted_chunks = [c.strip() for c in interrupted_chunks if c and c.strip()]
    if interrupted_chunks:
        chunks_text = "\n".join(f"- {c}" for c in interrupted_chunks)
    else:
        chunks_text = "- (no previous spoken chunks captured)"

    return (
        "The user interrupted the assistant.\n\n"
        "Assistant text displayed before interruption (may be incomplete):\n"
        f"{chunks_text}\n\n"
        "User interruption text:\n"
        f"{interruption_text.strip()}\n\n"
        "Answer the user's interruption directly. Do not invent what was discussed earlier."
    )


def build_evaluation_metadata(
    args,
    *,
    retriever,
    retrieved_ids,
    response_status: str,
    interruption_text: str | None,
    playback: PlaybackControl,
) -> dict:
    return {
        "response_status": response_status,

        # Model provenance
        "generator_model": getattr(args, "llm_model", None),
        "generator_backend": getattr(args, "llm_backend", None),
        "generator_server_url": getattr(args, "llm_server_url", None),

        # Runtime configuration
        "mode": getattr(args, "mode", None),
        "teaching_style": getattr(args, "teaching_style", None),
        "stt_backend": getattr(args, "stt_backend", None),
        "tts_backend": getattr(args, "tts_backend", None) or TTS_BACKEND,

        # Retrieval configuration
        "rag_enabled": retriever is not None,
        "rag_top_k": getattr(args, "rag_top_k", None),
        "retrieved_count": len(retrieved_ids),

        # Interruption information
        "is_interrupt_response": interruption_text is not None,
        "spoken_chunks_at_stop": (
            playback.get_interrupt_snapshot()
            if response_status == "interrupted"
            else []
        ),

        # Conversation configuration
        "conversation_context_enabled": bool(
            getattr(args, "conversation_context", False)
        ),
    }


def run_llm_tts_pipeline(
    *,
    transcript: str,
    stt_time: float,
    total_timer: Timer,
    llm: LlamaCppProvider,
    tts_engine: BaseTTSEngine | None,
    retriever: RagRetriever | None,
    args,
    playback: PlaybackControl,
    pipeline_active: threading.Event,
    judge: LocalLLMJudge | None,
    evaluation_sink=None,
    conversation_id: str | None = None,
    conversation_memory: ConversationMemory | None = None,
    event_cb=None,
    tts_busy: threading.Event | None = None,
    drain_after_tts: threading.Event | None = None,
    interruption_text: str | None = None,
    interrupted_chunks: list[str] | None = None,
    request_cancel_event: threading.Event | None = None,
    evaluation_turn_id: str | None = None,
    word_aligner=None,
    streaming_caption_model=None,
    defer_browser_memory=False,
) -> None:
    """
    Shared post-STT pipeline for both mic mode and file mode:
      transcript -> (RAG) -> prompt -> LLM -> TTS

    For interruption mode:
      interruption_text + last spoken chunks -> (RAG) -> prompt -> LLM -> TTS
    """
    evaluation_turn_id = evaluation_turn_id or f"tutor-{uuid.uuid4().hex}"
    evaluation_conversation_id = conversation_id or f"cli-{uuid.uuid4().hex}"
    playback.reset_interrupt()
    # Preserve a stop request received before this worker acquired the lock.
    if request_cancel_event is not None and request_cancel_event.is_set():
        playback.interrupted.set()
        return
    playback.clear_interrupt_snapshot()

    # Give streaming TTS engines access to the interruption flag.
    # Qwen uses this to close its WebSocket stream immediately during barge-in.
    # A cached HTTP engine can be shared across browser sessions. Give each
    # turn its own cancellation state before attaching the playback event.
    if callable(getattr(tts_engine, "for_request", None)):
        tts_engine = tts_engine.for_request()
    if hasattr(tts_engine, "set_cancel_event"):
        tts_engine.set_cancel_event(playback.interrupted)

    def emit(payload: dict) -> None:
        if event_cb is None:
            return
        try:
            if payload.get("type") in {"metrics", "llm_chunk"}:
                payload = {**payload, "turn_id": evaluation_turn_id}
            event_cb(payload)
        except Exception:
            pass

    tts_enabled = getattr(args, "tts_enabled", True)
    emit({"type": "tutor_turn_started", "turn_id": evaluation_turn_id,
          "delivery_mode": "audio" if tts_enabled else "text",
          "model": getattr(args, "llm_model", None)})
    if stt_time > 0:
        emit({"type": "metrics", "data": {"stt": stt_time, "sttBackend": getattr(args, "stt_backend", None)}})
    print_effective_config(args)
    emit({
        "type": "config_applied",
        "data": effective_config_payload(args),
    })
    if stt_time > 0:
        print(f"[STT] {transcript}")
        print(f"[STT Full Transcription Latency] {stt_time:.3f}s")
    else:
        print(f"[TEXT] {transcript}")

    if not transcript:
        print("[INFO] Empty transcript.")
        return

    if len(transcript.split()) < args.min_words:
        print("[STT] Ignored short utterance")
        return

    is_interrupt = interruption_text is not None
    retrieval_query = interruption_text.strip() if is_interrupt else transcript.strip()
    # Keep the existing follow-up retriever and use only turns that are
    # actually visible after the conversation's history limits are applied.
    previous_turns = []
    history_omitted = False
    history = ""
    history_turn_count = 0
    context_enabled = getattr(args, "conversation_context", False) and conversation_memory is not None
    retrieval_anchored = False
    if context_enabled:
        previous_turns, history_omitted = conversation_memory.snapshot_with_omission()
        history, history_turn_count = conversation_memory.format_history_snapshot(previous_turns)
        if not is_interrupt:
            from app.followup_retrieval import followup_retrieval_query
            visible_turns = [
                turn for index, turn in enumerate(previous_turns, 1)
                if f'Turn {index}\nUser: {str(turn.get("user") or "").strip()}\nAssistant:' in history
            ]
            contextual_query = followup_retrieval_query(retrieval_query, visible_turns)
            retrieval_anchored = contextual_query != retrieval_query
            retrieval_query = contextual_query
    emit({"type": "stage", "value": "retrieving" if retriever is not None else "thinking"})
    # ---------------- RAG ----------------
    rag_time = 0.0
    context = ""
    retrieved_ids = []
    retrieval_status = 'ready'
    if retriever is not None:
        rag_timer = Timer()
        hits = retriever.retrieve(retrieval_query, top_k=args.rag_top_k)
        context = retriever.format_context(hits)
        retrieval_status = getattr(hits, 'support_status', 'ready')
        rag_time = rag_timer.elapsed()
        
        print(f"\n[RAG]")
        print(f"  latency : {rag_time:.3f}s")
        print(f"  top_k   : {len(hits)}")
        print(f"  follow-up anchored : {retrieval_anchored}")
        print(f"  retrieval status : {retrieval_status}")
        print(f"  reviewed table supplied : {'[Reviewed PDF table transcription:' in context}")
        print(f"  retrieved:")

        for i, h in enumerate(hits, 1):
            chunk_id = getattr(h, "chunk_id", None)
            slide_id = getattr(h, "slide_id", None)
            score = getattr(h, "score", None)
            id_value = chunk_id or slide_id or "unknown"
            retrieved_ids.append(id_value)
            if score is not None:
                print(f"    {i}. id={id_value} | score={score:.4f}")
            else:
                print(f"    {i}. id={id_value}")
        # Emit once, including an empty list when nothing was retrieved.
        emit({
            "type": "sources",
            **({"status": retrieval_status} if retrieval_status == "low_support" else {}),
            "data": [
                {
                    "id": str(getattr(h, "chunk_id", None) or getattr(h, "slide_id", None) or f"source_{i}"),
                    "title": str(getattr(h, "title", None) or getattr(h, "slide_id", None) or "Retrieved source"),
                    "subtitle": f"Result {i}",
                    "snippet": str(getattr(h, "text", ""))[:220],
                    "score": float(h.score) if getattr(h, "score", None) is not None else None,
                    "score_kind": getattr(h, "score_kind", "cosine"),
                    "selection_reason": getattr(h, "selection_reason", ""),
                    "source_pdf": getattr(h, "source_pdf", ""),
                    "pdf_page": getattr(h, "slide_number", None),
                    "overlay_pages": list(getattr(h, "overlay_pages", ())),
                    "used_in_context": f"[{getattr(h, 'slide_id', '')} | " in context,
                }
                for i, h in enumerate(hits, 1)
            ],
        })
        # A valid retrieval that returns no hits still has a measured latency.
        emit({"type": "metrics", "data": {"ragLatency": rag_time, "ragFollowupAnchored": retrieval_anchored}})

        if args.rag_print_context:
            if args.rag_context_chars == 0:
                preview = context
            else:
                preview = context[: args.rag_context_chars]
                if len(context) > args.rag_context_chars:
                    preview += "\n\n... [truncated]"
            print("\n[RAG Context -> LLM]\n" + preview + "\n")

    # Build final user query for LLM
    if is_interrupt:
        final_user_query = build_interrupt_user_query(
            interruption_text=interruption_text,
            interrupted_chunks=interrupted_chunks or [],
        )
    else:
        final_user_query = transcript

    # ---------------- Conversation Context ----------------
    # The LLM receives the same history snapshot used for retrieval.
    # The synthetic interruption wrapper is an instruction, not something the
    # student said. Never persist it as a user message in later turns.
    raw_current_user_query = transcript
    history_snapshot = ()
    if context_enabled:
        history_snapshot = tuple(msg for turn in previous_turns for msg in (
            {"role": "user", "content": turn["user"]},
            {"role": "assistant", "content": turn["assistant"]},
        ))
        final_user_query = conversation_memory.build_contextual_user_query(
            current_user_query=final_user_query, history=history, earlier_omitted=history_omitted
        )

        print("\n[CONVERSATION CONTEXT]")
        print("  enabled           : True")
        print(f"  previous turns    : {history_turn_count}")
        print(f"  history chars     : {len(history)}")
        print(f"  history words     : {len(history.split())}")
        print(f"  final query chars : {len(final_user_query)}")
        if getattr(args, "conversation_print_context", False):
            print("\n[CONVERSATION HISTORY -> LLM]")
            print(history)
            print("")
    else:
        print("\n[CONVERSATION CONTEXT]")
        print("  enabled           : False")

    # These describe the history sent on this request, not memory after the answer.
    emit({"type": "metrics", "data": {
        "conversationTurns": history_turn_count,
        "conversationChars": len(history),
    }})

    # The retrieval query contains the current student message and, for an
    # elliptical follow-up, at most one previous visible student message. Do
    # not let retrieved snippets or an assistant-invented example select the
    # example style on the student's behalf.
    from app.example_context import example_context
    example_mode = example_context(retrieval_query)
    llm_prompt = compose_prompt(
        style=args.teaching_style,
        user_query=final_user_query,
        context=context if retriever is not None else None,
        example_context=example_mode,
        teaching_prompt=getattr(args, "teaching_prompt", None),
        output_mode="spoken" if tts_enabled else "written",
        **({"retrieval_status": retrieval_status} if retrieval_status == "low_support" else {}),
    )
    print(f"[TEACHING] example context: {example_mode}")
    emit({
        "type": "metrics",
        "data": {
            "promptChars": len(llm_prompt),
            "promptWords": len(llm_prompt.split()),
        },
    })
    print("\n[PROMPT SIZE]")
    print(f"  prompt chars      : {len(llm_prompt)}")
    print(f"  prompt words      : {len(llm_prompt.split())}")
    print("\n[LLM PROMPT STATS]")
    print(f"  prompt_chars : {len(llm_prompt)}")
    preview = llm_prompt[:1200]
    if len(llm_prompt) > 1200:
        preview += "\n... [truncated]"
    print("[LLM PROMPT PREVIEW]")
    print(preview)
    if is_interrupt:
        print("\n[INTERRUPTION -> LLM]")
        print("Interruption text:")
        print(interruption_text)
        print("\nLast spoken chunks:")
        if interrupted_chunks:
            for i, ch in enumerate(interrupted_chunks, 1):
                print(f"  {i}. {ch}")
        else:
            print("  (none)")
        print("\n[FINAL PROMPT SENT TO LLM]")
        print(llm_prompt)
        print("")

    def offer_evaluation_candidate(answer: str, *, generation_completed: bool, response_status: str):
        if evaluation_sink is None or not answer.strip():
            return
        answer_representation = "model_output"
        if not tts_enabled and getattr(args, "browser_audio", False):
            from app.presentation_text import project_visible_text
            answer = project_visible_text(answer, visual_rendered=True)
            answer_representation = "rendered_text_projection"
        # Evaluation of browser audio is deferred until an independent
        # browser_audio_finished acknowledgement; no scoring here.
        from judge.runtime_bridge_v1 import Candidate
        from judge.runtime_contract_v1 import digest_text
        candidate = Candidate(
            turn_id=evaluation_turn_id,
            conversation_id=evaluation_conversation_id,
            question=transcript,
            answer=answer,
            history=history_snapshot,
            rag_context=context,  # Exact RAG context passed to the prompt.
            tutor_model=str(getattr(args, "llm_model", "unknown")),
            tutor_prompt_sha256=digest_text(llm_prompt),
            teaching_style=str(args.teaching_style),
            generation_completed=generation_completed,
            answer_representation=answer_representation,
        )
        try:
            legacy_payload = None
            if not tts_enabled and judge is not None and response_status == "completed":
                legacy_payload = dict(
                    turn_id=evaluation_turn_id, question=transcript, answer=answer,
                    teaching_style=args.teaching_style, context=context, retrieved_ids=retrieved_ids,
                    interruption_text=interruption_text, interrupted_chunks=interrupted_chunks or [],
                    metadata=build_evaluation_metadata(args, retriever=retriever, retrieved_ids=retrieved_ids,
                        response_status=response_status, interruption_text=interruption_text, playback=playback),
                )
            if legacy_payload is None:
                evaluation_sink(candidate, response_status)
            else:
                evaluation_sink(candidate, response_status, legacy_payload)
        except Exception as exc:
            print(f"[JUDGE V1] Candidate submission failed: {type(exc).__name__}: {exc}")

    # ---------------- Mode A: batch ----------------
    if args.mode == "batch":
        llm_timer = Timer()
        llm_res = llm.generate(llm_prompt)
        answer = (llm_res.text or "").strip()
        if tts_enabled:
            from app.spoken_diagram_filter import SpokenDiagramFilter
            diagram_filter = SpokenDiagramFilter()
            answer = (diagram_filter.feed(answer) + diagram_filter.finish()).strip()

        # ---- LLM AS JUDGE (ASYNC) ----
        
        llm_time = llm_timer.elapsed()

        print("\n[LLM Answer]")
        print(answer)
        print(f"[LLM Latency] {llm_time:.3f}s")

        if not answer:
            print("[INFO] Empty LLM output; nothing to synthesize.")
            return



        out_path = None
        if args.save:
            Path("tts_output").mkdir(exist_ok=True)
            out_path = Path("tts_output") / f"answer_{int(time.time())}.wav"

        req = TTSRequest(
            text=answer,
            request_id=f"tts_{int(time.time())}",
            voice_prompt=Path(args.voice_prompt) if args.voice_prompt else None,
            config=None,
            save_to=out_path,
            play_audio=args.speak,
        )

        if tts_engine.supports_streaming_input():
            raise RuntimeError("Batch mode is not supported with the streaming TTS backend. Use --mode stream-input or switch to --tts_backend chatterbox.")
        response_status = "completed"
        
        set_tts_state(True, tts_busy, drain_after_tts)
        tts_proc_timer = Timer()
        try:
            wav, sr = tts_engine.synthesize(
                text=req.text,
                voice_prompt=req.voice_prompt,
                config=req.config,
                save_to=req.save_to,
            )
            tts_proc_time = tts_proc_timer.elapsed()

            # record full answer as one spoken unit in batch mode
            #playback.record_spoken_chunk(answer)
            playback.mark_chunk_started(answer)
            playback.mark_chunk_finished()


            if req.play_audio:
                try:
                    import sounddevice as sd
                except Exception:
                    sd = None
                if sd is None:
                    print("[TTS] sounddevice not available, skipping playback.")
                else:
                    wav_np = torch_to_np_tc(wav)
                    playback.mark_tts_started()
                    try:
                        sd.play(wav_np, sr)
                        sd.wait()
                    finally:
                        playback.mark_tts_stopped()

                    if playback.interrupted.is_set():
                        print("[INTERRUPT] Batch playback stopped by user speech.")
                        
        finally:
            response_status = (
                "interrupted"
                if playback.interrupted.is_set()
                else "completed"
            )

            spoken_chunks_at_stop = (
                playback.get_interrupt_snapshot()
                if response_status == "interrupted"
                else []
            )

            pipeline_active.clear()
            set_tts_state(False, tts_busy, drain_after_tts)
        # Store the batch turn only after playback status is known.
        if (
            answer
            and getattr(args, "conversation_context", False)
            and conversation_memory is not None
        ):
            if response_status == "completed":
                memory_answer = answer
            else:
                memory_answer = (
                    "[The assistant response was interrupted by the user "
                    "during audio playback. The exact spoken stopping point "
                    "is unavailable in batch mode.]"
                )

            conversation_memory.add_turn(
                user_text=raw_current_user_query,
                assistant_text=memory_answer,
            )

            memory_stats_after = conversation_memory.stats()
            print("\n[CONVERSATION MEMORY UPDATED]")
            print(f"  stored turns      : {memory_stats_after['turns']}")
            print(f"  history chars     : {memory_stats_after['chars']}")
            print(f"  history words     : {memory_stats_after['approx_words']}")
            print(f"  response status   : {response_status}")
        # Queue batch evaluation after playback status is known.
        if answer and judge is not None:
            task_id = judge.judge_and_log_async(
                turn_id=evaluation_turn_id,
                question=transcript,
                answer=answer,
                teaching_style=args.teaching_style,
                context=context,
                retrieved_ids=retrieved_ids,
                interruption_text=interruption_text,
                interrupted_chunks=interrupted_chunks or [],
                metadata=build_evaluation_metadata(
                    args,
                    retriever=retriever,
                    retrieved_ids=retrieved_ids,
                    response_status=response_status,
                    interruption_text=interruption_text,
                    playback=playback,
                ),
            )

            if task_id is None:
                print(
                    "[JUDGE] Batch evaluation was not queued:",
                    judge.last_submit_error,
                )
            else:
                print(
                    f"[JUDGE] Batch evaluation queued: {task_id} "
                    f"(status={response_status})"
                )
        offer_evaluation_candidate(answer, generation_completed=True, response_status=response_status)
        total_time = total_timer.elapsed()
        print(f"[TTS Proc Latency] {tts_proc_time:.3f}s  (playback excluded)")
        print(
            "\n[TIMING SUMMARY]\n"
            f"  STT        : {stt_time:.3f} s\n"
            f"  RAG        : {rag_time:.3f} s\n"
            f"  LLM        : {llm_time:.3f} s\n"
            f"  TTS(proc)  : {tts_proc_time:.3f} s\n"
            f"  -----------------------------\n"
            f"  TOTAL      : {total_time:.3f} s\n"
        )
        return



    # ---------------- Mode B: streaming ----------------
    print(f"\n[MODE] {args.mode}")
    emit({"type": "stage", "value": "thinking"})
    dots_stop_event, dots_thread = start_terminal_dots("Preparing your explanation")
    dots_stopped = False

    audio_prebuffer = []
    audio_prebuffer_seconds = 0.0
    playback_started = False
    #prebuffer_target_seconds = 0.35 if args.mode == "stream-input" else 0.2
    prebuffer_target_seconds = 0.35 
    full_answer_parts = []
    llm_first_text_t = None
    first_audio_t = None
    llm_stream_done_t = None
    
    first_chunk_sent_to_tts_t = None
    first_tts_synth_start_t = None
    tts_play_start_t = None
    first_tts_actual_playback_t = None

    #chunk_cfg = ChunkerConfig(
    #    first_max_chars=args.chunk_first,
    #    mid_max_chars=args.chunk_mid,
    #    later_max_chars=args.chunk_later,
    #    max_wait_s=args.chunk_wait,
    #    min_chars_timer=120,
    #    min_chars_sentence=80,
    #)

    #chunk_cfg = ChunkerConfig(
    #first_max_chars=args.chunk_first,
    #mid_max_chars=args.chunk_mid,
    #later_max_chars=args.chunk_later,
    #max_wait_s=args.chunk_wait,
    #min_chars_timer=140,
    #min_chars_sentence=100,
    #)
    #chunker = TextChunker(chunk_cfg)
    
    # Whole-segment playback can leave the browser waiting for a long second
    # phrase. This only changes Qwen when its segment buffering is enabled.
    buffered_qwen = (
        getattr(args, "browser_audio", False)
        and getattr(args, "tts_backend", "") == "qwen3"
        and bool(getattr(tts_engine, "buffer_segment_playback", False))
    )
    # Offline Chatterbox and fully buffered CPU Voxtral cannot play until a
    # segment finishes. Start with a shorter natural phrase to reduce the
    # wait, while keeping later segments large enough for useful prosody.
    tts_selection = getattr(args, "tts_backend", "")
    short_first_phrase = (getattr(args, "browser_audio", False) and (
        tts_selection in {"chatterbox", "chatterbox_stream"} or
        (tts_selection == "voxtral" and bool(getattr(tts_engine, "buffer_segment_playback", False)))
    ))
    breeze_first = getattr(args, "browser_audio", False) and tts_selection == "breeze2"
    # Preserve the fast first phrase; give later Qwen CUDA phrases more
    # context. CPU and buffered routes retain their shorter thresholds.
    qwen_cuda = (getattr(args, "browser_audio", False) and tts_selection == "qwen3"
                 and getattr(tts_engine, "_server_backend", None) == "cuda"
                 and getattr(getattr(tts_engine, "cfg", None), "mode", None) == "streaming"
                 and not buffered_qwen)
    chunk_cfg = ProsodyChunkerConfig(
        first_target_chars=(min(args.chunk_first, 42) if breeze_first else
                            min(args.chunk_first, 50) if short_first_phrase else args.chunk_first),
        later_target_chars=min(args.chunk_mid, 90) if buffered_qwen else args.chunk_mid,
        min_sentence_chars=75 if qwen_cuda else 45,
        min_comma_chars=95 if qwen_cuda else 60,
        first_min_sentence_chars=(24 if breeze_first else 20 if short_first_phrase else 28) if getattr(args, "browser_audio", False) else None,
        first_min_comma_chars=(38 if breeze_first else 40 if short_first_phrase else 50) if getattr(args, "browser_audio", False) else None,
        # Prepare the second aligned phrase while the first is playing.
        second_target_chars=(75 if buffered_qwen else 110) if getattr(args, "browser_audio", False) else None,
        second_max_chars=(95 if buffered_qwen else 150) if getattr(args, "browser_audio", False) else None,
        max_chars=min(args.chunk_later, 110) if buffered_qwen else args.chunk_later,
        max_wait_s=args.chunk_wait,
        first_max_wait_s=min(args.chunk_wait, 0.20) if breeze_first else None,
    )
    chunker = ProsodyChunker(chunk_cfg)
    
    audio_out = None
    crossfader = None
    llm_request_start_t = None
    llm_first_text_t = None
    llm_stream_done_t = None
    thinking_time_s = None
    thinking_gap_s = None

    def record_thinking_time(seconds):
        nonlocal thinking_time_s
        thinking_time_s = seconds

    def record_thinking_gap(seconds):
        nonlocal thinking_gap_s
        thinking_gap_s = seconds

    def preview_thinking_time(seconds):
        if not playback.interrupted.is_set():
            emit({"type": "thinking_preview", "turn_id": evaluation_turn_id, "seconds": seconds})

    last_answer_progress_t = None

    def emit_answer_progress(now, force=False):
        nonlocal last_answer_progress_t
        if llm_first_text_t is None or playback.interrupted.is_set():
            return
        if force or last_answer_progress_t is None or now - last_answer_progress_t >= 0.25:
            emit({"type": "llm_answer_progress", "turn_id": evaluation_turn_id,
                  "seconds": max(0.0, now - llm_first_text_t)})
            last_answer_progress_t = now

    tts_proc_total = 0.0
    tts_request_count = 0
    word_alignment_total = 0.0
    chunks_count = 0
    audio_chunk_count = 0
    first_audio_t = None
    generation_truncated = False

    def align_segment(text, audio, sample_rate):
        nonlocal word_alignment_total
        started = perf_counter()
        try:
            try:
                return word_aligner(text, audio, sample_rate)
            except Exception as exc:
                from app.word_alignment import WordAlignmentError
                if not isinstance(exc, WordAlignmentError):
                    raise
                # Keep the answer audible and complete. Do not invent word
                # timestamps; the browser shows this text after the audio.
                print(f"[WORD ALIGNMENT WARNING] {type(exc).__name__}: {exc}", flush=True)
                emit({"type": "alignment_warning", "turn_id": evaluation_turn_id})
                return None
        finally:
            word_alignment_total += perf_counter() - started

    def log_text_chunk(text):
        if getattr(args, "browser_audio", False):
            # The browser reveals the words in time with audio. Do not print
            # the entire answer early in the server console as a side effect.
            print(f"\n[TTS SEGMENT {chunks_count}] chars={len(text)}", flush=True)
        else:
            print(f"\n[TEXT CHUNK {chunks_count}] {text}", flush=True)

    def preserve_truncated_stream(stream):
        """Finish delivery of generated text without claiming it is complete."""
        nonlocal generation_truncated
        from llm.llmcli.providers.base import GenerationLengthLimitError
        try:
            yield from stream
        except GenerationLengthLimitError:
            if playback.interrupted.is_set():
                return
            generation_truncated = True
            print("[LLM] Generation reached a length limit; preserving the partial answer.", flush=True)
            emit({"type": "generation_truncated", "turn_id": evaluation_turn_id})

    def without_spoken_diagrams(stream, *, timed=False):
        matrix_filter = None
        if tts_enabled:
            from app.spoken_diagram_filter import SpokenDiagramFilter
            diagram_filter = SpokenDiagramFilter()
        else:
            from app.worked_examples import WorkedExampleFilter, MatrixTableFilter
            from prompts.registry import get_style_method
            selected_style = getattr(args, "teaching_style", "socratic")
            selected_prompt = getattr(args, "teaching_prompt", None)
            try:
                custom = selected_prompt is not None and selected_prompt != get_style_method(selected_style)
            except ValueError:
                custom = selected_prompt is not None
            diagram_filter = WorkedExampleFilter(question=transcript, topic_query=retrieval_query,
                style=selected_style, custom=custom, source_requested=example_mode == "source",
                instructions=(selected_prompt or "") if custom else "")
            matrix_filter = MatrixTableFilter(question=transcript, topic_query=retrieval_query,
                style=selected_style, custom=custom)
        last_meta = None
        for item in stream:
            piece, meta = item if timed else (item, None)
            if timed:
                last_meta = meta
            clean = diagram_filter.feed(matrix_filter.feed(piece) if matrix_filter is not None else piece)
            if clean:
                yield (clean, meta) if timed else clean
        if not playback.interrupted.is_set():
            tail = diagram_filter.feed(matrix_filter.finish()) if matrix_filter is not None else ""
            tail += diagram_filter.finish()
            if tail:
                yield (tail, last_meta) if timed else tail
        if tts_enabled and diagram_filter.removed:
            print("[SPEECH] Suppressed a diagram in a spoken answer.", flush=True)
        elif not tts_enabled and diagram_filter.omitted_content:
            print("[WRITTEN] Omitted unverified continuation after a computed example.", flush=True)
        if matrix_filter is not None and matrix_filter.omitted_content:
            print("[WRITTEN] Omitted unverified continuation after a checked matrix.", flush=True)

    def text_event_iter():
        nonlocal llm_first_text_t, llm_stream_done_t, chunks_count
        nonlocal first_chunk_sent_to_tts_t
        nonlocal dots_stopped
        nonlocal llm_request_start_t

        # Prefer provider-side timing if available
        if hasattr(llm, "stream_with_timing"):
            for piece, meta in without_spoken_diagrams(preserve_truncated_stream(llm.stream_with_timing(llm_prompt)), timed=True):
                if llm_request_start_t is None:
                    llm_request_start_t = meta.get("request_start_s", perf_counter())

                if llm_first_text_t is None and piece.strip():
                    llm_first_text_t = meta.get("first_token_s", perf_counter())

                    ttft_s = llm_first_text_t - llm_request_start_t

                    print("\n[LLM FIRST TOKEN]")
                    print(f"  ttft_s : {ttft_s:.3f}")

                    emit({"type": "metrics", "data": {"ttft": ttft_s}})
                    emit({"type": "stage", "value": "streaming"})

                    if not dots_stopped:
                        dots_stop_event.set()
                        dots_thread.join(timeout=0.2)
                        dots_stopped = True

                if playback.interrupted.is_set():
                    return
                emit_answer_progress(perf_counter())
                full_answer_parts.append(piece)
                emit({"type": "llm_chunk", "text": piece})
                if not tts_enabled:
                    continue

                for chunk_text in chunker.feed([piece]):
                    if playback.interrupted.is_set():
                        return

                    if not chunk_text:
                        continue

                    clean_chunk = speech_text(chunk_text)
                    if not clean_chunk:
                        continue

                    chunks_count += 1

                    log_text_chunk(clean_chunk)

                    if first_chunk_sent_to_tts_t is None:
                        first_chunk_sent_to_tts_t = perf_counter()
                    yield StreamingTextChunk(text=clean_chunk + " ", flush=True, is_final=False)

            llm_stream_done_t = perf_counter()
            emit_answer_progress(llm_stream_done_t, force=True)

        else:
            # Fallback if provider-side timing is unavailable.
            # Start timing immediately before the actual LLM stream request.
            llm_request_start_t = perf_counter()

            if hasattr(llm, "stream_with_cancel_metrics"):
                stream = llm.stream_with_cancel_metrics(
                    llm_prompt, playback.interrupted,
                    on_server_metrics=lambda metrics: emit({"type": "metrics", "turn_id": evaluation_turn_id, "data": metrics}),
                    on_wait=lambda seconds: emit({"type": "llm_waiting", "turn_id": evaluation_turn_id, "seconds": seconds}),
                )
            elif hasattr(llm, "stream_with_cancel") and args.llm_model in {"gemma4_e4b_thinking", "bonsai2_9b_thinking", "gemma4_26b_q3", "qwen3_5_9b_q6"}:
                stream = llm.stream_with_cancel(
                    llm_prompt, playback.interrupted,
                    thinking_enabled=getattr(args, "thinking_enabled", True),
                    reasoning_budget_tokens=getattr(args, "reasoning_budget_tokens", None),
                    on_reasoning=lambda text: emit({"type": "thinking_chunk", "turn_id": evaluation_turn_id, "text": text}),
                    on_thinking_time=record_thinking_time,
                    on_thinking_gap=record_thinking_gap,
                    on_thinking_preview=preview_thinking_time,
                    on_server_metrics=lambda metrics: emit({"type": "metrics", "data": metrics}),
                )
            elif hasattr(llm, "stream_with_metrics"):
                stream = llm.stream_with_metrics(
                    llm_prompt, on_server_metrics=lambda metrics: emit({"type": "metrics", "turn_id": evaluation_turn_id, "data": metrics})
                )
            else:
                stream = (llm.stream_with_cancel(llm_prompt, playback.interrupted)
                          if hasattr(llm, "stream_with_cancel") else llm.stream(llm_prompt))
            for piece in without_spoken_diagrams(preserve_truncated_stream(stream)):
                if llm_first_text_t is None and piece.strip():
                    llm_first_text_t = perf_counter()

                    ttft_s = llm_first_text_t - llm_request_start_t

                    print("\n[LLM FIRST TOKEN]")
                    print(f"  ttft_s : {ttft_s:.3f}")

                    emit({"type": "metrics", "data": {"ttft": ttft_s}})
                    emit({"type": "stage", "value": "streaming"})

                    if not dots_stopped:
                        dots_stop_event.set()
                        dots_thread.join(timeout=0.2)
                        dots_stopped = True
                if playback.interrupted.is_set():
                    return
                emit_answer_progress(perf_counter())
                full_answer_parts.append(piece)
                emit({"type": "llm_chunk", "text": piece})
                if not tts_enabled:
                    continue

                for chunk_text in chunker.feed([piece]):
                    if playback.interrupted.is_set():
                        return

                    if not chunk_text:
                        continue

                    clean_chunk = speech_text(chunk_text)
                    if not clean_chunk:
                        continue

                    chunks_count += 1

                    log_text_chunk(clean_chunk)

                    if first_chunk_sent_to_tts_t is None:
                        first_chunk_sent_to_tts_t = perf_counter()
                    yield StreamingTextChunk(text=clean_chunk + " ", flush=True, is_final=False)

            llm_stream_done_t = perf_counter()
            emit_answer_progress(llm_stream_done_t, force=True)

        if not tts_enabled:
            return
        if not playback.interrupted.is_set():
            last = chunker.flush()
            if last:

                clean_last = last.replace("**", "").replace("*", "").strip()

                clean_last = speech_text(last)

                if clean_last:
                    chunks_count += 1
                    log_text_chunk(clean_last)
                    if first_chunk_sent_to_tts_t is None:
                        first_chunk_sent_to_tts_t = perf_counter()
                    yield StreamingTextChunk(text=clean_last + " ", flush=True, is_final=True)
                    return

        yield StreamingTextChunk(text="", flush=True, is_final=True)
    def make_chunk_callbacks(chunk_text: str | None):
        if not chunk_text:
            return None, None

        def _on_start():
            nonlocal first_tts_actual_playback_t, first_chunk_sent_to_tts_t

            if first_tts_actual_playback_t is None:
                first_tts_actual_playback_t = perf_counter()

                if first_chunk_sent_to_tts_t is not None:
                    tts_actual_start_latency_now = (
                        first_tts_actual_playback_t - first_chunk_sent_to_tts_t
                    )

                    print(f"\n[TTS ACTUAL PLAYBACK START]")
                    print(f"  tts_actual_start_latency : {tts_actual_start_latency_now:.3f} s")

                    emit({
                        "type": "metrics",
                        "data": {
                            "ttsFirstChunk": tts_actual_start_latency_now,
                        },
                    })

            playback.mark_chunk_started(chunk_text)

        def _on_end():
            playback.mark_chunk_finished()

        return _on_start, _on_end
    audio_chunk_count = 0

    def enqueue_audio_chunk(chunk_np: np.ndarray, sr: int, chunk_text: str | None = None, word_timings=None, text_sync=None,
                            segment_id=None, sample_offset=None) -> None:
        nonlocal audio_out, crossfader, playback_started, audio_prebuffer_seconds, first_audio_t, audio_chunk_count
        nonlocal tts_play_start_t, first_tts_actual_playback_t
        if playback.interrupted.is_set():
            return
        if len(chunk_np) == 0:
            raise RuntimeError("TTS returned an empty audio chunk")
        if getattr(args, "browser_audio", False):
            audio_chunk_count += 1

            if chunk_text:
                playback.mark_chunk_started(chunk_text)
                playback.mark_chunk_finished()

            if not playback_started:
                playback.mark_tts_started()
                playback_started = True

                if first_audio_t is None:
                    first_audio_t = perf_counter()
                    emit({"type": "stage", "value": "speaking"})
                    emit({
                        "type": "metrics",
                        "data": {"firstAudio": first_audio_t - total_timer.t0},
                    })

                # In browser-audio mode, Python cannot know exact speaker playback start.
                # This records first audio chunk emitted to the browser as the practical
                # "TTS first chunk" latency.
                if first_tts_actual_playback_t is None:
                    first_tts_actual_playback_t = perf_counter()
                    tts_play_start_t = first_tts_actual_playback_t

                    if first_chunk_sent_to_tts_t is not None:
                        emit({
                            "type": "metrics",
                            "data": {
                                "ttsFirstChunk": first_tts_actual_playback_t - first_chunk_sent_to_tts_t,
                            },
                        })

            audio_b64, channels = np_audio_to_pcm16_base64(chunk_np)

            emit({
                "type": "audio_chunk",
                "turn_id": evaluation_turn_id,
                "data": audio_b64,
                "sample_rate": sr,
                "channels": channels,
                # Present only on the first audio packet for this text segment.
                "text": chunk_text,
                "word_timings": word_timings,
                "text_sync": text_sync,
                "segment_id": segment_id,
                "sample_offset": sample_offset,
            })

            return
        audio_chunk_count += 1

        if audio_out is None:
            channels = chunk_np.shape[1] if chunk_np.ndim == 2 else 1
            audio_out = AudioOutput(sr=sr, channels=channels, cfg=AudioOutputConfig())
            audio_out.start()
            playback.attach_audio_out(audio_out)

        if not args.speak:
            return

        chunk_duration_s = len(chunk_np) / sr

        if not playback_started:
            audio_prebuffer.append((chunk_np, chunk_text, chunk_duration_s))
            audio_prebuffer_seconds += chunk_duration_s

            if audio_prebuffer_seconds >= prebuffer_target_seconds:
                playback.mark_tts_started()
                if tts_play_start_t is None:
                    tts_play_start_t = perf_counter()
                for buffered_np, buffered_text, _dur in audio_prebuffer:
                    on_start, on_end = make_chunk_callbacks(buffered_text)
                    audio_out.enqueue(buffered_np, on_start=on_start, on_end=on_end)

                audio_prebuffer.clear()
                audio_prebuffer_seconds = 0.0
                playback_started = True

                if first_audio_t is None:
                    first_audio_t = perf_counter()
                    emit({"type": "stage", "value": "speaking"})
                    emit({
                        "type": "metrics",
                        "data": {"firstAudio": first_audio_t - total_timer.t0},
                    })
        else:
            playback.mark_tts_started()
            on_start, on_end = make_chunk_callbacks(chunk_text)
            audio_out.enqueue(chunk_np, on_start=on_start, on_end=on_end)

            
    response_status = "completed"
    pipeline_failed = False
    if tts_enabled:
        set_tts_state(True, tts_busy, drain_after_tts)
    try:
        if not tts_enabled:
            for _ in text_event_iter():
                pass
        elif args.mode == "stream-input":
            if not tts_engine.supports_streaming_input():
                raise RuntimeError(
                    "Stream-input mode requires a TTS engine that accepts text segments."
                )

            tts_timer = Timer()
            voice_prompt = Path(args.voice_prompt) if args.voice_prompt else None
            # Read model deltas independently while the TTS engine is busy.
            # Bound the queue so long responses cannot grow memory without limit.
            text_events = queue.Queue(maxsize=32)
            producer_done = threading.Event()
            producer_failed = threading.Event()
            worker_done = threading.Event()
            worker_failed = threading.Event()
            worker_errors = []
            synthesis_done = threading.Event()
            aligned_audio_queue = queue.Queue(maxsize=2)
            immediate_audio = getattr(args, "stream_audio_immediately", False)
            align_in_parallel = getattr(args, "browser_audio", False) and word_aligner is not None and not immediate_audio
            caption_worker = None
            if immediate_audio and streaming_caption_model is not None:
                from app.live_captions import LiveCaptionWorker
                caption_worker = LiveCaptionWorker(
                    streaming_caption_model,
                    lambda event: emit({**event, "turn_id": evaluation_turn_id}),
                    playback.interrupted,
                )

            def fail_speech_worker(exc):
                worker_errors.append(exc)
                worker_failed.set()
                playback.interrupted.set()

            def queue_for_alignment(item):
                while not (playback.interrupted.is_set() or worker_failed.is_set() or producer_failed.is_set()):
                    try:
                        aligned_audio_queue.put(item, timeout=0.05)
                        return
                    except queue.Full:
                        continue

            def run_alignment_worker():
                try:
                    while not (playback.interrupted.is_set() or producer_failed.is_set()):
                        try:
                            text, audio, sr = aligned_audio_queue.get(timeout=0.05)
                        except queue.Empty:
                            if synthesis_done.is_set() and aligned_audio_queue.empty():
                                return
                            continue
                        if audio is None:
                            emit({"type": "audio_text", "turn_id": evaluation_turn_id, "text": text})
                            continue
                        timings = align_segment(text, audio, sr)
                        if not playback.interrupted.is_set():
                            if timings is None:
                                enqueue_audio_chunk(audio, sr)
                                emit({"type": "audio_text", "turn_id": evaluation_turn_id, "text": text})
                            else:
                                enqueue_audio_chunk(audio, sr, chunk_text=text, word_timings=timings)
                except Exception as exc:
                    fail_speech_worker(exc)

            def queued_text_events():
                pending = None
                first = True
                # The first fragment must reach synthesis immediately. After
                # that, join text that is already queued only on streaming GPU
                # engines; recheck the backend after any CUDA-to-CPU fallback.
                while not (playback.interrupted.is_set() or producer_failed.is_set()):
                    if pending is not None:
                        item, pending = pending, None
                    else:
                        try:
                            item = text_events.get(timeout=0.05)
                        except queue.Empty:
                            if producer_done.is_set():
                                return
                            continue
                    can_join = (getattr(getattr(tts_engine, "cfg", None), "mode", None) == "streaming"
                                and getattr(tts_engine, "_server_backend", None) == "cuda")
                    if not first and can_join:
                        item, pending = join_ready_fragments(item, text_events)
                    first = False
                    yield item

            def generate_streaming_tts():
                nonlocal tts_proc_total, tts_request_count, first_tts_synth_start_t
                if getattr(args, "browser_audio", False):
                    warned_missing_captions = False
                    # Each web streaming engine accepts one flushed text
                    # segment per request. Associate it with the first PCM
                    # packet to preserve playback-synchronized text.
                    for segment_index, (text_event, queued_at) in enumerate(queued_text_events()):
                        if playback.interrupted.is_set():
                            break
                        text = text_event.text
                        if not text:
                            continue
                        if not any(char.isalnum() for char in text):
                            if align_in_parallel:
                                queue_for_alignment((text, None, None))
                            else:
                                emit({"type": "audio_text", "turn_id": evaluation_turn_id, "text": text})
                            continue
                        first_packet = True
                        audio_parts = []
                        segment_sample_rate = None
                        segment_id = str(segment_index)
                        segment_samples = 0
                        last_caption_samples = 0
                        segment_synth_started = perf_counter()
                        segment_queue_s = max(0.0, segment_synth_started - queued_at)
                        if first_tts_synth_start_t is None:
                            first_tts_synth_start_t = segment_synth_started
                        segment_first_audio_s = None
                        tracker = caption_worker.start(text) if caption_worker is not None else None
                        for chunk_np, sr in tts_engine.stream_text(
                            [text_event], voice_prompt=voice_prompt, config=None,
                        ):
                            if playback.interrupted.is_set():
                                break
                            if first_packet:
                                segment_first_audio_s = perf_counter() - segment_synth_started
                            if immediate_audio:
                                # Qwen already yields playable PCM. Never collect a
                                # whole utterance or run Whisper before releasing it.
                                if segment_sample_rate is not None and segment_sample_rate != sr:
                                    raise RuntimeError("Sample rate changed within a speech segment")
                                segment_sample_rate = sr
                                if first_packet:
                                    if (tts_selection == "breeze2"
                                            and getattr(tts_engine, '_server_backend', None) == "cpu"):
                                        emit({"type": "tts_preparation", "model": "breeze2", "status": "cpu"})
                                    wants_acoustic = getattr(args, "audio_cpp_captions", None) == "acoustic"
                                    prebuffer_s = getattr(tts_engine, "segment_prebuffer_seconds", None)
                                    emit({"type": "audio_segment_start", "turn_id": evaluation_turn_id,
                                          "segment_id": segment_id, "text": text,
                                          "caption_mode": "acoustic" if tracker is not None or wants_acoustic else "segment",
                                          "buffer_until_complete": bool(getattr(tts_engine, "buffer_segment_playback", False) or prebuffer_s),
                                          "buffer_min_seconds": prebuffer_s,
                                          "buffer_max_wait_ms": getattr(tts_engine, "segment_prebuffer_max_wait_ms", None)})
                                    if wants_acoustic and tracker is None and not warned_missing_captions:
                                        warned_missing_captions = True
                                        emit({"type": "alignment_warning", "turn_id": evaluation_turn_id})
                                    playback.mark_chunk_started(text)
                                    playback.mark_chunk_finished()
                                enqueue_audio_chunk(chunk_np, sr, segment_id=segment_id, sample_offset=segment_samples)
                                segment_samples += len(chunk_np)
                                # The audio send ALWAYS precedes caption work.
                                # Bound retained PCM even for a runaway model.
                                if tracker is not None and segment_samples <= 45 * sr:
                                    audio_parts.append(chunk_np)
                                    if segment_samples >= .48 * sr and segment_samples - last_caption_samples >= .32 * sr:
                                        caption_worker.submit(segment_id, tracker, audio_parts, sr)
                                        last_caption_samples = segment_samples
                                elif tracker is not None:
                                    tracker = None
                                    audio_parts.clear()
                            elif word_aligner is not None:
                                if segment_sample_rate is not None and segment_sample_rate != sr:
                                    raise RuntimeError("Sample rate changed within a speech segment")
                                segment_sample_rate = sr
                                audio_parts.append(chunk_np)
                            else:
                                enqueue_audio_chunk(chunk_np, sr, chunk_text=text if first_packet else None)
                            first_packet = False
                        elapsed = perf_counter() - segment_synth_started
                        tts_proc_total += elapsed
                        tts_request_count += 1
                        if first_packet and not playback.interrupted.is_set():
                            raise RuntimeError("TTS returned no audio for a text segment")
                        if immediate_audio and segment_sample_rate and segment_samples:
                            duration = segment_samples / segment_sample_rate
                            print(f"[TTS SYNTHESIS {segment_index + 1}] chars={len(text.strip())} "
                                  f"queue_s={segment_queue_s:.3f} first_s={segment_first_audio_s:.3f} total_s={elapsed:.3f} "
                                  f"audio_s={duration:.3f} rtf={elapsed / duration:.3f}", flush=True)
                        if immediate_audio and not playback.interrupted.is_set():
                            emit({"type": "audio_segment_end", "turn_id": evaluation_turn_id,
                                  "segment_id": segment_id, "total_samples": segment_samples,
                                  "sample_rate": segment_sample_rate})
                            if tracker is not None and audio_parts:
                                caption_worker.submit(segment_id, tracker, audio_parts, segment_sample_rate, final=True)
                        if not immediate_audio and word_aligner is not None and audio_parts and not playback.interrupted.is_set():
                            audio = np.concatenate(audio_parts, axis=0)
                            queue_for_alignment((text, audio, segment_sample_rate))
                else:
                    for chunk_np, sr in tts_engine.stream_text(
                        (event for event, _ in queued_text_events()), voice_prompt=voice_prompt, config=None,
                    ):
                        if playback.interrupted.is_set():
                            break
                        enqueue_audio_chunk(chunk_np, sr)

            def run_streaming_tts():
                try:
                    session_factory = getattr(tts_engine, "streaming_session", None)
                    with session_factory() if callable(session_factory) else nullcontext():
                        generate_streaming_tts()
                except Exception as exc:
                    fail_speech_worker(exc)
                finally:
                    if caption_worker is not None:
                        if playback.interrupted.is_set() or producer_failed.is_set():
                            caption_worker.close()
                        else:
                            caption_worker.finish()
                    synthesis_done.set()
                    worker_done.set()

            alignment_thread = None
            if align_in_parallel:
                alignment_thread = threading.Thread(target=run_alignment_worker, daemon=True)
                alignment_thread.start()
            tts_thread = threading.Thread(target=run_streaming_tts, daemon=True)
            tts_thread.start()
            model_events = text_event_iter()
            try:
                for text_event in model_events:
                    queued_at = perf_counter()
                    while not (playback.interrupted.is_set() or worker_failed.is_set()):
                        if worker_done.is_set():
                            raise RuntimeError("Streaming TTS stopped before text generation finished")
                        try:
                            text_events.put((text_event, queued_at), timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    if playback.interrupted.is_set() or worker_failed.is_set():
                        break
            except BaseException:
                producer_failed.set()
                playback.interrupted.set()
                raise
            finally:
                try:
                    model_events.close()
                finally:
                    producer_done.set()
                    tts_thread.join()
                    if alignment_thread is not None:
                        alignment_thread.join()
            if worker_errors:
                raise RuntimeError(f"Streaming TTS synthesis failed: {worker_errors[0]}") from worker_errors[0]

            # Browser mode sums speech-request wall time, excluding the idle
            # wait for LLM text. It can still include server admission/network
            # and can overlap LLM generation; it is not pure compute time.
            engine_total = getattr(tts_engine, "last_stream_tts_proc_total", None)
            if engine_total is not None:
                tts_proc_total = engine_total
            elif getattr(args, "browser_audio", False):
                if not tts_request_count:
                    tts_proc_total = None
            else:
                tts_proc_total = tts_timer.elapsed()


        else:
            text_chunk_queue = queue.Queue()
            chunk_audio_queue = queue.Queue(maxsize=2)
            chunk_synthesis_done = threading.Event()
            chunk_producer_failed = threading.Event()
            tts_worker_errors = []
            chunk_alignment_errors = []
            tts_worker_failed = threading.Event()
            parallel_chunk_alignment = getattr(args, "browser_audio", False) and word_aligner is not None

            def queue_chunk_audio(item):
                while not (playback.interrupted.is_set() or tts_worker_failed.is_set() or chunk_producer_failed.is_set()):
                    try:
                        chunk_audio_queue.put(item, timeout=0.05)
                        return
                    except queue.Full:
                        continue

            def deliver_chunk_audio(text, audio, sr):
                if audio is None:
                    emit({"type": "audio_text", "turn_id": evaluation_turn_id, "text": text + " "})
                    return
                timings = align_segment(text, audio, sr) if word_aligner is not None else None
                if not playback.interrupted.is_set() and not chunk_producer_failed.is_set():
                    if word_aligner is not None and timings is None:
                        enqueue_audio_chunk(audio, sr)
                        emit({"type": "audio_text", "turn_id": evaluation_turn_id, "text": text + " "})
                    else:
                        enqueue_audio_chunk(audio, sr, chunk_text=text + " ", word_timings=timings)

            def run_chunk_alignment():
                try:
                    while not (playback.interrupted.is_set() or tts_worker_failed.is_set() or chunk_producer_failed.is_set()):
                        try:
                            item = chunk_audio_queue.get(timeout=0.05)
                        except queue.Empty:
                            if chunk_synthesis_done.is_set() and chunk_audio_queue.empty():
                                return
                            continue
                        deliver_chunk_audio(*item)
                except Exception as exc:
                    chunk_alignment_errors.append(exc)
                    tts_worker_failed.set()
                    playback.interrupted.set()

            def tts_worker():
                nonlocal audio_out, crossfader, tts_proc_total, first_audio_t
                nonlocal playback_started, audio_prebuffer_seconds
                nonlocal first_tts_synth_start_t, first_chunk_sent_to_tts_t

                while True:
                    chunk_text = text_chunk_queue.get()
                    if chunk_text is None:
                        text_chunk_queue.task_done()
                        break

                    if playback.interrupted.is_set():
                        text_chunk_queue.task_done()
                        break

                    # Keep emoji/punctuation in displayed text but do not send
                    # a non-spoken-only chunk to speech synthesis.
                    if not any(char.isalnum() for char in chunk_text):
                        if getattr(args, "browser_audio", False):
                            if parallel_chunk_alignment:
                                queue_chunk_audio((chunk_text, None, None))
                            else:
                                emit({"type": "audio_text", "turn_id": evaluation_turn_id, "text": chunk_text + " "})
                        text_chunk_queue.task_done()
                        continue

                    if first_tts_synth_start_t is None:
                        first_tts_synth_start_t = perf_counter()

                        if first_chunk_sent_to_tts_t is not None:
                            chunk_to_tts_start_now = first_tts_synth_start_t - first_chunk_sent_to_tts_t

                            print(f"\n[TTS FIRST CHUNK]")
                            print(f"  chunk_to_tts_start : {chunk_to_tts_start_now:.3f} s")

                            

                    tts_t = Timer()
                    wav, sr = tts_engine.synthesize(
                        text=chunk_text,
                        voice_prompt=Path(args.voice_prompt) if args.voice_prompt else None,
                        config=None,
                        save_to=None,
                    )
                    tts_proc_total += tts_t.elapsed()
                    wav_np = torch_to_np_tc(wav)

                    if getattr(args, "browser_audio", False):
                        # Keep synthesis moving while a separate ordered worker
                        # aligns the previous segment for synchronized text.
                        if parallel_chunk_alignment:
                            queue_chunk_audio((chunk_text, wav_np, sr))
                        else:
                            deliver_chunk_audio(chunk_text, wav_np, sr)
                        text_chunk_queue.task_done()
                        continue

                    if audio_out is None:
                        channels = wav_np.shape[1]
                        audio_out = AudioOutput(sr=sr, channels=channels, cfg=AudioOutputConfig())
                        audio_out.start()
                        playback.attach_audio_out(audio_out)
                        crossfader = AudioCrossfader(
                            sr=sr,
                            channels=channels,
                            cfg=CrossfadeConfig(crossfade_ms=args.crossfade_ms, enabled=True),
                        )

                    smoothed = crossfader.process(wav_np)
                    enqueue_audio_chunk(smoothed, sr, chunk_text=chunk_text)
                    text_chunk_queue.task_done()
            def run_tts_worker():
                try:
                    tts_worker()
                except Exception as exc:
                    tts_worker_errors.append(exc)
                    tts_worker_failed.set()
                    emit({"type": "tts_worker_error", "message": type(exc).__name__})
                finally:
                    chunk_synthesis_done.set()

            chunk_alignment_thread = None
            if parallel_chunk_alignment:
                chunk_alignment_thread = threading.Thread(target=run_chunk_alignment, daemon=True)
                chunk_alignment_thread.start()
            tts_thread = threading.Thread(target=run_tts_worker, daemon=True)
            tts_thread.start()
            try:
                for ev in text_event_iter():
                    if playback.interrupted.is_set() or tts_worker_failed.is_set():
                        break
                    if ev.text:
                        if first_chunk_sent_to_tts_t is None:
                            first_chunk_sent_to_tts_t = perf_counter()
                        text_chunk_queue.put(ev.text.strip())
            except BaseException:
                chunk_producer_failed.set()
                playback.interrupted.set()
                # Do not synthesize pending text after the LLM stream fails.
                while True:
                    try:
                        text_chunk_queue.get_nowait()
                        text_chunk_queue.task_done()
                    except queue.Empty:
                        break
                raise
            finally:
                text_chunk_queue.put(None)
                tts_thread.join()
                if chunk_alignment_thread is not None:
                    chunk_alignment_thread.join()
            if chunk_alignment_errors:
                raise RuntimeError(f"Word alignment failed: {chunk_alignment_errors[0]}") from chunk_alignment_errors[0]
            if tts_worker_errors:
                raise RuntimeError(f"TTS synthesis failed: {tts_worker_errors[0]}") from tts_worker_errors[0]

            if audio_out is not None and args.speak and (not playback_started) and audio_prebuffer:
                playback.mark_tts_started()
                for buffered_np, buffered_text, _dur in audio_prebuffer:
                    on_start, on_end = make_chunk_callbacks(buffered_text)
                    audio_out.enqueue(buffered_np, on_start=on_start, on_end=on_end)
                audio_prebuffer.clear()
                if first_audio_t is None:
                    first_audio_t = perf_counter()
                playback_started = True
                
            if crossfader is not None and audio_out is not None and args.speak:
                tail = crossfader.flush()
                if len(tail) > 0:
                    audio_out.enqueue(tail)

        if llm_request_start_t is not None and llm_stream_done_t is not None:
            llm_time = llm_stream_done_t - llm_request_start_t
        else:
            llm_time = 0.0

        if audio_out is not None and args.speak:
            if playback.interrupted.is_set():
                try:
                    audio_out.stop()
                except Exception:
                    pass
            else:
                audio_out.wait_done()
                audio_out.stop()

    except BaseException:
        pipeline_failed = True
        raise
    finally:
        response_status = (
            "failed" if pipeline_failed else
            "interrupted" if playback.interrupted.is_set() else
            "truncated" if generation_truncated else "completed"
        )
        if pipeline_failed and audio_out is not None:
            try:
                audio_out.stop()
            except Exception:
                pass

        spoken_chunks_at_stop = (
            playback.get_interrupt_snapshot()
            if response_status == "interrupted"
            else []
        )

        if not dots_stopped:
            dots_stop_event.set()
            dots_thread.join(timeout=0.2)

        # Tell the browser what happened to the audio stream.
        # audio_stop  = interruption/manual stop; browser should clear queued audio.
        # audio_done  = normal completion; browser can finish/clear playback state.
        if tts_enabled and getattr(args, "browser_audio", False):
            if pipeline_failed or playback.interrupted.is_set():
                emit({"type": "audio_stop", "turn_id": evaluation_turn_id})
            else:
                emit({"type": "audio_done", "turn_id": evaluation_turn_id})
        elif pipeline_failed and not tts_enabled:
            emit({"type": "text_interrupted", "turn_id": evaluation_turn_id})

        playback.mark_tts_stopped()
        playback.clear_audio_out()
        playback.clear_chunk_tracking()
        pipeline_active.clear()
        if tts_enabled:
            set_tts_state(False, tts_busy, drain_after_tts)

    total_time = total_timer.elapsed()

    llm_ttft_real = None
    if llm_request_start_t is not None and llm_first_text_t is not None:
        llm_ttft_real = llm_first_text_t - llm_request_start_t

    ttfa = (first_audio_t - total_timer.t0) if first_audio_t is not None else None

    chunk_to_tts_start = None
    if first_chunk_sent_to_tts_t is not None and first_tts_synth_start_t is not None:
        chunk_to_tts_start = first_tts_synth_start_t - first_chunk_sent_to_tts_t

    tts_start_latency = None
    if first_chunk_sent_to_tts_t is not None and tts_play_start_t is not None:
        tts_start_latency = tts_play_start_t - first_chunk_sent_to_tts_t

    tts_actual_start_latency = None
    if first_chunk_sent_to_tts_t is not None and first_tts_actual_playback_t is not None:
        tts_actual_start_latency = first_tts_actual_playback_t - first_chunk_sent_to_tts_t

    emit({
        "type": "metrics",
        "data": {
            "stt": stt_time,
            "ttft": llm_ttft_real,
            "thinkingTime": thinking_time_s if response_status == "completed" else None,
            "thinkingToAnswerGap": thinking_gap_s if response_status == "completed" else None,
            "reasoningBudgetTokens": getattr(args, "reasoning_budget_tokens", None) if getattr(args, "thinking_enabled", True) else None,
            "llmAnswerTime": (llm_stream_done_t - llm_first_text_t
                              if response_status == "completed" and llm_stream_done_t is not None
                              and llm_first_text_t is not None else None),
            "ttsFirstChunk": tts_actual_start_latency,

            "llmTotal": llm_time,
            "ttsTotal": tts_proc_total if tts_enabled else None,
            "wordAlignmentTime": word_alignment_total if word_aligner is not None else None,
            "total": total_time,
            "firstAudio": ttfa,
        },
    })
    final_answer = "".join(full_answer_parts).strip()

    # Store completed turn after full streaming answer is generated
    # Store the turn after playback.
    # If interrupted, store only the spoken interruption context,
    # not the complete answer that the student did not hear.
    if (
        final_answer
        and getattr(args, "conversation_context", False)
        and conversation_memory is not None
        and not defer_browser_memory
    ):
        if response_status == "completed":
            memory_answer = final_answer
        elif response_status == "truncated":
            memory_answer = "[The assistant response reached its generation limit. Partial text:]\n" + final_answer
        elif not tts_enabled:
            memory_answer = "[The assistant response was interrupted after this partial text:]\n" + final_answer
        else:
            last_spoken_context = "\n".join(
                spoken_chunks_at_stop
            ).strip()

            if last_spoken_context:
                memory_answer = (
                    "[The assistant response was interrupted by the user. "
                    "Last spoken context:]\n"
                    f"{last_spoken_context}"
                )
            else:
                memory_answer = (
                    "[The assistant response was interrupted by the user "
                    "before a spoken chunk was captured.]"
                )

        conversation_memory.add_turn(
            user_text=raw_current_user_query,
            assistant_text=memory_answer,
        )

        memory_stats_after = conversation_memory.stats()
        print("\n[CONVERSATION MEMORY UPDATED]")
        print(f"  stored turns      : {memory_stats_after['turns']}")
        print(f"  history chars     : {memory_stats_after['chars']}")
        print(f"  history words     : {memory_stats_after['approx_words']}")
        print(f"  response status   : {response_status}")

    # Queue evaluation after playback status has been captured.
    offer_evaluation_candidate(
        final_answer, generation_completed=llm_stream_done_t is not None and not generation_truncated,
        response_status=response_status
    )
    if not tts_enabled and response_status in {"completed", "truncated"} and llm_stream_done_t is not None and final_answer:
        emit({"type": "text_complete", "turn_id": evaluation_turn_id, "text": final_answer})
    enqueue_seconds = None
    task_id = None
    # Legacy text evaluation is submitted by the delivery acknowledgement handler.
    if final_answer and judge is not None and tts_enabled and response_status == "completed":
        enqueue_started = perf_counter()
        task_id = judge.judge_and_log_async(
            turn_id=evaluation_turn_id,
            question=transcript,
            answer=final_answer,
            teaching_style=args.teaching_style,
            context=context,
            retrieved_ids=retrieved_ids,
            interruption_text=interruption_text,
            interrupted_chunks=interrupted_chunks or [],
            metadata=build_evaluation_metadata(
                args,
                retriever=retriever,
                retrieved_ids=retrieved_ids,
                response_status=response_status,
                interruption_text=interruption_text,
                playback=playback,
            ),
        )

        enqueue_seconds = perf_counter() - enqueue_started
        if task_id is None:
            print(
                "[JUDGE] Evaluation was not queued:",
                judge.last_submit_error,
            )
        else:
            print(
                f"[JUDGE] Evaluation queued: {task_id} "
                f"(status={response_status})"
            )
    


    emit({
        "type": "judge_submission",
        "data": {
            "turn_id": evaluation_turn_id,
            "response_status": response_status,
            "judge_available": judge is not None,
            "task_id": task_id,
            "enqueue_seconds": enqueue_seconds,
        },
    })

    print("\n[STREAM COUNTS]")
    print(f"  text chunks                    : {chunks_count}")
    print(f"  audio chunks                   : {audio_chunk_count}")

    print("\n[LLM METRICS]")
    print(
        f"  LLM TTFT (prompt -> first token) : {llm_ttft_real:.3f} s"
        if llm_ttft_real is not None else
        "  LLM TTFT (prompt -> first token) : N/A"
    )
    print(f"  LLM full completion time         : {llm_time:.3f} s")

    print("\n[TTS / PLAYBACK METRICS]")
    print(
        f"  Chunk -> TTS synth start        : {chunk_to_tts_start:.3f} s"
        if chunk_to_tts_start is not None else
        "  Chunk -> TTS synth start        : N/A"
    )
    first_pcm_label = ("Text segment -> first PCM sent to browser" if getattr(args, "browser_audio", False)
                       else "Text segment -> playback start")
    print(f"  {first_pcm_label} : {tts_actual_start_latency:.3f} s"
          if tts_actual_start_latency is not None else f"  {first_pcm_label} : N/A")
    if not getattr(args, "browser_audio", False):
        print(f"  Chunk -> audio enqueue           : {tts_start_latency:.3f} s"
              if tts_start_latency is not None else "  Chunk -> audio enqueue           : N/A")
    print(
        f"  First audio from pipeline       : {ttfa:.3f} s"
        if ttfa is not None else
        "  First audio from pipeline       : N/A"
    )
    
    print("\n[PIPELINE TOTALS]")
    print(f"  RAG latency                     : {rag_time:.3f} s")
    print(f"  TTS request wall time           : {tts_proc_total:.3f} s"
          if tts_enabled and tts_proc_total is not None else "  TTS request wall time           : N/A")
    print(f"  End-to-end total                : {total_time:.3f} s")

# ---------------- Main ----------------
def main():
    p = argparse.ArgumentParser("Mic/File → STT → LLM → TTS (batch, chunked, or local HTTP streaming)")

    # Input mode
    #p.add_argument("--input", default=None, help="Optional audio file path. If set, runs file mode; otherwise mic mode.")
        # Input mode
    p.add_argument(
        "--input",
        default=None,
        help="Optional audio file path. If set, runs file mode; otherwise mic mode."
    )
    p.add_argument(
        "--text",
        default=None,
        help="Optional typed text query. If set, skips STT and runs text -> (RAG) -> LLM -> TTS."
    )
    # STT
    p.add_argument("--stt_backend", default="faster-whisper")
    p.add_argument("--stt_model", default="large-v3")
    p.add_argument("--stt_device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--stt_device_index", type=int, default=0)
    p.add_argument("--stt_compute_type", default="int8_float16")
    p.add_argument("--stt_beam_size", type=int, default=10)
    p.add_argument("--language", default="en")
    p.add_argument("--vad_aggr", type=int, default=3)
    p.add_argument("--mic", type=int, default=None)

    # LLM
    p.add_argument("--llm_model", required=True)
    p.add_argument("--llm_backend", choices=["local", "remote"], default="local")
    p.add_argument("--llm_server_url", default=None)
    p.add_argument("--llm_connect_timeout", type=float, default=3.0)
    p.add_argument("--llm_read_timeout", type=float, default=120.0)

    # Modes
    p.add_argument("--mode", choices=["batch", "stream-chunked", "stream-input"], default="batch")
    p.add_argument(
        "--tts_backend",
        type=str,
        default=TTS_BACKEND,
        choices=list(speech_models()),
        help="Speech model ID from the audio.cpp model catalog",
    )
    # TTS
    p.add_argument("--speak", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--voice_prompt", default=None)

    # Safety / tuning
    p.add_argument("--tail_settle", type=float, default=0.3)
    p.add_argument("--min_words", type=int, default=2)

    # RAG
    p.add_argument("--rag", action="store_true", help="Enable retrieval-augmented generation (RAG)")
    p.add_argument("--rag_config", default="configs/retrieval.yaml")
    p.add_argument("--rag_top_k", type=int, default=None)
    p.add_argument("--rag_print_context", action="store_true", help="Print retrieved RAG context passed to LLM")
    p.add_argument("--rag_context_chars", type=int, default=2500, help="Max chars of context to print preview. Use 0 for full.")

    # Streaming tuning
    #p.add_argument("--chunk_first", type=int, default=110)
    #p.add_argument("--chunk_mid", type=int, default=180)
    #p.add_argument("--chunk_later", type=int, default=220)
    #p.add_argument("--chunk_wait", type=float, default=0.35)
    #p.add_argument("--crossfade_ms", type=float, default=80.0)
    #p.add_argument("--chunk_first", type=int, default=120)
    #p.add_argument("--chunk_mid", type=int, default=320)
    #p.add_argument("--chunk_later", type=int, default=480)
    #p.add_argument("--chunk_wait", type=float, default=0.8)
    #p.add_argument("--crossfade_ms", type=float, default=120.0)
    p.add_argument("--chunk_first", type=int, default=200)
    p.add_argument("--chunk_mid", type=int, default=250)
    p.add_argument("--chunk_later", type=int, default=300)
    p.add_argument("--chunk_wait", type=float, default=0.5)
    p.add_argument("--crossfade_ms", type=float, default=80.0)
    # Teaching style prompt
    p.add_argument(
        "--teaching_style",
        type=str,
        default="socratic",
        choices=["socratic", "adaptive", "inquiry", "collaborative"],
        help="Teaching style prompt injected into the LLM prompt",
    )



    p.add_argument("--judge_model", default=None, help="Optional separate model for LLM-as-judge")
    # Conversation context experiment
    p.add_argument(
        "--conversation_context",
        action="store_true",
        help="Enable growing conversation history. Every new LLM prompt includes previous user/assistant turns.",
    )
    p.add_argument(
        "--conversation_max_turns",
        type=int,
        default=0,
        help="Maximum previous turns to keep. Use 0 for unlimited.",
    )
    p.add_argument(
        "--conversation_max_chars",
        type=int,
        default=0,
        help="Maximum history characters to keep. Use 0 for unlimited.",
    )
    p.add_argument(
        "--conversation_print_context",
        action="store_true",
        help="Print the full conversation history passed to the LLM.",
    )
    args = p.parse_args()


    conversation_memory = ConversationMemory(
        max_turns=None if args.conversation_max_turns == 0 else args.conversation_max_turns,
        max_chars=None if args.conversation_max_chars == 0 else args.conversation_max_chars,
    )


    input_modes_used = sum([
        1 if args.input else 0,
        1 if args.text else 0,
    ])
    if input_modes_used > 1:
        p.error("Use only one input source at a time: --text OR --input OR mic mode.")
    # ---- STT backend ----
    stt_backend = create_backend(
        args.stt_backend,
        {
            "model": args.stt_model,
            "device": args.stt_device,
            "device_index": args.stt_device_index,
            "compute_type": args.stt_compute_type,
            "beam_size": args.stt_beam_size,
            "diag_dll": False,
        },
    )

    # ---- LLM ----
    #llm = build_llm(args.llm_model)
    #judge_model_key = args.judge_model if args.judge_model else args.llm_model
    #judge_llm = build_judge_llm(judge_model_key)
    #judge = LocalLLMJudge(judge_llm)
        # ---- LLM ----
    llm = build_llm(args)

    judge = None
    if args.judge_model:
        judge_llm = build_judge_llm(args.judge_model)
        judge = LocalLLMJudge(judge_llm)

    # ---- TTS engine ----
    
    def build_tts_engine() -> BaseTTSEngine:
        model_id = (getattr(args, "tts_backend", None) or TTS_BACKEND or "kokoro").strip().lower()
        return build_audio_cpp_engine(model_id)

    tts_engine = build_tts_engine()
    tts_engine.load()

    # ---- RAG ----
    retriever = RagRetriever(args.rag_config) if args.rag else None

    playback = PlaybackControl()
    pipeline_active = threading.Event()
    # =========================
    # TEXT MODE
    # =========================
    if args.text:
        print("[INFO] Running TEXT mode")
        print(f"[TEXT INPUT] {args.text}")

        total_timer = Timer()
        stt_time = 0.0
        transcript = (args.text or "").strip()

        if not transcript:
            print("[INFO] Empty text input.")
            return

        pipeline_active.set()
        run_llm_tts_pipeline(
            transcript=transcript,
            stt_time=stt_time,
            total_timer=total_timer,
            llm=llm,
            tts_engine=tts_engine,
            retriever=retriever,
            args=args,
            playback=playback,
            pipeline_active=pipeline_active,
            tts_busy=None,
            drain_after_tts=None,
            judge=judge,
            conversation_memory=conversation_memory,
        )
        return
    # =========================
    # FILE MODE
    # =========================
    if args.input:
        wav_path = Path(args.input)
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")

        print(f"[INFO] Running FILE mode on: {wav_path}")

        total_timer = Timer()

        load_timer = Timer()
        audio, sr = load_audio_mono_16k(str(wav_path))
        audio_load_time = load_timer.elapsed()

        stt_timer = Timer()
        stt_res = stt_backend.transcribe(
            audio=audio,
            sample_rate=sr,
            language=args.language,
            return_words=False,
        )
        stt_time = stt_timer.elapsed()

        transcript = (stt_res.text or "").strip()

        print("\n[STT Transcript]")
        print(transcript)
        print(f"[Audio Load Latency] {audio_load_time:.3f}s")
        print(f"[STT Full Transcription Latency] {stt_time:.3f}s")
        print("[STT TTFT] N/A with current blocking transcribe() backend")
        pipeline_active.set()
        run_llm_tts_pipeline(
            transcript=transcript,
            stt_time=stt_time,
            total_timer=total_timer,
            llm=llm,
            tts_engine=tts_engine,
            retriever=retriever,
            args=args,
            playback=playback,
            pipeline_active=pipeline_active,
            tts_busy=None,
            drain_after_tts=None,
            judge=judge,
            conversation_memory=conversation_memory,
        )
        return

    # =========================
    # MIC MODE
    # =========================
    q_frames: "queue.Queue[tuple[bytes, float]]" = queue.Queue()
    segmenter = VADSegmenter(aggressiveness=args.vad_aggr)

    # separate segmenter only for interruption capture
    interrupt_segmenter = VADSegmenter(aggressiveness=args.vad_aggr)

    # Half-duplex control for mic mode only
    tts_busy = threading.Event()
    drain_after_tts = threading.Event()

    def worker():
        interrupt_capture_mode = False

        while True:
            try:
                frame_bytes, ts = q_frames.get(timeout=0.1)
            except queue.Empty:
                continue

            # -------- interruption capture mode --------
            if interrupt_capture_mode:
                utt_int = interrupt_segmenter.process_frame(frame_bytes, ts)
                if utt_int is None:
                    continue

                audio_np = utt_int.audio.astype(np.float32) / 32768.0

                interrupt_ready_t = perf_counter()

                stt_timer = Timer()
                stt_res = stt_backend.transcribe(
                    audio=audio_np,
                    sample_rate=TARGET_SR,
                    language=args.language,
                    return_words=False,
                )
                stt_time = stt_timer.elapsed()
                stt_done_t = perf_counter()
                interruption_stt_pipeline_latency = stt_done_t - interrupt_ready_t

                interrupt_text = (stt_res.text or "").strip()
                last_chunks = playback.get_interrupt_snapshot()

                print(f"\n[INTERRUPTION STT] {interrupt_text}")
                print(f"[INTERRUPTION STT Full Transcription Latency] {stt_time:.3f}s")
                print("[INTERRUPTION STT TTFT] N/A with current blocking transcribe() backend")

                if not is_valid_barge_in_text(interrupt_text, last_chunks):
                    interrupt_segmenter.reset()
                    interrupt_capture_mode = False
                    continue

                interrupt_segmenter.reset()
                interrupt_capture_mode = False

                # wait for previous pipeline to fully stop
                for _ in range(120):
                    if not pipeline_active.is_set():
                        break
                    time.sleep(0.05)
                total_timer = Timer()
                pipeline_active.set()

                def interrupted_pipeline_job():
                    try:
                        run_llm_tts_pipeline(
                        transcript=interrupt_text,
                        stt_time=stt_time,
                        total_timer=total_timer,
                        llm=llm,
                        tts_engine=tts_engine,
                        retriever=retriever,
                        args=args,
                        playback=playback,
                        pipeline_active=pipeline_active,
                        tts_busy=tts_busy,
                        drain_after_tts=drain_after_tts,
                        interruption_text=interrupt_text,
                        interrupted_chunks=last_chunks,
                        judge=judge,
                        conversation_memory=conversation_memory,
                    )
                    finally:
                        pipeline_active.clear()

                threading.Thread(target=interrupted_pipeline_job, daemon=True).start()
                continue

            # -------- while TTS is active: interrupt and then capture --------
            # -------- while TTS is active: strict built-in barge-in policy --------
            if tts_busy.is_set():
                # IMPORTANT:
                # Raw microphone RMS is not allowed to stop TTS.
                # Otherwise the assistant's own speaker audio can interrupt itself.
                #
                # In the UI path, validated user interruption comes from the frontend
                # as final recognized text and is filtered against recently spoken chunks.
                #
                # For true backend-native full duplex, this block must receive
                # echo-cancelled frames from a real AEC frontend, not raw mic frames.
                if not ALLOW_RAW_BACKEND_RMS_BARGE_IN:
                    continue

                # This fallback stays disabled by default.
                # Only use it for internal experiments if you later add real AEC.
                rms = frame_rms(frame_bytes)
                threshold = 650.0
                min_frames = max(1, int(600 / 20))

                if playback.seconds_since_tts_start() < 0.8:
                    continue

                if not hasattr(worker, "_interrupt_frames"):
                    worker._interrupt_frames = 0

                if rms >= threshold:
                    worker._interrupt_frames += 1
                else:
                    worker._interrupt_frames = 0

                if worker._interrupt_frames >= min_frames:
                    print("[BARGE-IN] Candidate detected from backend mic.")
                    playback.stop_now()
                    segmenter.reset()
                    interrupt_segmenter.reset()
                    drain_after_tts.set()
                    interrupt_capture_mode = True
                    worker._interrupt_frames = 0

                continue

            # block new user turns while old pipeline is still wrapping up
            if pipeline_active.is_set():
                segmenter.reset()
                continue

            if drain_after_tts.is_set():
                dropped = drain_queue(q_frames)
                segmenter.reset()
                drain_after_tts.clear()
                time.sleep(args.tail_settle)
                if dropped:
                    print(f"[MIC] Drained {dropped} frames after TTS.")

            utt = segmenter.process_frame(frame_bytes, ts)
            if utt is None:
                continue

            total_timer = Timer()

            audio = utt.audio.astype(np.float32) / 32768.0
            print(f"\n[utt {utt.index}] len={len(audio)/TARGET_SR:.2f}s")
            utterance_ready_t = perf_counter()

            stt_timer = Timer()
            stt_res = stt_backend.transcribe(
                audio=audio,
                sample_rate=TARGET_SR,
                language=args.language,
                return_words=False,
            )
            stt_time = stt_timer.elapsed()
            stt_done_t = perf_counter()
            stt_pipeline_latency = stt_done_t - utterance_ready_t

            transcript = (stt_res.text or "").strip()

            print(f"[STT Full Transcription Latency] {stt_time:.3f}s")
            print("[STT TTFT] N/A with current blocking transcribe() backend")

            def pipeline_job():
                pipeline_active.set()
                try:
                    run_llm_tts_pipeline(
                        transcript=transcript,
                        stt_time=stt_time,
                        total_timer=total_timer,
                        llm=llm,
                        tts_engine=tts_engine,
                        retriever=retriever,
                        args=args,
                        playback=playback,
                        pipeline_active=pipeline_active,
                        tts_busy=tts_busy,
                        drain_after_tts=drain_after_tts,
                        judge=judge,
                        conversation_memory=conversation_memory,
                    )
                finally:
                    pipeline_active.clear()

            threading.Thread(target=pipeline_job, daemon=True).start()

    threading.Thread(target=worker, daemon=True).start()
    from stt.audio_capture import start_input_stream
    stream = start_input_stream(q_frames, mic=args.mic)

    try:
        with stream:
            print("[INFO] Using MIC mode")
            print("[INFO] Listening… Ctrl+C to stop.")
            while True:
                time.sleep(0.25)
    except KeyboardInterrupt:
        print("[INFO] Stopping…")


if __name__ == "__main__":
    main()
