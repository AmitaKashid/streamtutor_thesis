


from stt import vad_segmenter
from stt import stt_backends
import asyncio
import json
import os
import queue
import threading
import time
import re
import uuid
import importlib
from dataclasses import replace
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import webrtcvad
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware


from pathlib import Path

from judge.judge import LocalLLMJudge
from judge.runtime_bridge_v1 import DeliveryCoordinator
from llm.llmcli.providers.remote_http import RemoteHTTPProvider


from app.mic_stt_llm_tts import (
    Timer,
    PlaybackControl,
    ConversationMemory,
    build_llm,
    run_llm_tts_pipeline,
    frame_rms,
    drain_queue,
    effective_config_payload,
    is_valid_barge_in_text,
)
from app.word_alignment import align_with_whisper
from app.live_captions import warm_live_captions, live_caption_model
from app.conversation_delivery import ConversationDelivery
from app.request_lifecycle import close_session_requests, register_session_request
from rag.rag_retrieve import RagRetriever
from rag.source_files import resolve_slide_pdf
from stt.stt_backends import create_backend
from stt.vad_segmenter import VADSegmenter, TARGET_SR
from tts.base_engine import BaseTTSEngine
from tts.config import (
    QWEN3_TTS_SPEAKER,
    QWEN3_TTS_LANGUAGE,
)
from tts.qwen3_voices import QWEN3_TTS_SPEAKERS, QWEN3_TTS_LANGUAGES
from tts.audio_cpp_catalog import speech_models
from tts.audio_cpp_discovery import speech_model_choices
from tts.audio_cpp_factory import build_audio_cpp_engine
from tts.audio_cpp_warmup import AudioCppWarmup
from tts.audio_cpp_engine import _server_lock
from tts.breeze_voice import BreezeVoiceStore
from tts.gpu_speech_resources import SpeechResources, WindowsSpeechHost
from prompts.teaching_profiles import available_profiles, profile_metadata, update_profile

app = FastAPI(title="LLMTutor Frontend API")
_breeze_voice_store = BreezeVoiceStore()


def _build_preparation_engine(model: str):
    engine = build_audio_cpp_engine(model)
    if model == "breeze2":
        engine.use_breeze_voice_store(_breeze_voice_store)
    return engine


_audio_cpp_warmup = AudioCppWarmup(_build_preparation_engine)
_speech_resources = None
if os.name == "nt" and os.getenv("STREAMTUTOR_MANAGED_BREEZE") == "1":
    _speech_resources = SpeechResources(
        WindowsSpeechHost(Path(__file__).resolve().parent, Path.home() / "audio-cpp-streamtutor"),
        _server_lock("http://127.0.0.1:8098"),
        cpu_url=os.getenv("STREAMTUTOR_BREEZE_CPU_URL", "http://127.0.0.1:8099"),
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# CONFIG
# -------------------------
DEFAULT_LLM_MODEL = "llama3_8b_q4"

REMOTE_MODEL_URLS = {
    "llama3_8b_q4": "http://127.0.0.1:8000",

    # temporary alias if frontend still sends q5
    # This still routes to the q4 server unless you actually start a q5 model.
    "llama3_8b_q5": "http://127.0.0.1:8000",

    # match your cluster script model key
    "gemma4_26b_q3": "http://127.0.0.1:8007",

    "qwen3_5_9b_q6": "http://127.0.0.1:8008",
    "gemma4_e4b_thinking": "http://127.0.0.1:8005",
    "bonsai2_9b_thinking": "http://127.0.0.1:8006",
}


PROJECT_ROOT = Path(__file__).resolve().parent

# The legacy JSON judge is retained for compatibility, but must not be
# simultaneously enabled with the scalar-v3 bridge.
ENABLE_RUNTIME_EVALUATION = (
    os.environ.get("LLMTUTOR_RUNTIME_JUDGE", "0") == "1"
    and os.environ.get("LLMTUTOR_JUDGE_V1", "0") != "1"
)
_runtime_v1_bridge: DeliveryCoordinator | None = None


def install_runtime_judge_v1(bridge: DeliveryCoordinator) -> None:
    """Explicitly inject a validated scalar-v3 adapter-backed coordinator.

    Do not enable until scalar prompt/parser parity has been tested against
    the frozen v3 runner. The integration is intentionally fail-closed.
    """
    global _runtime_v1_bridge, _runtime_evaluator
    _runtime_v1_bridge = bridge
    if _runtime_evaluator is not None:
        _runtime_evaluator.shutdown(wait=True, timeout=5.0)
        _runtime_evaluator = None


JUDGE_SERVER_URL = os.environ.get("LLMTUTOR_JUDGE_URL", "http://127.0.0.1:8004")

JUDGE_REFERENCE_PATH = (
    PROJECT_ROOT / "judge" / "test_samples.json"
)

JUDGE_OUTPUT_PATH = (
    Path(os.environ["LLMTUTOR_JUDGE_OUTPUT"])
    if "LLMTUTOR_JUDGE_OUTPUT" in os.environ
    else PROJECT_ROOT / "judge_outputs" / "runtime_results.jsonl"
)

TTS_BACKEND_NAME = "kokoro"  # or "chatterbox"
ENABLE_RAG = True
RAG_CONFIG_PATH = os.getenv("STREAMTUTOR_RAG_CONFIG", "configs/retrieval.yaml")
RAG_TOP_K = 3
TEACHING_STYLE = "socratic"

STT_BACKEND_NAME = "faster-whisper"

STT_MODEL = "medium"
STT_DEVICE = "cuda"
STT_COMPUTE_TYPE = "float16"
STT_BEAM_SIZE = 5
STT_LANGUAGE = "en"

MEGA_ASR_BASE_URL = "http://127.0.0.1:8095"
MEGA_ASR_TIMEOUT_S = 120.0

PARAKEET_BASE_URL = "http://127.0.0.1:8096"
PARAKEET_TIMEOUT_S = 120.0

# Live partial transcription
PARTIAL_TRANSCRIBE_EVERY_S = 0.30
# Pre-roll can contain up to 250 ms of silence; avoid spending the only
# preview slot on almost entirely silent audio at speech onset.
PARTIAL_MIN_AUDIO_S = 0.50

# Require speech-like frames, not energy alone, before sending a microphone
# snapshot to STT. Counted during the existing VAD pass; no additional wait is
# inserted once the regular 500 ms preview buffer is available.
MIN_VOICED_MS = 120

# Clears a preview accidentally started by a short noise spike.
PARTIAL_SILENCE_RESET_S = 1.0

# Browser conversations use a shorter endpoint than the general VAD default.
# It saves 200 ms after speech stops but may split longer mid-question pauses.
VOICE_ENDPOINT_SILENCE_MS = 600

# Speech-onset detector. Browser capture already enables acoustic echo
# cancellation, noise suppression, and automatic gain control. Requiring both
# WebRTC VAD and consecutive energy-qualified frames prevents a single click or
# transient from stopping the tutor.
INTERRUPT_RMS_THRESHOLD = 180.0
# Keep ordinary microphone capture sensitive while making barge-in more
# selective. Eight consecutive 20 ms voice frames are required to pause.
BARGE_IN_RMS_THRESHOLD = 300.0
INTERRUPT_MIN_FRAMES = 8

# Ignore only the first few browser-playback frames, where output startup can
# create a short acoustic transient. This is not an STT wait.
BARGE_IN_GRACE_S = 0.12

# Preserve a short pre-roll so the first phoneme is included in both partial
# and final transcription after speech-onset barge-in.
BARGE_IN_PREROLL_FRAMES = 15  # 15 x 20 ms = 300 ms

# After barge-in is accepted, capture the real user utterance until silence.
INTERRUPT_CAPTURE_MIN_S = 1.0
INTERRUPT_CAPTURE_SILENCE_S = 0.85
INTERRUPT_CAPTURE_MAX_S = 8.0
INTERRUPT_CAPTURE_SILENCE_RMS = 140.0

# -------------------------
# Shared cached components
# -------------------------
_llm = None
_tts_engine: BaseTTSEngine | None = None
_retriever = None
_stt_backend = None
_stt_backend_cache = {}
_init_lock = threading.RLock()
# The cached Whisper model can be shared by several WebSocket sessions.
_whisper_inference_lock = threading.Lock()
_preview_inference_lock = threading.Lock()
_preview_init_lock = threading.Lock()
_preview_backend = None
_preview_init_started = False


def start_preview_backend():
    """Load a local lightweight English preview model without blocking capture.

    The selected STT backend still provides the authoritative final transcript.
    Set LLMTUTOR_PREVIEW_MODEL=off to use the selected backend for previews.
    """
    global _preview_init_started
    name = os.getenv("LLMTUTOR_PREVIEW_MODEL", "tiny.en").strip()
    if not name or name.lower() in {"off", "none", "disabled"}:
        return
    with _preview_init_lock:
        if _preview_init_started:
            return
        _preview_init_started = True

    def load():
        global _preview_backend, _preview_init_started
        try:
            print(f"[LIVE PREVIEW] Loading local faster-whisper model {name} on CPU", flush=True)
            model = create_backend("faster-whisper", {
                "model": name, "device": "cpu", "compute_type": "int8",
                "beam_size": 1, "cpu_threads": 2,
            })
            # Warm up away from the microphone worker; no student audio is used.
            model.transcribe_partial(np.zeros(TARGET_SR // 2, dtype=np.float32),
                                     TARGET_SR, language=STT_LANGUAGE)
            with _preview_init_lock:
                _preview_backend = model
            print(f"[LIVE PREVIEW] Ready: {name} (CPU)", flush=True)
        except Exception as exc:
            # Continue using the configured recognizer for previews and final
            # transcription if the model cannot be loaded or downloaded.
            print(f"[LIVE PREVIEW] Unavailable; using configured STT: {type(exc).__name__}: {exc}", flush=True)
            with _preview_init_lock:
                _preview_init_started = False

    threading.Thread(target=load, name="load-live-preview", daemon=True).start()


def select_preview_backend(fallback):
    with _preview_init_lock:
        return _preview_backend or fallback

_llm_cache = {}
_tts_engine_cache: dict[tuple[str, str], BaseTTSEngine] = {}


def build_runtime_evaluator() -> LocalLLMJudge | None:
    if not ENABLE_RUNTIME_EVALUATION or os.environ.get("LLMTUTOR_JUDGE_V1", "0") == "1":
        print("[JUDGE] Legacy JSON evaluator disabled")
        return None

    judge_provider = RemoteHTTPProvider(
        base_url=JUDGE_SERVER_URL,
        connect_timeout=5.0,
        read_timeout=180.0,
    )

    if not judge_provider.healthcheck():
        print(
            f"[JUDGE WARNING] Judge is unavailable at {JUDGE_SERVER_URL}. "
            "Runtime evaluation is disabled, but the tutor will continue."
        )
        return None

    evaluator = LocalLLMJudge(
        judge_provider,
        output_path=JUDGE_OUTPUT_PATH,
    )

    print("[JUDGE] Runtime evaluator initialized")
    print(f"[JUDGE] Server: {JUDGE_SERVER_URL}")
    print(f"[JUDGE] Output: {JUDGE_OUTPUT_PATH}")

    return evaluator


_runtime_evaluator = build_runtime_evaluator()

@app.on_event("startup")
def startup_live_preview():
    # Start downloading/loading/warming before the first microphone utterance.
    # The loader itself runs in a daemon thread and does not block startup.
    start_preview_backend()

@app.on_event("startup")
def startup_live_captions():
    if (os.getenv("LLMTUTOR_QWEN_CAPTIONS", "acoustic") == "acoustic"
            or os.getenv("AUDIOCPP_CAPTIONS", "acoustic").strip().lower() == "acoustic"):
        warm_live_captions()

@app.on_event("startup")
def startup_runtime_v1():
    """Opt-in ONLY. Do not activate with an unverified scalar-v3 adapter."""
    if os.environ.get("LLMTUTOR_JUDGE_V1", "0") != "1":
        return
    spec = os.environ.get("LLMTUTOR_JUDGE_V3_EVALUATOR", "")
    rubric = os.environ.get("LLMTUTOR_JUDGE_RUBRIC_SHA256", "")
    prompt = os.environ.get("LLMTUTOR_JUDGE_PROMPT_SHA256", "")
    if not (spec and ":" in spec and len(rubric) == 64 and len(prompt) == 64):
        print("[JUDGE V1] Disabled: verified scalar-v3 adapter and SHA256 hashes required")
        return
    try:
        from judge.runtime_service_v1 import RuntimeJudgeService
        module_name, factory_name = spec.split(":", 1)
        evaluator = getattr(importlib.import_module(module_name), factory_name)()
        if not callable(evaluator):
            raise TypeError("judge evaluator factory must return a callable")
        spool = PROJECT_ROOT / "judge_outputs" / "runtime_v1_spool.sqlite"
        readiness = getattr(evaluator, 'is_ready', None)
        service = RuntimeJudgeService(spool, evaluator, max_attempts=1,
                                      readiness=readiness if callable(readiness) else None)
        bridge = DeliveryCoordinator(service, rubric_sha256=rubric,
                                     judge_prompt_sha256=prompt,
                                     judge_model_id="fare_20b_q4")
        install_runtime_judge_v1(bridge)
        print("[JUDGE V1] Delivery-gated scalar judge enabled")
    except Exception as exc:
        print(f"[JUDGE V1] Disabled after adapter initialization error: {type(exc).__name__}: {exc}")


@app.on_event("shutdown")
def shutdown_runtime_evaluator():
    _audio_cpp_warmup.close()
    if _speech_resources is not None:
        _speech_resources.close()
    if _runtime_v1_bridge is not None:
        _runtime_v1_bridge.service.close(timeout=5.0)
    if _runtime_evaluator is not None:
        print("[JUDGE] Flushing pending evaluations...")
        _runtime_evaluator.shutdown(
            wait=True,
            timeout=30.0,
        )

async def apply_config_or_report(config, apply_config, send):
    """Keep the websocket usable when an optional service is unavailable."""
    try:
        # Service startup and Windows process inspection can take seconds.
        # Keep the websocket/event loop responsive while they run.
        import asyncio
        await asyncio.to_thread(apply_config, config)
    except Exception as exc:
        print(f"[CONFIG ERROR] {type(exc).__name__}: {exc}", flush=True)
        await send({"type": "error", "message": f"Could not apply configuration: {exc}"})
        return False
    return True


def build_tts_engine(backend: str) -> BaseTTSEngine:
    return build_audio_cpp_engine((backend or TTS_BACKEND_NAME).strip().lower())

def build_stt_backend(backend: str):
    backend = (backend or STT_BACKEND_NAME).strip().lower()

    if backend in {"faster-whisper", "faster_whisper", "whisper"}:
        return create_backend(
            "faster-whisper",
            {
                "model": STT_MODEL,
                "device": STT_DEVICE,
                "device_index": 0,
                "compute_type": STT_COMPUTE_TYPE,
                "beam_size": STT_BEAM_SIZE,
                "diag_dll": False,
            },
        )

    if backend in {"mega-asr", "mega_asr", "mega-asr-http"}:
        return create_backend(
            "mega-asr-http",
            {
                "base_url": MEGA_ASR_BASE_URL,
                "timeout_s": MEGA_ASR_TIMEOUT_S,
            },
        )

    if backend in {"parakeet", "parakeet-http", "parakeet_http"}:
        return create_backend(
            "parakeet-http",
            {
                "base_url": PARAKEET_BASE_URL,
                "timeout_s": PARAKEET_TIMEOUT_S,
                "include_timestamps": False,
                "should_chunk": False,
            },
        )

    raise ValueError(f"Unsupported STT backend: {backend}")



def get_stt_backend_for_backend(backend: str):
    backend = (backend or STT_BACKEND_NAME).strip().lower()

    with _init_lock:
        if backend not in _stt_backend_cache:
            print(f"\n[STT CONFIG] Loading STT backend: {backend}")
            _stt_backend_cache[backend] = build_stt_backend(backend)
        else:
            print(f"\n[STT CONFIG] Reusing STT backend: {backend}")

        engine = _stt_backend_cache[backend]
        print(f"[STT CONFIG] Active backend class: {engine.__class__.__name__}")
        return engine


def build_llm_args(model_name: str | None = None):
    model_name = model_name or DEFAULT_LLM_MODEL

    if model_name not in REMOTE_MODEL_URLS:
        print(
            f"[LLM CONFIG WARNING] Unknown model '{model_name}'. "
            f"Falling back to {DEFAULT_LLM_MODEL}."
        )
        model_name = DEFAULT_LLM_MODEL

    return SimpleNamespace(
        llm_backend="remote",
        llm_model=model_name,
        llm_server_url=REMOTE_MODEL_URLS[model_name],
        llm_connect_timeout=5.0,
        llm_read_timeout=120.0,
    )

def get_llm_for_model(model_name: str):
    """
    Return a cached RemoteHTTPProvider for the selected model.

    This does not load model weights locally.
    It only selects the correct remote server endpoint.
    """
    llm_args = build_llm_args(model_name)

    cache_key = (
        llm_args.llm_backend,
        llm_args.llm_model,
        llm_args.llm_server_url,
    )

    with _init_lock:
        if cache_key not in _llm_cache:
            print("\n[LLM CONFIG] Creating remote LLM provider")
            print(f"  model      : {llm_args.llm_model}")
            print(f"  server_url : {llm_args.llm_server_url}")

            provider = build_llm(llm_args)
            _llm_cache[cache_key] = provider
        else:
            print("\n[LLM CONFIG] Reusing remote LLM provider")
            print(f"  model      : {llm_args.llm_model}")
            print(f"  server_url : {llm_args.llm_server_url}")

        return _llm_cache[cache_key]

def safe_int(value, default: int, min_value: int = 0, max_value: int | None = None) -> int:
    try:
        out = int(value)
    except Exception:
        out = default

    out = max(min_value, out)

    if max_value is not None:
        out = min(out, max_value)

    return out





def build_pipeline_args(config: dict | None = None):
    from prompts.teaching_profiles import make_profile
    config = config or {}

    selected_model = config.get("llm_model", DEFAULT_LLM_MODEL)
    if selected_model not in REMOTE_MODEL_URLS:
        print(
            f"[LLM CONFIG WARNING] Unknown selected model '{selected_model}'. "
            f"Using default model {DEFAULT_LLM_MODEL}."
        )
        selected_model = DEFAULT_LLM_MODEL

    rag_top_k = safe_int(
        config.get("rag_top_k", RAG_TOP_K),
        default=RAG_TOP_K,
        min_value=1,
        max_value=10,
    )

    conversation_max_turns = safe_int(
        config.get("conversation_max_turns", 0),
        default=0,
        min_value=0,
        max_value=50,
    )

    teaching_style, teaching_prompt = make_profile(
        config.get("teaching_style", TEACHING_STYLE), config.get("teaching_prompt"))

    tts_backend = config.get("tts_backend", TTS_BACKEND_NAME)
    if not isinstance(tts_backend, str) or tts_backend not in speech_models():
        raise ValueError(f"Unknown TTS model {tts_backend!r}; refresh the page after updating the model catalog.")

    stt_backend = config.get("stt_backend", STT_BACKEND_NAME)
    stt_backend = (stt_backend or STT_BACKEND_NAME).strip().lower()

    if stt_backend not in {"faster-whisper", "mega-asr", "parakeet"}:
        stt_backend = STT_BACKEND_NAME

    # Qwen3-TTS speaker and language (only used when backend=="qwen3")
    qwen3_speaker = config.get("qwen3_speaker", QWEN3_TTS_SPEAKER)
    if qwen3_speaker not in QWEN3_TTS_SPEAKERS:
        qwen3_speaker = QWEN3_TTS_SPEAKER

    qwen3_language = config.get("qwen3_language", QWEN3_TTS_LANGUAGE)
    if qwen3_language not in QWEN3_TTS_LANGUAGES:
        qwen3_language = QWEN3_TTS_LANGUAGE

    caption_default = os.getenv("LLMTUTOR_QWEN_CAPTIONS", "acoustic") if tts_backend == "qwen3" else "acoustic"
    audio_cpp_captions = os.getenv("AUDIOCPP_CAPTIONS", caption_default).strip().lower()
    if audio_cpp_captions not in {"segment", "acoustic", "whisper"}:
        raise ValueError("AUDIOCPP_CAPTIONS must be segment, acoustic, or whisper")
    # All selected models use the same segment-input contract. Offline models
    # return a whole WAV for each segment; they do not stream within it.
    pipeline_mode = "stream-input"
    chunk_first, chunk_mid, chunk_later, chunk_wait = 55, 180, 220, 0.30

    return SimpleNamespace(
        mode=pipeline_mode,
        min_words=1,
        # STT
        stt_backend=stt_backend,
        # LLM routing
        llm_backend="remote",
        llm_model=selected_model,
        llm_server_url=REMOTE_MODEL_URLS[selected_model],

        # RAG
        rag=bool(config.get("rag", ENABLE_RAG)),
        rag_top_k=rag_top_k,
        rag_print_context=False,
        rag_context_chars=0,

        # Prompt
        teaching_style=teaching_style,
        teaching_prompt=teaching_prompt,

        # TTS
        voice_prompt=None,
        save=False,

        # IMPORTANT:
        # In the web UI, Python must not play TTS through sounddevice.
        # The backend should synthesize audio and send it to the browser.
        speak=False,
        browser_audio=True,
        tts_enabled=config.get("tts_enabled", True) if isinstance(config.get("tts_enabled", True), bool) else True,
        thinking_enabled=config.get("thinking_enabled", True) if isinstance(config.get("thinking_enabled", True), bool) else True,
        reasoning_budget_tokens=config.get("reasoning_budget_tokens") if type(config.get("reasoning_budget_tokens")) is int and config.get("reasoning_budget_tokens") in (256, 512, 1024) else None,
        tts_backend=tts_backend,
        # Keep buffered Whisper timing available for controlled A/B tests.
        stream_audio_immediately=audio_cpp_captions != "whisper",
        audio_cpp_captions=audio_cpp_captions,
        audio_cpp_caption_language=(qwen3_language if tts_backend == "qwen3" else os.getenv("AUDIOCPP_CAPTION_LANGUAGE", "en")),
        qwen3_speaker=qwen3_speaker,
        qwen3_language=qwen3_language,

        # Streaming
        tail_settle=0.3,
        chunk_first=chunk_first,
        chunk_mid=chunk_mid,
        chunk_later=chunk_later,
        chunk_wait=chunk_wait,
        crossfade_ms=80.0,

        # Interruption
        speaker_mode=False,
        speaker_ignore_after_tts_start=0.6,
        speaker_min_interrupt_ms=350,

        # Conversation context
        conversation_context=bool(config.get("conversation_context", True)),
        conversation_max_turns=conversation_max_turns,
        conversation_max_chars=0,
        conversation_print_context=False,
    )


def ensure_components():
    global _llm, _tts_engine, _retriever, _stt_backend

    with _init_lock:
        if _llm is None:
            #default_llm_args = build_llm_args(DEFAULT_LLM_MODEL)
            #_llm = build_llm(default_llm_args)
            #_llm_cache[
            #    (
            #        default_llm_args.llm_backend,
            #        default_llm_args.llm_model,
            #        default_llm_args.llm_server_url,
            #    )
            #] = _llm
            _llm = None

        if _retriever is None and ENABLE_RAG:
            _retriever = RagRetriever(RAG_CONFIG_PATH)

        if _stt_backend is None:
            _stt_backend = get_stt_backend_for_backend(STT_BACKEND_NAME)

    return _llm, _tts_engine, _retriever, _stt_backend

def get_tts_engine_for_backend(backend: str, base_url: str | None = None) -> BaseTTSEngine:
    backend = (backend or TTS_BACKEND_NAME).strip().lower()
    cache_key = (backend, base_url or "")

    with _init_lock:
        if cache_key not in _tts_engine_cache:
            print(f"\n[TTS CONFIG] Loading TTS backend: {backend}")
            engine = build_tts_engine(backend)
            if backend == "breeze2":
                engine.use_breeze_voice_store(_breeze_voice_store)
            if base_url:
                engine.cfg = replace(engine.cfg, base_url=base_url)
            if (backend == "breeze2" and _speech_resources is not None
                    and engine.cfg.base_url == _speech_resources.cuda_url):
                engine._fallback_url = _speech_resources.cpu_url
            engine.load()
            _tts_engine_cache[cache_key] = engine
        else:
            print(f"\n[TTS CONFIG] Reusing TTS backend: {backend}")

        engine = _tts_engine_cache[cache_key]
        print(f"[TTS CONFIG] Active engine class: {engine.__class__.__name__}")
        return engine
    

    

def pcm16_bytes_to_float32(audio_bytes: bytes) -> np.ndarray:
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32)
    audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)

def audio_rms_float(audio_np: np.ndarray) -> float:
    if audio_np.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_np * audio_np) + 1e-12))

def normalize_stt_text(text: str) -> str:
    text = (text or "").lower().replace("’", "'").strip()
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-z0-9\s'-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .!?,")


def is_unusable_stt_text(text: str) -> bool:
    # Legacy name retained for callers: acoustic/model evidence is evaluated
    # before this point. Never blacklist the student's words.
    return not any(char.isalnum() for char in (text or ""))


def is_valid_normal_user_text(text: str, audio_np: np.ndarray) -> bool:
    text = (text or "").strip()

    if not text:
        return False

    if is_unusable_stt_text(text):
        print(f"[STT FILTER] Rejected empty or non-verbal text: {text}")
        return False

    if len(audio_np) < int(0.45 * TARGET_SR):
        return False

    if audio_rms_float(audio_np) < 0.008:
        return False

    return True

@app.get("/health")
def health():
    bridge = _runtime_v1_bridge
    judge_state = bridge.service.readiness_state if bridge is not None else 'disabled'
    return {"ok": True, "judge": judge_state}

@app.get("/rag/source/{filename}")
def slide_source(filename: str):
    """Serve the cited original PDF for inspection, not arbitrary local files."""
    path = resolve_slide_pdf(PROJECT_ROOT / "data" / "pdfs", filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Slide PDF not found")
    return FileResponse(path, media_type="application/pdf", filename=path.name, content_disposition_type="inline")


@app.get("/models")
def list_models():
    """
    Returns known model endpoints.
    'available' is checked through the remote provider health check indirectly
    when a model is selected, but this endpoint helps the frontend show model options.
    """
    return {
        "default": DEFAULT_LLM_MODEL,
        "models": [
            {
                "model": model_name,
                "url": url,
            }
            for model_name, url in REMOTE_MODEL_URLS.items()
        ],
    }
@app.get("/stt/models")
def list_stt_models():
    return {
        "default": STT_BACKEND_NAME,
        "models": [
            {
                "id": "faster-whisper",
                "label": "Faster-Whisper",
                "description": "Fast local Whisper backend",
            },
            {
                "id": "mega-asr",
                "label": "Mega-ASR",
                "description": "Robust Mega-ASR backend through local HTTP server",
            },
            {
                "id": "parakeet",
                "label": "Parakeet-TDT 0.6B v2",
                "description": "NVIDIA Parakeet-TDT 0.6B v2 backend through local HTTP server",
            },
        ],
    }
@app.get("/tts/models")
def list_tts_models():
    # Registration is checked here; the first real synthesis still verifies loading.
    return {"models": speech_model_choices(speech_models())}


@app.get("/teaching/prompts")
def list_teaching_prompts():
    """Expose editable methods, not internal evidence or judge prompts."""
    return available_profiles()


@app.get("/tts/speakers")
def list_tts_speakers():
    """
    Returns available Qwen3-TTS preset speakers and supported languages.
    Used by the frontend to populate speaker / language dropdowns.
    """
    return {
        "backend": "qwen3",
        "speakers": QWEN3_TTS_SPEAKERS,
        "languages": QWEN3_TTS_LANGUAGES,
        "default_speaker": QWEN3_TTS_SPEAKER,
        "default_language": QWEN3_TTS_LANGUAGE,
    }
from app.context_reset import clear_context_if_idle

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    evaluation_conversation_id = f"web-{uuid.uuid4().hex}"
    from task6_telemetry import record_event as task6_record_event

    llm, tts_engine, retriever, stt_backend = ensure_components()
    loop = asyncio.get_running_loop()

    q_frames: "queue.Queue[tuple[bytes, float]]" = queue.Queue()
    session_closed = threading.Event()
    preparation_owner = uuid.uuid4().hex
    mic_enabled = threading.Event()

    segmenter = VADSegmenter(aggressiveness=3, silence_ms=VOICE_ENDPOINT_SILENCE_MS)
    interrupt_segmenter = VADSegmenter(aggressiveness=3)
    barge_in_vad = webrtcvad.Vad(3)

    playback = PlaybackControl()
    pipeline_active = threading.Event()
    pipeline_lock = threading.Lock()
    request_cancel_lock = threading.Lock()
    request_cancel_events: set[threading.Event] = set()
    audio_processing = threading.Event()
    tts_busy = threading.Event()
    drain_after_tts = threading.Event()

    # Browser audio can still be playing after backend finished sending chunks.
    # Keep this active until frontend confirms playback has actually finished.
    browser_audio_active = threading.Event()
    # Browser acknowledgements are bound to an immutable turn ID.  The
    # acknowledgement may arrive before the generation thread submits its
    # candidate, so record terminal events independently of pending candidates.
    pending_judge_turn_ids: set[str] = set()
    terminal_playback: dict[str, bool] = {}
    terminal_visual_failure: set[str] = set()
    turn_delivery_modes: dict[str, str] = {}
    completed_text_turns: set[str] = set()
    pending_legacy_text: dict[str, dict] = {}
    pending_judge_lock = threading.RLock()

    def candidate_ready_for_judge(candidate, response_status: str, legacy_payload=None):
        bridge = _runtime_v1_bridge
        if bridge is None:
            if legacy_payload is not None and _runtime_evaluator is not None and response_status == "completed" and candidate.generation_completed:
                with pending_judge_lock:
                    outcome = terminal_playback.get(candidate.turn_id)
                    if outcome is None:
                        pending_legacy_text[candidate.turn_id] = legacy_payload
                if outcome is True:
                    _runtime_evaluator.judge_and_log_async(**legacy_payload)
            return
        if not bridge.candidate_ready(candidate):
            return
        if response_status == "truncated":
            bridge.acknowledge(candidate.turn_id, delivered=False, generation_failed=True)
            return
        if response_status != "completed" or not candidate.generation_completed:
            bridge.acknowledge(candidate.turn_id, delivered=False)
            return
        with pending_judge_lock:
            outcome = terminal_playback.get(candidate.turn_id)
            visual_failure = candidate.turn_id in terminal_visual_failure
            if outcome is None:
                pending_judge_turn_ids.add(candidate.turn_id)
        if outcome is not None:
            if visual_failure and not outcome:
                bridge.acknowledge(candidate.turn_id, delivered=False, delivery_failed=True)
            else:
                bridge.acknowledge(candidate.turn_id, delivered=outcome)

    def resolve_browser_delivery(turn_id: str, *, delivered: bool, visual_failure: bool = False):
        if not isinstance(turn_id, str) or not turn_id:
            return
        bridge = _runtime_v1_bridge
        with pending_judge_lock:
            # Failure is sticky; a late success cannot undo interruption.
            if terminal_playback.get(turn_id) is False:
                delivered = False
                visual_failure = turn_id in terminal_visual_failure
            elif visual_failure and not delivered:
                terminal_visual_failure.add(turn_id)
            terminal_playback[turn_id] = delivered
            had_candidate = turn_id in pending_judge_turn_ids
            pending_judge_turn_ids.discard(turn_id)
            legacy_payload = pending_legacy_text.pop(turn_id, None)
        conversation_delivery.finish(turn_id, delivered=delivered, visual_rendered=not visual_failure)
        if delivered and legacy_payload is not None and _runtime_evaluator is not None:
            _runtime_evaluator.judge_and_log_async(**legacy_payload)
        if bridge is not None and had_candidate:
            if visual_failure and not delivered:
                bridge.acknowledge(turn_id, delivered=False, delivery_failed=True)
            else:
                bridge.acknowledge(turn_id, delivered=delivered)

    def cancel_all_browser_delivery():
        with pending_judge_lock:
            ids = list(pending_judge_turn_ids | pending_legacy_text.keys())
        for turn_id in ids:
            resolve_browser_delivery(turn_id, delivered=False)


    active_config = {}
    args = build_pipeline_args(active_config)
    last_applied_tts_backend = None
    last_applied_llm_model = None
    last_final_user_text = ""
    last_final_user_at = 0.0
    conversation_memory = ConversationMemory(
        max_turns=None,
        max_chars=None,
    )
    conversation_delivery = ConversationDelivery(conversation_memory)

    interrupt_capture_mode = False
    interrupt_capture_turn_id = None
    interrupt_context_at_pause: list[str] = []
    interrupt_counter = 0
    ignore_audio_until = 0.0

    # Short rolling pre-roll used only while assistant/browser audio is active.
    tts_probe_frames: list[bytes] = []

    # After speech onset pauses browser audio, keep capturing until the user
    # finishes speaking and recognition can decide whether to stop or resume.
    interrupt_capture_started_at = 0.0
    interrupt_last_voice_at = 0.0

    partial_frames: list[bytes] = []
    partial_last_emit_t = 0.0
    partial_last_text = ""
    partial_last_voice_t = 0.0
    partial_generation = 0

    # Prevent multiple partial STT calls from accumulating.
    partial_inflight = threading.Event()

    # Protect partial transcript state shared by the audio and STT threads.
    partial_state_lock = threading.Lock()

    # HTTP backends use a session-local lock; Whisper models have separate locks.
    stt_inference_lock = threading.Lock()
    final_stt_requested = threading.Event()

    def lock_for_stt(engine):
        if _preview_backend is not None and engine is _preview_backend:
            return _preview_inference_lock
        if getattr(engine, "engine", None) == "faster-whisper":
            return _whisper_inference_lock
        return stt_inference_lock

    # Partial STT must not block the microphone/VAD worker.
    partial_executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="partial-stt",
    )

    # Latest server-started turn for attaching identity to out-of-band audio_stop.
    active_audio_turn_id: str | None = None

    async def ws_send(payload: dict):
        await websocket.send_text(json.dumps(payload))

    def emit_from_thread(payload: dict):
        nonlocal active_audio_turn_id
        if session_closed.is_set():
            return
        msg_type = payload.get("type")
        if msg_type in {"audio_segment_start", "audio_chunk", "audio_text"}:
            conversation_delivery.expect(payload.get("turn_id"), payload.get("text"))
        if msg_type == "llm_chunk" and turn_delivery_modes.get(payload.get("turn_id")) == "text":
            conversation_delivery.expect(payload.get("turn_id"), payload.get("text"))
        if msg_type == "generation_truncated":
            conversation_delivery.mark_truncated(payload.get("turn_id"))
        # TASK6_TELEMETRY_V1: measurement only; never blocks speech on judge inference.
        task6_record_event(evaluation_conversation_id, msg_type, payload.get("turn_id"))
        if msg_type == "tutor_turn_started":
            active_audio_turn_id = payload.get("turn_id")
            with pending_judge_lock:
                turn_delivery_modes[active_audio_turn_id] = payload.get("delivery_mode", "audio")
        if msg_type == "audio_stop" and not payload.get("turn_id"):
            payload = {**payload, "turn_id": active_audio_turn_id}

        if msg_type == "text_complete":
            with pending_judge_lock:
                completed_text_turns.add(payload["turn_id"])

        if msg_type == "audio_chunk":
            browser_audio_active.set()

        if msg_type == "audio_stop":
            browser_audio_active.clear()

        asyncio.run_coroutine_threadsafe(ws_send(payload), loop)

    def clear_frontend_transcript():
        emit_from_thread({
            "type": "transcript_partial",
            "text": "",
        })
        emit_from_thread({
            "type": "captured_text",
            "text": "",
        })

    def reset_partial_state():
        nonlocal partial_frames, partial_last_emit_t, partial_last_text
        nonlocal partial_last_voice_t, partial_generation

        with partial_state_lock:
            partial_frames = []
            partial_last_emit_t = 0.0
            partial_last_text = ""
            partial_last_voice_t = 0.0

            # Any partial STT request already running becomes stale.
            # Its result will therefore not overwrite a completed turn.
            partial_generation += 1
    def reset_tts_probe_state():
        nonlocal tts_probe_frames
        tts_probe_frames = []
    def apply_config(config: dict):
        nonlocal args, conversation_memory, retriever, tts_engine, active_config, llm, stt_backend
        nonlocal last_applied_tts_backend, last_applied_llm_model

        next_config = config or {}
        next_args = build_pipeline_args(next_config)
        speech_url = None
        if _speech_resources is not None:
            if mic_enabled.is_set() and next_args.stt_backend != args.stt_backend:
                raise RuntimeError("Turn off the microphone before switching transcription models, then turn it on again.")
            matching_warmup = (next_args.tts_enabled and next_args.tts_backend == "breeze2"
                               and next_args.stt_backend == args.stt_backend
                               and (_audio_cpp_warmup.is_preparing(preparation_owner, "breeze2")
                                    or _audio_cpp_warmup.is_ready(preparation_owner, "breeze2")))
            if ((next_args.stt_backend != args.stt_backend or next_args.tts_backend != args.tts_backend
                    or not next_args.tts_enabled) and not matching_warmup):
                _audio_cpp_warmup.cancel_owner(preparation_owner)
            speech_url = _speech_resources.select(
                preparation_owner, next_args.stt_backend,
                next_args.tts_backend if next_args.tts_enabled else None,
            )
        active_config = next_config
        args = next_args

        config_changed = (
            last_applied_tts_backend is not None
            and (
                args.tts_backend != last_applied_tts_backend
                or args.llm_model != last_applied_llm_model
            )
        )

        if config_changed:
            print(
                f"[CONFIG CHANGE] Clearing stale playback/filter state: "
                f"tts {last_applied_tts_backend} -> {args.tts_backend}, "
                f"llm {last_applied_llm_model} -> {args.llm_model}"
            )

            conversation_delivery.finish(active_audio_turn_id, delivered=False)
            playback.stop_now()
            browser_audio_active.clear()
            tts_busy.clear()
            drain_after_tts.set()

            segmenter.reset()
            interrupt_segmenter.reset()
            reset_partial_state()
            reset_tts_probe_state()
            clear_frontend_transcript()

            # This is important: old assistant chunks from Kokoro should not be used
            # to reject the next user question after switching to Qwen3.
            try:
                playback.clear_chunk_tracking()
            except Exception as e:
                print(f"[CONFIG CHANGE] playback.clear_chunk_tracking failed: {e}")

        # LLM model from frontend.
        # This selects the remote server endpoint mapped to args.llm_model.
        #llm = get_llm_for_model(args.llm_model)

        try:
            llm = get_llm_for_model(args.llm_model)
        except Exception as e:
            print(f"[LLM CONFIG ERROR] {type(e).__name__}: {e}")
            llm = None
            emit_from_thread({
                "type": "error",
                "message": f"LLM server not reachable: {args.llm_server_url}",
            })

        
        # RAG on/off from frontend
        if args.rag:
            if retriever is None:
                print("\n[RAG CONFIG] Loading retriever because frontend enabled RAG")
                retriever = RagRetriever(RAG_CONFIG_PATH)
        else:
            print("\n[RAG CONFIG] Frontend disabled RAG")
            retriever = None

        # Conversation memory max turns from frontend
        conversation_memory.max_turns = (
            None if args.conversation_max_turns == 0 else args.conversation_max_turns
        )

        # TTS backend from frontend
        tts_engine = get_tts_engine_for_backend(args.tts_backend, speech_url) if args.tts_enabled else None
        stt_engine_selected = args.stt_backend
        stt_backend = get_stt_backend_for_backend(stt_engine_selected)
        # Record the initial configuration too, so later model switches
        # actually clear the previous playback and interruption state.
        last_applied_tts_backend = args.tts_backend
        last_applied_llm_model = args.llm_model
        print("\n[FRONTEND CONFIG APPLIED]")
        print(f"  stt_backend            : {args.stt_backend}")
        print(f"  llm_model              : {args.llm_model}")
        print(f"  llm_backend            : {args.llm_backend}")
        print(f"  llm_server_url         : {args.llm_server_url}")
        print(f"  tts_backend            : {args.tts_backend}")
        print(f"  speech_caption_mode    : {args.audio_cpp_captions}")
        if tts_engine is not None:
            print(f"  browser_segment_buffer : {bool(getattr(tts_engine, 'buffer_segment_playback', False))}")
            print(f"  browser_prebuffer_s    : {getattr(tts_engine, 'segment_prebuffer_seconds', None)}")
            print(f"  prebuffer_max_wait_ms  : {getattr(tts_engine, 'segment_prebuffer_max_wait_ms', None)}")
            print(f"  audio_cpp_server       : {getattr(getattr(tts_engine, 'cfg', None), 'base_url', 'N/A')}")
            print(f"  audio_cpp_backend      : {getattr(tts_engine, '_server_backend', None) or 'unknown'}")
            if args.tts_backend == "breeze2" and getattr(tts_engine, '_server_backend', None) == "cpu":
                emit_from_thread({"type": "tts_preparation", "model": "breeze2", "status": "cpu"})
        print(f"  rag                    : {args.rag}")
        print(f"  rag_top_k              : {args.rag_top_k}")
        print(f"  teaching_style         : {args.teaching_style}")
        print(f"  conversation_context   : {args.conversation_context}")
        print(f"  conversation_max_turns : {args.conversation_max_turns}")
        if args.tts_backend == "qwen3":
            print(f"  qwen3_speaker          : {args.qwen3_speaker}")
            print(f"  qwen3_language         : {args.qwen3_language}")

        payload = effective_config_payload(args)
        print(f"  teaching_prompt_version: {payload.get('teaching_prompt_version', 'unknown')}")
        payload["stt_backend"] = args.stt_backend

        emit_from_thread({
            "type": "config_applied",
            "data": payload,
        })
    def run_partial_transcription(
        audio_np: np.ndarray,
        engine,
        generation: int,
    ):
        nonlocal partial_last_text

        try:
            # Some local and HTTP STT backends are not safe for simultaneous calls.
            wait_started = time.perf_counter()
            with lock_for_stt(engine):
                with partial_state_lock:
                    if (session_closed.is_set() or generation != partial_generation
                            or final_stt_requested.is_set()):
                        return
                inference_started = time.perf_counter()
                transcribe_preview = getattr(engine, "transcribe_partial", engine.transcribe)
                res = transcribe_preview(
                    audio=audio_np,
                    sample_rate=TARGET_SR,
                    language=STT_LANGUAGE,
                    return_words=False,
                )
            if os.getenv("LLMTUTOR_LATENCY_DIAGNOSTICS") == "1":
                print(f"[PARTIAL STT TIMING] audio_s={len(audio_np) / TARGET_SR:.3f} "
                      f"lock_wait_s={inference_started - wait_started:.3f} "
                      f"inference_s={time.perf_counter() - inference_started:.3f}", flush=True)

            text = (res.text or "").strip()

            with partial_state_lock:
                # Ignore results belonging to an earlier or completed utterance.
                if session_closed.is_set() or generation != partial_generation:
                    if os.getenv("LLMTUTOR_LATENCY_DIAGNOSTICS") == "1":
                        print("[PARTIAL STT DROP] stale result", flush=True)
                    return

                if is_unusable_stt_text(text):
                    if partial_last_text:
                        partial_last_text = ""
                        emit_from_thread({"type": "transcript_partial", "text": ""})
                    return

                # Partial STT returns the complete current hypothesis.
                # Do not append it to the previous hypothesis.
                if not text or text == partial_last_text:
                    return

                partial_last_text = text
                # Queue the event while holding the generation lock, so a
                # finalized utterance cannot invalidate this result between
                # the stale check and event submission.
                emit_from_thread({
                    "type": "transcript_partial",
                    "text": text,
                })

        except Exception as e:
            print(f"[PARTIAL STT ERROR] {type(e).__name__}: {e}")

        finally:
            partial_inflight.clear()


    def maybe_emit_partial():
        nonlocal partial_last_emit_t

        # One preview request at a time. New audio continues entering partial_frames.
        if partial_inflight.is_set():
            return

        now = time.perf_counter()

        with partial_state_lock:
            if not partial_frames:
                return

            if now - partial_last_emit_t < PARTIAL_TRANSCRIBE_EVERY_S:
                return

            audio_bytes = b"".join(partial_frames)
            generation = partial_generation

        audio_np = pcm16_bytes_to_float32(audio_bytes)

        if len(audio_np) < int(TARGET_SR * PARTIAL_MIN_AUDIO_S):
            return

        with partial_state_lock:
            if generation != partial_generation or final_stt_requested.is_set():
                return
            partial_last_emit_t = now

        # A lightweight CPU model can update provisional text while the
        # selected recognizer and the GPU remain available for final STT/TTS.
        engine = select_preview_backend(stt_backend)

        partial_inflight.set()

        if os.getenv("LLMTUTOR_LATENCY_DIAGNOSTICS") == "1":
            print(f"[PARTIAL STT SCHEDULE] engine={getattr(engine, 'engine', type(engine).__name__)} "
                  f"audio_s={len(audio_np) / TARGET_SR:.3f}", flush=True)

        partial_executor.submit(
            run_partial_transcription,
            audio_np,
            engine,
            generation,
        )

    def transcribe_final(audio_np: np.ndarray) -> str:
        with lock_for_stt(stt_backend):
            res = stt_backend.transcribe(
                audio=audio_np,
                sample_rate=TARGET_SR,
                language=STT_LANGUAGE,
                return_words=False,
            )

        return (res.text or "").strip()


    def transcribe_final_timed(audio_np: np.ndarray) -> tuple[str, float]:
        nonlocal partial_generation
        stt_timer = Timer()
        # Discard pending previews before waiting for the model, so a stale
        # result cannot arrive after endpointing. The final call retains the
        # configured full-quality decoding.
        final_stt_requested.set()
        with partial_state_lock:
            partial_generation += 1
        try:
            with lock_for_stt(stt_backend):
                inference_started = time.perf_counter()
                res = stt_backend.transcribe(
                    audio=audio_np,
                    sample_rate=TARGET_SR,
                    language=STT_LANGUAGE,
                    return_words=False,
                )
        finally:
            final_stt_requested.clear()

        stt_time = stt_timer.elapsed()
        if os.getenv("LLMTUTOR_LATENCY_DIAGNOSTICS") == "1":
            print(f"[FINAL STT TIMING] audio_s={len(audio_np) / TARGET_SR:.3f} "
                  f"lock_wait_s={inference_started - stt_timer.t0:.3f} "
                  f"inference_s={time.perf_counter() - inference_started:.3f}", flush=True)
        return (res.text or "").strip(), stt_time

    def complete_interruption(attempt_turn_id, transcript, stt_time):
        """Cancel only a recognized interruption; otherwise resume the paused turn."""
        nonlocal interrupt_capture_mode, interrupt_capture_turn_id
        nonlocal interrupt_capture_started_at, interrupt_last_voice_at
        nonlocal interrupt_context_at_pause

        # A late recognizer result must never cancel a newer turn or undo a
        # deliberate stop/microphone shutdown while recognition was running.
        if (not interrupt_capture_mode or interrupt_capture_turn_id != attempt_turn_id
                or active_audio_turn_id != attempt_turn_id or session_closed.is_set()
                or not mic_enabled.is_set()):
            return False

        transcript = transcript.strip()
        if is_unusable_stt_text(transcript):
            print(f"[INTERRUPTION FILTER] Rejected empty or non-verbal final: {transcript}")
            transcript = ""
        # Generation may continue while playback is paused, so retain the
        # context from onset rather than collecting newer queued segments.
        last_chunks = interrupt_context_at_pause

        reset_partial_state()
        reset_tts_probe_state()
        interrupt_segmenter.reset()
        drain_after_tts.clear()
        interrupt_capture_mode = False
        interrupt_capture_turn_id = None
        interrupt_context_at_pause = []
        interrupt_capture_started_at = 0.0
        interrupt_last_voice_at = 0.0

        if transcript and is_valid_barge_in_text(transcript, last_chunks):
            # Commit only what had reached the browser at speech onset; the
            # backend may have synthesized additional segments ahead of playback.
            conversation_delivery.finish(attempt_turn_id, delivered=False, visible_at_stop=last_chunks)
            playback.stop_now()
            cancel_all_browser_delivery()
            browser_audio_active.clear()
            emit_from_thread({"type": "audio_stop", "turn_id": attempt_turn_id, "reason": "microphone"})
            emit_from_thread({"type": "barge_in_accepted", "text": transcript})
            emit_from_thread({"type": "stage", "value": "interrupted"})
            launch_pipeline(
                transcript=transcript,
                interruption_text=transcript,
                interrupted_chunks=last_chunks,
                stt_time=stt_time,
            )
        else:
            print(f"[BARGE-IN FILTER] Rejected final interruption candidate: {transcript}")
            clear_frontend_transcript()
            emit_from_thread({"type": "audio_resume", "turn_id": attempt_turn_id})
            emit_from_thread({
                "type": "stage",
                "value": "speaking" if (tts_busy.is_set() or browser_audio_active.is_set()) else "listening",
            })
        return True

    def launch_pipeline(
        transcript: str,
        interruption_text: str | None = None,
        interrupted_chunks: list[str] | None = None,
        stt_time: float = 0.0,
    ):

        if llm is None:
            print("[PIPELINE BLOCKED] LLM is not available. STT worked, but answer generation is skipped.")
            emit_from_thread({
                "type": "error",
                "message": f"Cannot answer yet: {args.llm_model} is not reachable at {args.llm_server_url}. Check its cluster job and SSH tunnel.",
            })
            emit_from_thread({
                "type": "stage",
                "value": "listening" if mic_enabled.is_set() else "idle",
            })
            return
        
        # Freeze selected config/components for this specific request.
        request_args = args
        request_llm = llm
        request_tts_engine = tts_engine
        request_retriever = retriever
        request_judge = None if _runtime_v1_bridge is not None else _runtime_evaluator
        request_cancel_event = threading.Event()
        request_turn_id = f"tutor-{uuid.uuid4().hex}"
        if not register_session_request(request_cancel_lock, request_cancel_events,
                                        session_closed, request_cancel_event):
            return
        warmup_turn = bool(request_args.tts_enabled)
        if warmup_turn:
            _audio_cpp_warmup.begin_turn()
            if (request_args.tts_backend == "breeze2"
                    and getattr(request_tts_engine, '_server_backend', None) == "cpu"):
                # begin_turn may have emitted a deferred preparation status;
                # show the route actually used by this turn afterwards.
                emit_from_thread({"type": "tts_preparation", "model": "breeze2", "status": "cpu"})

        def _job():
            # Only one pipeline may use the shared playback state at a time.
            with pipeline_lock:
                total_timer = Timer()
                pipeline_active.set()

                try:
                    if not request_cancel_event.is_set():
                        conversation_delivery.start(request_turn_id, transcript,
                                                    bool(getattr(request_args, "conversation_context", False)),
                                                    mode="audio" if request_args.tts_enabled else "text")
                    selected_tts = request_tts_engine
                    if request_args.tts_enabled and selected_tts is None:
                        selected_tts = get_tts_engine_for_backend(request_args.tts_backend)
                    if request_args.tts_enabled and request_args.tts_backend == "qwen3":
                        # Cached engines are shared; never mutate another session's voice.
                        selected_tts = selected_tts.with_voice(request_args.qwen3_speaker,
                                                               request_args.qwen3_language)

                    word_aligner = None
                    streaming_tracker = None
                    if request_args.tts_enabled and not request_args.stream_audio_immediately:
                        whisper_backend = get_stt_backend_for_backend("faster-whisper")
                        alignment_language = request_args.audio_cpp_caption_language

                        def word_aligner(text, audio, sample_rate):
                            wait_started = time.perf_counter()
                            with _whisper_inference_lock:
                                if playback.interrupted.is_set():
                                    return []
                                inference_started = time.perf_counter()
                                result = align_with_whisper(
                                    whisper_backend.model, text, audio, sample_rate, alignment_language,
                                )
                            if os.getenv("LLMTUTOR_LATENCY_DIAGNOSTICS") == "1":
                                print(f"[ALIGNMENT TIMING] audio_s={len(audio) / sample_rate:.3f} "
                                      f"lock_wait_s={inference_started - wait_started:.3f} "
                                      f"inference_s={time.perf_counter() - inference_started:.3f}", flush=True)
                            return result

                    if (request_args.tts_enabled and request_args.stream_audio_immediately
                            and request_args.audio_cpp_captions == "acoustic"):
                        streaming_tracker = live_caption_model(request_args.audio_cpp_caption_language)
                        if streaming_tracker is None:
                            print("[CAPTIONS] Word tracker is not ready or does not support this language; text will follow the segment audio.", flush=True)

                    run_llm_tts_pipeline(
                        transcript=transcript,
                        stt_time=stt_time,
                        total_timer=total_timer,
                        llm=request_llm,
                        tts_engine=selected_tts,
                        retriever=request_retriever,
                        args=request_args,
                        playback=playback,
                        pipeline_active=pipeline_active,
                        judge=request_judge,
                        evaluation_sink=candidate_ready_for_judge,
                        conversation_id=evaluation_conversation_id,
                        conversation_memory=conversation_memory,
                        tts_busy=tts_busy,
                        drain_after_tts=drain_after_tts,
                        interruption_text=interruption_text,
                        interrupted_chunks=interrupted_chunks,
                        request_cancel_event=request_cancel_event,
                        evaluation_turn_id=request_turn_id,
                        event_cb=emit_from_thread,
                        word_aligner=word_aligner,
                        streaming_caption_model=streaming_tracker,
                        defer_browser_memory=request_args.browser_audio,
                    )

                except Exception as e:
                    print(f"[TUTOR PIPELINE ERROR] {type(e).__name__}: {e}", flush=True)
                    emit_from_thread({
                        "type": "error",
                        "message": str(e),
                    })

                finally:
                    if warmup_turn:
                        _audio_cpp_warmup.end_turn()
                    with request_cancel_lock:
                        request_cancel_events.discard(request_cancel_event)
                    emit_from_thread({
                        "type": "assistant_done",
                        "turn_id": request_turn_id,
                    })

                    emit_from_thread({
                        "type": "stage",
                        "value": (
                            "listening"
                            if mic_enabled.is_set()
                            else "idle"
                        ),
                    })

                    pipeline_active.clear()

        try:
            threading.Thread(target=_job, daemon=True).start()
        except Exception:
            if warmup_turn:
                _audio_cpp_warmup.end_turn()
            with request_cancel_lock:
                request_cancel_events.discard(request_cancel_event)
            raise
    
    def worker():
        nonlocal interrupt_capture_mode, interrupt_counter, ignore_audio_until
        nonlocal interrupt_capture_turn_id
        nonlocal interrupt_context_at_pause
        nonlocal tts_probe_frames
        nonlocal interrupt_capture_started_at, interrupt_last_voice_at
        nonlocal last_final_user_text, last_final_user_at
        nonlocal partial_last_voice_t

        while not session_closed.is_set():
            try:
                frame_bytes, ts = q_frames.get(timeout=0.1)
            except queue.Empty:
                continue
            
            with request_cancel_lock:
                if not mic_enabled.is_set():
                    continue
                audio_processing.set()
            try:
                if not mic_enabled.is_set():
                    continue

                rms = frame_rms(frame_bytes)

                if interrupt_capture_mode:
                    # Browser audio is paused, not cancelled, until the speech is
                    # recognized and validated as a real interruption.
                    #
                    # Important:
                    # - Do not finalize after a fixed 1-second timeout.
                    # - Keep showing live partial transcription.
                    # - Finalize only after enough silence or a hard max duration.

                    now = time.monotonic()

                    partial_frames.append(frame_bytes)

                    # Live transcription while the user is still speaking.
                    # Barge-in onset already required sustained VAD speech.
                    maybe_emit_partial()

                    if rms >= INTERRUPT_CAPTURE_SILENCE_RMS:
                        interrupt_last_voice_at = now

                    capture_started = interrupt_capture_started_at or now
                    captured_s = now - capture_started
                    silence_s = now - interrupt_last_voice_at if interrupt_last_voice_at > 0 else 0.0

                    min_capture_reached = captured_s >= INTERRUPT_CAPTURE_MIN_S
                    silence_endpoint_reached = (
                        min_capture_reached
                        and interrupt_last_voice_at > 0
                        and silence_s >= INTERRUPT_CAPTURE_SILENCE_S
                    )
                    max_capture_reached = captured_s >= INTERRUPT_CAPTURE_MAX_S

                    if not silence_endpoint_reached and not max_capture_reached:
                        continue

                    audio_bytes = b"".join(partial_frames)
                    audio_np = pcm16_bytes_to_float32(audio_bytes)

                    attempt_turn_id = interrupt_capture_turn_id
                    transcript, stt_time = transcribe_final_timed(audio_np)
                    if not complete_interruption(attempt_turn_id, transcript, stt_time):
                        # A different turn may have begun while STT was running.
                        if interrupt_capture_turn_id == attempt_turn_id:
                            interrupt_capture_mode = False
                            interrupt_capture_turn_id = None
                            interrupt_context_at_pause = []
                            interrupt_capture_started_at = 0.0
                            interrupt_last_voice_at = 0.0
                            reset_partial_state()
                            reset_tts_probe_state()
                            interrupt_segmenter.reset()
                    continue
                if tts_busy.is_set() or browser_audio_active.is_set():
                    # Assistant/browser audio is active.
                    # Do not launch normal STT turns here.
                    # Pause on sustained speech, then cancel only when STT
                    # confirms a valid interruption. Rejected audio resumes.

                    if not active_audio_turn_id:
                        reset_tts_probe_state()
                        interrupt_counter = 0
                        continue

                    if tts_busy.is_set() and playback.seconds_since_tts_start() < BARGE_IN_GRACE_S:
                        reset_tts_probe_state()
                        interrupt_counter = 0
                        continue

                    tts_probe_frames.append(frame_bytes)

                    if len(tts_probe_frames) > BARGE_IN_PREROLL_FRAMES:
                        tts_probe_frames = tts_probe_frames[-BARGE_IN_PREROLL_FRAMES:]

                    now = time.monotonic()
                    try:
                        vad_speech = barge_in_vad.is_speech(frame_bytes, TARGET_SR)
                    except Exception as e:
                        print(f"[BARGE-IN VAD ERROR] {type(e).__name__}: {e}")
                        vad_speech = False

                    if vad_speech and rms >= BARGE_IN_RMS_THRESHOLD:
                        interrupt_counter += 1
                    else:
                        interrupt_counter = 0

                    if interrupt_counter < INTERRUPT_MIN_FRAMES:
                        continue

                    print(
                        "[BARGE-IN] Speech onset confirmed; "
                        f"pausing audio after {interrupt_counter} frames."
                    )

                    # Enter capture mode before notifying the browser. Its immediate
                    # browser_audio_finished acknowledgement must not drain the user's
                    # still-active utterance.
                    interrupt_capture_mode = True
                    interrupt_capture_turn_id = active_audio_turn_id
                    interrupt_context_at_pause = conversation_delivery.visible_chunks(interrupt_capture_turn_id)
                    interrupt_counter = 0
                    interrupt_last_voice_at = now

                    preroll_frames = list(tts_probe_frames)
                    preroll_samples = sum(len(frame) for frame in preroll_frames) // 2
                    preroll_s = preroll_samples / TARGET_SR
                    interrupt_capture_started_at = max(0.0, now - preroll_s)

                    reset_partial_state()
                    with partial_state_lock:
                        partial_frames.extend(preroll_frames)
                    reset_tts_probe_state()

                    # Do not activate the post-TTS drain while recording the barge-in.
                    drain_after_tts.clear()

                    segmenter.reset()
                    interrupt_segmenter.reset()

                    if interrupt_capture_turn_id:
                        emit_from_thread({"type": "audio_pause", "turn_id": interrupt_capture_turn_id})
                    emit_from_thread({"type": "stage", "value": "transcribing"})

                    # If the pre-roll is already long enough, schedule the first live
                    # hypothesis now; otherwise the next microphone frames will do it.
                    maybe_emit_partial()
                    continue
                if drain_after_tts.is_set():
                    _ = drain_queue(q_frames)
                    segmenter.reset()
                    interrupt_segmenter.reset()
                    reset_partial_state()
                    reset_tts_probe_state()
                    interrupt_counter = 0
                    ignore_audio_until = time.monotonic() + 0.8
                    drain_after_tts.clear()
                    continue

                if time.monotonic() < ignore_audio_until:
                    segmenter.reset()
                    interrupt_segmenter.reset()
                    reset_partial_state()
                    reset_tts_probe_state()
                    continue

                # Start the live preview after voice-level energy is detected.
                # Once started, retain quieter frames so word endings are not cut.
                normal_now = time.monotonic()

                if rms >= INTERRUPT_RMS_THRESHOLD:
                    partial_last_voice_t = normal_now

                if rms >= INTERRUPT_RMS_THRESHOLD or segmenter.in_speech or partial_frames:
                    if not partial_frames:
                        # The segmenter has processed frames only up to the
                        # previous iteration. Preserve its pre-roll, including
                        # a quiet speech onset, without duplicating this frame.
                        prior = segmenter.buffer if segmenter.in_speech else segmenter.pre
                        partial_frames.extend(frame.tobytes() for frame in prior)
                        emit_from_thread({"type": "stage", "value": "transcribing"})
                    partial_frames.append(frame_bytes)

                    if segmenter.in_speech and segmenter.voiced_ms >= MIN_VOICED_MS:
                        maybe_emit_partial()

                # A noise spike can start a preview without creating a valid VAD utterance.
                # Clear that abandoned preview after sustained silence.
                if (
                    partial_frames
                    and not segmenter.in_speech
                    and partial_last_voice_t > 0.0
                    and normal_now - partial_last_voice_t >= PARTIAL_SILENCE_RESET_S
                ):
                    reset_partial_state()
                    clear_frontend_transcript()

                utt = segmenter.process_frame(frame_bytes, ts)
                if utt is None:
                    continue

                if utt.voiced_ms < MIN_VOICED_MS:
                    reset_partial_state()
                    clear_frontend_transcript()
                    continue

                audio_np = utt.audio.astype(np.float32) / 32768.0
                transcript, stt_time = transcribe_final_timed(audio_np)

                reset_partial_state()
                segmenter.reset()

                
                if not is_valid_normal_user_text(transcript, audio_np):
                    clear_frontend_transcript()
                    continue

                # Only apply assistant-echo rejection while assistant/browser audio is actually active.
                # Otherwise repeated topic questions like "What is decision tree?" get falsely rejected
                # because old assistant chunks remain in playback history.
                if tts_busy.is_set() or browser_audio_active.is_set():
                    recent_assistant_chunks = playback.get_interrupt_context(n_finished=3)

                    if not is_valid_barge_in_text(transcript, recent_assistant_chunks):
                        print(f"[NORMAL FILTER] Rejected assistant echo as active-audio leakage: {transcript}")
                        clear_frontend_transcript()
                        continue

                norm_transcript = normalize_stt_text(transcript)
                now = time.monotonic()

                if (
                    norm_transcript
                    and norm_transcript == normalize_stt_text(last_final_user_text)
                    and now - last_final_user_at < 3.0
                ):
                    print(f"[DUPLICATE TURN FILTER] Ignored repeated final transcript: {transcript}")
                    reset_partial_state()
                    segmenter.reset()
                    continue

                if pipeline_active.is_set():
                    print(f"[NORMAL FILTER] Ignored normal user turn while pipeline is already active: {transcript}")
                    reset_partial_state()
                    segmenter.reset()
                    continue

                last_final_user_text = transcript
                last_final_user_at = now

                emit_from_thread({
                    "type": "user_transcript_final",
                    "text": transcript,
                })

                launch_pipeline(transcript=transcript, stt_time=stt_time)

                
            except Exception as e:
                print(f"[WORKER ERROR] {type(e).__name__}: {e}")
                if interrupt_capture_mode and interrupt_capture_turn_id:
                    emit_from_thread({"type": "audio_resume", "turn_id": interrupt_capture_turn_id})
                reset_partial_state()
                reset_tts_probe_state()
                segmenter.reset()
                interrupt_segmenter.reset()
                interrupt_capture_mode = False
                interrupt_capture_turn_id = None
                interrupt_context_at_pause = []
                interrupt_counter = 0
                interrupt_capture_started_at = 0.0
                interrupt_last_voice_at = 0.0
                emit_from_thread({
                    "type": "stage",
                    "value": "speaking" if (tts_busy.is_set() or browser_audio_active.is_set()) else ("listening" if mic_enabled.is_set() else "idle"),
                })
                continue
            finally:
                with request_cancel_lock:
                    audio_processing.clear()
    if _speech_resources is not None:
        def speech_session_busy():
            with request_cancel_lock:
                pending = bool(request_cancel_events)
            return (pending or pipeline_active.is_set() or audio_processing.is_set()
                    or partial_inflight.is_set()
                    or (session_closed.is_set() and worker_thread.is_alive()))
        _speech_resources.register(preparation_owner, speech_session_busy)

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    try:
        await ws_send({"type": "stage", "value": "idle"})

        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            action = data.get("action")
            config = data.get("config") or {}

            if action == "prepare_tts":
                model = data.get("model")
                # Cancel an earlier provisional claim before changing voices.
                # This never releases a selection already adopted by a turn.
                if _speech_resources is not None:
                    _audio_cpp_warmup.cancel_owner(preparation_owner)
                    await asyncio.to_thread(_speech_resources.cancel_preparation, preparation_owner)
                if model == "breeze2" and _speech_resources is not None:
                    selected_stt = data.get("stt_backend")
                    if (os.getenv("AUDIOCPP_PREWARM", "1") == "0" or selected_stt != "faster-whisper"
                            or args.stt_backend != selected_stt):
                        await ws_send({"type": "tts_preparation", "model": model, "status": "deferred"})
                        continue
                    token = uuid.uuid4().hex

                    def prepare_breeze_engine(cancelled, token=token, selected_stt=selected_stt):
                        deadline = time.monotonic() + 2.0
                        prepared = None
                        while not cancelled.is_set() and time.monotonic() < deadline:
                            prepared = _speech_resources.prepare_breeze(preparation_owner, selected_stt, token, cancelled)
                            if prepared is not None:
                                break
                            cancelled.wait(0.2)
                        if not prepared:
                            return None
                        if cancelled.is_set():
                            _speech_resources.cancel_preparation(preparation_owner, token)
                            return None
                        return _build_preparation_engine("breeze2")

                    def finish_breeze_preparation(status, token=token):
                        if status == "failed":
                            _speech_resources.fail_preparation(preparation_owner, token)
                        elif status != "ready":
                            _speech_resources.cancel_preparation(preparation_owner, token)

                    _audio_cpp_warmup.schedule(
                        preparation_owner, "breeze2", "", "",
                        lambda status: emit_from_thread({"type": "tts_preparation", "model": "breeze2", "status": status}),
                        prepare_engine=prepare_breeze_engine, on_finish=finish_breeze_preparation,
                    )
                    continue
                if (os.getenv("AUDIOCPP_PREWARM", "1") != "0"
                        and isinstance(model, str) and model in speech_models()):
                    voice = data.get("voice")
                    language = data.get("language")
                    voice = voice if voice in QWEN3_TTS_SPEAKERS else QWEN3_TTS_SPEAKER
                    language = language if language in QWEN3_TTS_LANGUAGES else QWEN3_TTS_LANGUAGE
                    _audio_cpp_warmup.schedule(
                        preparation_owner, model, voice, language,
                        lambda status, model=model: emit_from_thread({
                            "type": "tts_preparation", "model": model, "status": status,
                        }),
                    )
                continue

            if action == "cancel_tts_preparation":
                _audio_cpp_warmup.cancel_owner(preparation_owner)
                if _speech_resources is not None:
                    await asyncio.to_thread(_speech_resources.cancel_preparation, preparation_owner)
                continue

            if action == "clear_context":
                cleared = clear_context_if_idle(
                    conversation_memory, pipeline_lock, request_cancel_lock,
                    request_cancel_events, mic_enabled, audio_processing, browser_audio_active,
                )
                if cleared:
                    conversation_delivery.clear()
                await ws_send({"type": "context_cleared" if cleared else "context_clear_rejected"})
                continue

            if action == "barge_in":
                if not await apply_config_or_report(config, apply_config, ws_send):
                    continue

                text = (data.get("text") or "").strip()
                if not text:
                    await ws_send({"type": "error", "message": "Empty barge-in text."})
                    continue

                # Browser speech recognition can emit polite hallucinations such as
                # "Thank you very much" from silence or TTS echo. Do not stop/restart
                # the tutor for these.
                if is_unusable_stt_text(text):
                    print(f"[FRONTEND BARGE-IN FILTER] Rejected empty or non-verbal text: {text}")
                    clear_frontend_transcript()
                    await ws_send({
                        "type": "stage",
                        "value": "speaking" if (tts_busy.is_set() or browser_audio_active.is_set()) else "listening",
                    })
                    continue

                last_chunks = conversation_delivery.visible_chunks(active_audio_turn_id)

                if not is_valid_barge_in_text(text, last_chunks):
                    await ws_send({
                        "type": "stage",
                        "value": "speaking" if tts_busy.is_set() else "listening",
                    })
                    continue

                print("\n[BARGE-IN] Valid frontend user interruption")
                print(f"  text: {text}")

                reset_partial_state()

                await ws_send({
                    "type": "barge_in_accepted",
                    "text": text,
                })

                await ws_send({
                    "type": "stage",
                    "value": "interrupted",
                })

                conversation_delivery.finish(active_audio_turn_id, delivered=False, visible_at_stop=last_chunks)
                playback.stop_now()
                cancel_all_browser_delivery()
                segmenter.reset()
                interrupt_segmenter.reset()
                drain_after_tts.set()

                launch_pipeline(
                    transcript=text,
                    interruption_text=text,
                    interrupted_chunks=last_chunks,
                )
                continue


            if action in {"start_audio", "start_stream"}:
                if not await apply_config_or_report(config, apply_config, ws_send):
                    continue
                if (_speech_resources is not None and args.tts_enabled and args.tts_backend == "breeze2"
                        and getattr(getattr(tts_engine, 'cfg', None), 'base_url', '') == "http://127.0.0.1:8098"
                        and os.getenv("AUDIOCPP_PREWARM", "1") != "0"
                        and not _audio_cpp_warmup.is_preparing(preparation_owner, "breeze2")
                        and not _audio_cpp_warmup.is_ready(preparation_owner, "breeze2")):
                    # The prior selection-time request may have been deferred
                    # because the newly selected STT was not applied yet.
                    _audio_cpp_warmup.schedule(
                        preparation_owner, "breeze2", "", "",
                        lambda status: emit_from_thread({"type": "tts_preparation", "model": "breeze2", "status": status}),
                    )
                start_preview_backend()
                mic_enabled.set()
                reset_partial_state()
                await ws_send({"type": "stage", "value": "listening"})
                continue

            if action == "stop_audio":
                mic_enabled.clear()
                if interrupt_capture_mode and interrupt_capture_turn_id:
                    await ws_send({"type": "audio_resume", "turn_id": interrupt_capture_turn_id})
                interrupt_capture_mode = False
                interrupt_capture_turn_id = None
                interrupt_context_at_pause = []
                interrupt_counter = 0
                interrupt_capture_started_at = 0.0
                interrupt_last_voice_at = 0.0
                reset_partial_state()
                segmenter.reset()
                interrupt_segmenter.reset()
                await ws_send({"type": "stage", "value": "idle"})
                continue

            if action == "audio_frame":
                samples = data.get("data") or []
                if samples:
                    frame_np = np.array(samples, dtype=np.int16)
                    q_frames.put((frame_np.tobytes(), time.monotonic()))
                continue
            
            if action == "set_thinking":
                enabled = data.get("thinking_enabled")
                if isinstance(enabled, bool):
                    args = SimpleNamespace(**{**vars(args), "thinking_enabled": enabled})
                continue

            if action == "set_teaching_profile":
                revision = data.get("revision")
                if type(revision) is not int or not 0 <= revision <= 2**53 - 1:
                    await ws_send({"type": "teaching_profile_error", "message": "Invalid update identifier."})
                    continue
                try:
                    next_profile = update_profile(args, data.get("teaching_style"), data.get("teaching_prompt"))
                except ValueError as exc:
                    await ws_send({"type": "teaching_profile_error", "revision": revision, "message": str(exc)})
                    continue
                # Active turns already captured the previous namespace.
                args = next_profile
                active_config = {**active_config, "teaching_style": args.teaching_style,
                                 "teaching_prompt": args.teaching_prompt}
                await ws_send({"type": "teaching_profile_applied", "revision": revision,
                               "data": profile_metadata(args.teaching_style, args.teaching_prompt)})
                continue

            if action == "set_speech_output":
                enabled = data.get("tts_enabled")
                if isinstance(enabled, bool):
                    # Replace the namespace: a running turn holds its own snapshot.
                    args = SimpleNamespace(**{**vars(args), "tts_enabled": enabled})
                    active_config = {**active_config, "tts_enabled": enabled}
                continue

            if action == "browser_caption_progress":
                turn_id = data.get("turn_id")
                if isinstance(turn_id, str) and turn_id == active_audio_turn_id:
                    conversation_delivery.progress(turn_id, data.get("text"))
                continue

            if action == "browser_text_progress":
                turn_id = data.get("turn_id")
                if (isinstance(turn_id, str) and turn_id == active_audio_turn_id
                        and turn_delivery_modes.get(turn_id) == "text"):
                    conversation_delivery.progress(turn_id, data.get("text"))
                continue

            if action == "browser_text_finished":
                turn_id = data.get("turn_id")
                with pending_judge_lock:
                    is_text_turn = turn_delivery_modes.get(turn_id) == "text" and turn_id in completed_text_turns
                if is_text_turn:
                    # A hidden, incomplete or unsupported diagram is not a
                    # fully delivered answer. Older clients omit this flag.
                    conversation_delivery.confirm_text_complete(turn_id)
                    visual_failure = data.get("diagram_rendered") is False
                    resolve_browser_delivery(turn_id, delivered=not visual_failure, visual_failure=visual_failure)
                continue

            if action in {"browser_audio_finished", "browser_audio_interrupted"}:
                turn_id = data.get("turn_id")
                if not isinstance(turn_id, str) or not turn_id:
                    continue
                with pending_judge_lock:
                    is_audio_turn = turn_delivery_modes.get(turn_id) == "audio"
                if not is_audio_turn:
                    continue
                task6_record_event(evaluation_conversation_id, action, turn_id)
                resolve_browser_delivery(
                    turn_id, delivered=action == "browser_audio_finished"
                )
                # A delayed acknowledgement for an old turn must not clear
                # the active playback state of a newer turn.
                if turn_id != active_audio_turn_id:
                    continue
                browser_audio_active.clear()
                reset_tts_probe_state()

                if not interrupt_capture_mode:
                    drain_after_tts.set()
                    await ws_send({
                        "type": "stage",
                        "value": "listening" if mic_enabled.is_set() else "idle",
                    })

                continue


            if action == "interrupt":
                with request_cancel_lock:
                    for request_cancel_event in request_cancel_events:
                        request_cancel_event.set()
                playback.stop_now()
                cancel_all_browser_delivery()
                browser_audio_active.clear()
                drain_after_tts.set()

                interrupt_capture_mode = False
                interrupt_capture_turn_id = None
                interrupt_context_at_pause = []
                interrupt_counter = 0
                interrupt_capture_started_at = 0.0
                interrupt_last_voice_at = 0.0

                reset_partial_state()
                reset_tts_probe_state()
                segmenter.reset()
                interrupt_segmenter.reset()

                if active_audio_turn_id:
                    resolve_browser_delivery(active_audio_turn_id, delivered=False)
                    mode = turn_delivery_modes.get(active_audio_turn_id)
                    await ws_send({"type": "audio_stop" if mode == "audio" else "text_interrupted", "turn_id": active_audio_turn_id})
                await ws_send({"type": "stage", "value": "interrupted"})
                continue

            if action == "text_query":
                if not await apply_config_or_report(config, apply_config, ws_send):
                    continue
                text = (data.get("text") or "").strip()
                if not text:
                    await ws_send({"type": "error", "message": "Empty text query."})
                    continue

                reset_partial_state()
                launch_pipeline(transcript=text)
                continue

            await ws_send({"type": "error", "message": f"Unknown action: {action}"})

    except WebSocketDisconnect:
        pass

    finally:
        # A disconnected browser can leave both an active turn and turns
        # queued behind pipeline_lock. Prevent either from starting new work.
        close_session_requests(request_cancel_lock, request_cancel_events, session_closed)
        _audio_cpp_warmup.cancel_owner(preparation_owner)
        if _speech_resources is not None:
            _speech_resources.release(preparation_owner)
        cancel_all_browser_delivery()
        conversation_delivery.clear()
        mic_enabled.clear()
        playback.stop_now()
        reset_partial_state()
        partial_executor.shutdown(
            wait=False,
            cancel_futures=True,
        )
