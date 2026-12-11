"""Prepare the selected voice while the tutor is idle.

audio.cpp lazily loads models on the first synthesis request. A tiny discarded
request can move this cost to the time between selecting a voice and asking a
question. Preparation is best effort: real turns cancel it, and it never waits
for a busy server. Cancellation cannot guarantee that native inference already
in progress has stopped on the remote audio.cpp server.
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Callable

from tts.audio_cpp_engine import _busy_error, _server_lock
from tts.base_engine import StreamingTextChunk


class _PreparationDeferred(Exception):
    pass


class AudioCppWarmup:
    def __init__(self, factory: Callable, *, debounce_s: float = 0.7):
        self.factory = factory
        self.debounce_s = debounce_s
        self._condition = threading.Condition()
        self._generation = 0
        self._active_turns = 0
        self._pending = None
        self._running = None
        self._thread = None
        self._closed = False
        self._last_ready = None

    @staticmethod
    def _notify(callback, status):
        try:
            callback(status)
        except Exception:
            # A disconnected browser must not affect synthesis or the worker.
            pass

    def schedule(self, owner, model, voice, language, callback, *, prepare_engine=None, on_finish=None):
        """Coalesce rapid changes; only the newest selection is prepared."""
        with self._condition:
            if self._closed:
                return
            self._generation += 1
            self._last_ready = None
            generation = self._generation
            if self._running is not None:
                self._running[1].set()
            self._pending = (generation, owner, model, voice, language, callback,
                             time.monotonic() + self.debounce_s, prepare_engine, on_finish)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="tts-preparation", daemon=True)
                self._thread.start()
            self._condition.notify_all()
        self._notify(callback, "preparing")

    def begin_turn(self):
        """Give a real turn priority, including while it waits on the LLM."""
        callbacks = []
        with self._condition:
            self._active_turns += 1
            self._last_ready = None
            self._generation += 1
            if self._pending is not None:
                callbacks.append(self._pending[5])
                self._pending = None
            if self._running is not None:
                self._running[1].set()
                callbacks.append(self._running[2])
            self._condition.notify_all()
        for callback in callbacks:
            self._notify(callback, "deferred")

    def end_turn(self):
        with self._condition:
            if self._active_turns <= 0:
                raise RuntimeError("Unbalanced audio.cpp turn preparation")
            self._active_turns -= 1
            self._condition.notify_all()

    def cancel_owner(self, owner):
        with self._condition:
            if self._last_ready is not None and self._last_ready[0] == owner:
                self._last_ready = None
            if self._pending is not None and self._pending[1] == owner:
                self._generation += 1
                self._pending = None
            if self._running is not None and self._running[0] == owner:
                # Do not invalidate a newer pending selection from another
                # browser just because an older session disconnected.
                if self._pending is None and self._running[3] == self._generation:
                    self._generation += 1
                self._running[1].set()
            self._condition.notify_all()

    def is_preparing(self, owner, model):
        with self._condition:
            return bool((self._pending is not None and self._pending[1:3] == (owner, model))
                        or (self._running is not None and self._running[0] == owner
                            and self._running[4] == model and not self._running[1].is_set()))

    def is_ready(self, owner, model):
        with self._condition:
            return self._last_ready == (owner, model)

    def close(self):
        with self._condition:
            self._closed = True
            self._last_ready = None
            self._pending = None
            if self._running is not None:
                self._running[1].set()
            self._condition.notify_all()

    def _run(self):
        while True:
            with self._condition:
                while not self._closed and (self._pending is None or self._active_turns):
                    self._condition.wait()
                if self._closed:
                    return
                pending = self._pending
                remaining = pending[6] - time.monotonic()
                if remaining > 0:
                    self._condition.wait(remaining)
                    continue
                self._pending = None
                generation, owner, model, voice, language, callback, _, prepare_engine, on_finish = pending
                cancelled = threading.Event()
                self._running = (owner, cancelled, callback, generation, model)

            status = "failed"
            try:
                engine = prepare_engine(cancelled) if prepare_engine is not None else self.factory(model)
                if engine is None:
                    raise _PreparationDeferred()
                if model == "qwen3":
                    engine = engine.with_voice(voice, language)
                # Warmup is lower priority than an ordinary turn and must not
                # queue behind external requests on a busy server.
                engine.cfg = replace(engine.cfg, busy_wait_s=0)
                engine.set_cancel_event(cancelled)
                engine.load()
                # Identity preparation may wait for another creator; do not
                # hold the server admission lock while waiting for it.
                with self._condition:
                    allowed = (not self._closed and not cancelled.is_set()
                               and not self._active_turns and generation == self._generation)
                if not allowed:
                    raise _PreparationDeferred()
                prepare_voice = getattr(engine, "prepare_breeze_voice", None)
                if prepare_voice is not None and not prepare_voice():
                    raise _PreparationDeferred()
                server_lock = _server_lock(engine.cfg.base_url)
                acquired = server_lock.acquire(blocking=False)
                if not acquired:
                    status = "deferred"
                else:
                    try:
                        with self._condition:
                            allowed = (not self._closed and not cancelled.is_set()
                                       and not self._active_turns and generation == self._generation)
                        if not allowed:
                            status = "deferred"
                        else:
                            print(f"[TTS PREPARE] Warming {model} in the background.", flush=True)
                            chunks = 0
                            for _audio, _rate in engine.stream_text([
                                StreamingTextChunk("Hello there.", flush=True, is_final=True)
                            ]):
                                chunks += 1
                                if cancelled.is_set():
                                    break
                            status = "ready" if chunks and not cancelled.is_set() else "deferred"
                    finally:
                        server_lock.release()
            except _PreparationDeferred:
                status = "deferred"
            except Exception as exc:
                if (cancelled.is_set() or "audio.cpp is still busy" in str(exc).lower()
                        or _busy_error(str(exc))):
                    status = "deferred"
                else:
                    print(f"[TTS PREPARE] {model}: {type(exc).__name__}: {exc}", flush=True)
            finally:
                if on_finish is not None:
                    try:
                        on_finish(status)
                    except Exception as exc:
                        print(f"[TTS PREPARE] Cleanup failed: {type(exc).__name__}: {exc}", flush=True)
                with self._condition:
                    current = not self._closed and generation == self._generation
                    if current and status == "ready" and not cancelled.is_set():
                        self._last_ready = (owner, model)
                    self._running = None
                    self._condition.notify_all()
                if current:
                    print(f"[TTS PREPARE] {model}: {status}.", flush=True)
                    self._notify(callback, status)
