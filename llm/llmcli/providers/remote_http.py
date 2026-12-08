from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional
import asyncio
import json
import time

import httpx
import requests

from .base import GenerationLengthLimitError, LLMProvider, GenerationResult
from .stream_lines import iter_stream_lines

SLOW_LLM_WARNING_S = 8.0


class _StreamCancelled(Exception):
    pass


async def _wait_or_cancel(awaitable, cancel_event, timeout, on_wait=None):
    """Cancel an outstanding HTTP read even when no token has arrived yet."""
    task = asyncio.ensure_future(awaitable)
    started = asyncio.get_running_loop().time()
    deadline = started + timeout
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise _StreamCancelled()
            now = asyncio.get_running_loop().time()
            if on_wait is not None and now - started >= SLOW_LLM_WARNING_S:
                on_wait(now - started)
                on_wait = None
            remaining = deadline - now
            if remaining <= 0:
                raise TimeoutError(f"The selected LLM sent no data for {timeout:g} seconds. Check its cluster job and tunnel.")
            done, _ = await asyncio.wait({task}, timeout=min(0.1, remaining))
            if done:
                return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@dataclass
class RemoteHTTPProvider(LLMProvider):
    base_url: str
    connect_timeout: float = 3.0
    read_timeout: float = 120.0
    system_prompt: Optional[str] = None  # kept for interface compatibility

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def healthcheck(self) -> bool:
        try:
            resp = requests.get(
                self._url("/health"),
                timeout=(self.connect_timeout, self.connect_timeout),
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("status") == "ok"
        except Exception:
            return False

    def generate(self, user_text: str) -> GenerationResult:
        """
        Non-streaming API for batch mode or debugging.
        Expects server response JSON:
        {
          "text": "...",
          "prompt_tokens": 123,
          "new_tokens": 45,
          "total_seconds": 1.23
        }
        """
        t0 = time.perf_counter()

        resp = requests.post(
            self._url("/generate"),
            json={"prompt": user_text},
            timeout=(self.connect_timeout, self.read_timeout),
        )
        resp.raise_for_status()
        data = resp.json()

        total_seconds = float(data.get("total_seconds", time.perf_counter() - t0))
        prompt_tokens = int(data.get("prompt_tokens", 0))
        new_tokens = int(data.get("new_tokens", 0))
        text = (data.get("text") or "").strip()

        raw_value = data.get("raw_text")
        raw_text = str(raw_value) if raw_value is not None else None
        protocol_value = data.get("response_protocol")
        response_protocol = (
            str(protocol_value) if protocol_value is not None else None
        )
        error_value = data.get("protocol_error")
        protocol_error = str(error_value) if error_value is not None else None

        tps = (new_tokens / total_seconds) if total_seconds > 0 and new_tokens > 0 else 0.0

        return GenerationResult(
            text=text,
            total_seconds=total_seconds,
            prompt_tokens=prompt_tokens,
            new_tokens=new_tokens,
            tokens_per_second=tps,
            raw_text=raw_text,
            response_protocol=response_protocol,
            protocol_error=protocol_error,
        )

    def stream(self, user_text: str) -> Iterator[str]:
        yield from self.stream_with_metrics(user_text)

    async def _cancellable_events(self, user_text, cancel_event, on_server_metrics, on_wait):
        timeout = httpx.Timeout(connect=self.connect_timeout, read=None,
                                write=self.connect_timeout, pool=self.connect_timeout)
        warned = False
        def warn_once(seconds):
            nonlocal warned
            if not warned and on_wait is not None:
                warned = True
                on_wait(seconds)
        first_delta = False
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            stream = client.stream('POST', self._url('/stream'), json={'prompt': user_text})
            response = await _wait_or_cancel(stream.__aenter__(), cancel_event,
                                             self.connect_timeout + self.read_timeout, warn_once)
            lines = None
            try:
                response.raise_for_status()
                lines = response.aiter_lines().__aiter__()
                while True:
                    try:
                        line = await _wait_or_cancel(lines.__anext__(), cancel_event, self.read_timeout,
                                                     None if first_delta else warn_once)
                    except StopAsyncIteration:
                        raise RuntimeError('Remote model stream ended without completion')
                    if not line:
                        continue
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        raise RuntimeError('Remote model returned an invalid stream event')
                    if data.get('error'):
                        raise RuntimeError('Remote model generation failed')
                    if data.get('done'):
                        reason = data.get('finish_reason')
                        if reason == 'length':
                            raise GenerationLengthLimitError('Remote model generation ended: length')
                        if reason and reason != 'stop':
                            raise RuntimeError(f'Remote model generation ended: {reason}')
                        if reason == 'stop' and on_server_metrics and isinstance(data.get('metrics'), dict):
                            on_server_metrics(data['metrics'])
                        return
                    delta = data.get('delta')
                    if delta:
                        first_delta = True
                        yield delta
            finally:
                if lines is not None:
                    await lines.aclose()
                await stream.__aexit__(None, None, None)

    def stream_with_cancel_metrics(self, user_text, cancel_event, on_server_metrics=None, on_wait=None):
        """Stream with interruptible connection/read waits and request-local state."""
        if cancel_event is not None and cancel_event.is_set():
            return
        loop = asyncio.new_event_loop()
        events = self._cancellable_events(user_text, cancel_event, on_server_metrics, on_wait)
        try:
            while cancel_event is None or not cancel_event.is_set():
                try:
                    yield loop.run_until_complete(events.__anext__())
                except (StopAsyncIteration, _StreamCancelled):
                    return
                except httpx.TimeoutException as exc:
                    raise TimeoutError(f"Could not communicate with the selected LLM at {self.base_url}. Check its cluster job and tunnel.") from exc
                except httpx.RequestError as exc:
                    raise RuntimeError(f"Lost the connection to the selected LLM at {self.base_url}. Check its cluster job and tunnel.") from exc
        finally:
            try:
                loop.run_until_complete(events.aclose())
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()

    def stream_with_metrics(self, user_text: str, on_server_metrics=None) -> Iterator[str]:
        """Consume NDJSON; old servers remain supported but cannot verify success."""
        with requests.post(self._url("/stream"), json={"prompt": user_text},
                           timeout=(self.connect_timeout, self.read_timeout), stream=True) as resp:
            resp.raise_for_status()
            done = False
            for line in iter_stream_lines(resp):
                if not line:
                    continue
                data = json.loads(line.decode('utf-8'))
                if data.get('error'):
                    raise RuntimeError('Remote model generation failed')
                if data.get('done'):
                    done = True
                    reason = data.get('finish_reason')
                    if reason == 'length':
                        raise GenerationLengthLimitError('Remote model generation ended: length')
                    if reason and reason != 'stop':
                        raise RuntimeError(f'Remote model generation ended: {reason}')
                    if reason == 'stop' and on_server_metrics and isinstance(data.get('metrics'), dict):
                        on_server_metrics(data['metrics'])
                    break
                delta = data.get('delta')
                if delta:
                    yield delta
            if not done:
                raise RuntimeError('Remote model stream ended without completion')
