"""Exercise remote LLM admission and disconnect with real local HTTP sockets."""
import ast
import asyncio
import json
import queue
import socket
import threading
import time
import types
import unittest
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from llm.llmcli.providers.remote_http import RemoteHTTPProvider


def load_events(fake_model, lock):
    path = Path(__file__).resolve().parents[2] / 'app/remote_llm_server.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'cancellable_events')
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), function], type_ignores=[])
    env = {'asyncio': asyncio, 'json': json, 'queue': queue, 'threading': threading, 'time': time,
           'LLM_LOCK': lock, 'LLM': fake_model, '_STREAM_END': object()}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), env)
    return env['cancellable_events']


class FakeModel:
    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.closed = threading.Event()
        self.hold_after_first = False
    def stream_events(self, prompt):
        self.calls.append(prompt)
        self.started.set()
        try:
            yield {'delta': 'first'}
            if self.hold_after_first:
                self.release.wait(3)
            yield {'delta': 'second'}
            yield {'done': True, 'finish_reason': 'stop'}
        finally:
            self.closed.set()


class RemoteDisconnectTest(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.lock = threading.Lock()
        self.request_received = threading.Event()
        events = load_events(self.model, self.lock)
        app = FastAPI()
        @app.post('/stream')
        async def stream(request: Request):
            body = await request.json()
            self.request_received.set()
            return StreamingResponse(events(body['prompt']), media_type='application/x-ndjson')
        self.sock = socket.socket()
        self.sock.bind(('127.0.0.1', 0))
        self.sock.listen(128)
        self.port = self.sock.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, log_level='error', lifespan='off'))
        self.thread = threading.Thread(target=lambda: self.server.run(sockets=[self.sock]), daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 3
        while not self.server.started and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(self.server.started)
        self.url = f'http://127.0.0.1:{self.port}/stream'

    def tearDown(self):
        self.model.release.set()
        if self.lock.locked():
            # Tests arrange that no worker is using the model before teardown.
            self.lock.release()
        self.server.should_exit = True
        self.thread.join(3)
        self.sock.close()

    def test_disconnect_while_waiting_does_not_start_stale_generation(self):
        self.lock.acquire()
        with httpx.Client(timeout=2, trust_env=False) as client:
            with client.stream('POST', self.url, json={'prompt':'stale'}) as response:
                self.assertEqual(response.status_code, 200)
        # Allow ASGI to deliver the disconnect before freeing the model.
        time.sleep(.3)
        self.lock.release()
        time.sleep(.3)
        self.assertEqual(self.model.calls, [])
        with httpx.Client(timeout=2, trust_env=False) as client:
            response = client.post(self.url, json={'prompt':'fresh'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.model.calls, ['fresh'])
        self.assertEqual([json.loads(line).get('delta') for line in response.text.splitlines()][:2], ['first', 'second'])

    def test_disconnect_during_generation_releases_lock_after_native_call(self):
        self.model.hold_after_first = True
        with httpx.Client(timeout=2, trust_env=False) as client:
            with client.stream('POST', self.url, json={'prompt':'active'}) as response:
                self.assertIn('first', next(response.iter_lines()))
                self.assertTrue(self.model.started.wait(1))
        time.sleep(.2)
        self.assertTrue(self.lock.locked(), 'must retain model lock while native generation is active')
        self.model.release.set()
        self.assertTrue(self.model.closed.wait(2))
        deadline = time.monotonic() + 2
        while self.lock.locked() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(self.lock.locked())

    def test_tutor_cancellation_closes_http_and_discards_a_queued_request(self):
        self.lock.acquire()
        cancel = threading.Event()
        output, errors = [], []
        provider = RemoteHTTPProvider(f'http://127.0.0.1:{self.port}', connect_timeout=1, read_timeout=3)
        def consume():
            try: output.extend(provider.stream_with_cancel_metrics('stale', cancel))
            except Exception as exc: errors.append(exc)
        worker = threading.Thread(target=consume)
        worker.start()
        self.assertTrue(self.request_received.wait(2))
        cancel.set()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        time.sleep(.2)
        self.lock.release()
        time.sleep(.2)
        self.assertEqual(self.model.calls, [])
        self.assertEqual(output, [])
        self.assertEqual(errors, [])


if __name__ == '__main__': unittest.main()
