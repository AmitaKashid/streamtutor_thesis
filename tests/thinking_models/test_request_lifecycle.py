"""Exercise the browser session's cancellation and registration race."""
import threading
import unittest
from app.request_lifecycle import close_session_requests, register_session_request


class RequestLifecycleTest(unittest.TestCase):
    def test_disconnect_cancels_active_and_queued_requests(self):
        lock, pending, closed = threading.Lock(), set(), threading.Event()
        active, queued = threading.Event(), threading.Event()
        self.assertTrue(register_session_request(lock, pending, closed, active))
        self.assertTrue(register_session_request(lock, pending, closed, queued))
        close_session_requests(lock, pending, closed)
        self.assertTrue(active.is_set())
        self.assertTrue(queued.is_set())
        self.assertFalse(register_session_request(lock, pending, closed, threading.Event()))

    def test_registration_racing_disconnect_is_rejected_or_cancelled(self):
        lock, pending, closed = threading.Lock(), set(), threading.Event()
        barrier = threading.Barrier(21)
        attempts = [(threading.Event(), []) for _ in range(20)]
        def register(event, result):
            barrier.wait()
            result.append(register_session_request(lock, pending, closed, event))
        workers = [threading.Thread(target=register, args=item) for item in attempts]
        for worker in workers: worker.start()
        barrier.wait()
        close_session_requests(lock, pending, closed)
        for worker in workers: worker.join(2)
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        for event, result in attempts:
            self.assertEqual(len(result), 1)
            if result[0]: self.assertTrue(event.is_set())


if __name__ == '__main__': unittest.main()
