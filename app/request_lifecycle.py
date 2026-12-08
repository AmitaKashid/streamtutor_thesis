"""Track browser-turn cancellation across connection shutdown races."""


def register_session_request(lock, pending, closed, event) -> bool:
    with lock:
        if closed.is_set():
            return False
        pending.add(event)
        return True


def close_session_requests(lock, pending, closed) -> None:
    # Under the same lock as registration: a turn is either rejected or
    # included in the cancellation set, even if disconnection races with it.
    with lock:
        closed.set()
        for event in pending:
            event.set()
