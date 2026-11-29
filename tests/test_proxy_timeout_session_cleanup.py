from c2kv_eval.portable import proxy


class _Backend:
    def __init__(self):
        self.closed = []

    def close_history_session(self, session_id):
        self.closed.append(session_id)


def test_timeout_discards_only_matching_session():
    old_backend = proxy.BACKEND
    backend = _Backend()
    proxy.BACKEND = backend
    try:
        with proxy.STATE.lock:
            proxy.STATE.history_sessions = {"case-a": "session-a"}
            proxy.STATE.history_session_last_seen = {"case-a": 1.0}
        assert not proxy._discard_history_session("case-a", "stale-session")
        assert proxy.STATE.history_sessions == {"case-a": "session-a"}
        assert backend.closed == []

        assert proxy._discard_history_session("case-a", "session-a")
        assert proxy.STATE.history_sessions == {}
        assert proxy.STATE.history_session_last_seen == {}
        assert backend.closed == ["session-a"]
    finally:
        proxy.BACKEND = old_backend
        with proxy.STATE.lock:
            proxy.STATE.history_sessions.clear()
            proxy.STATE.history_session_last_seen.clear()
