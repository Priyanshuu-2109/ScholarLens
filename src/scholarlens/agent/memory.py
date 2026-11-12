"""Short-term conversation memory (per session, last N turns, in-process)."""

from __future__ import annotations

import threading
from collections import OrderedDict, deque


class ConversationStore:
    def __init__(self, max_turns: int = 4, max_sessions: int = 1000) -> None:
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self._data: OrderedDict[str, deque[tuple[str, str]]] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            turns = self._data.setdefault(session_id, deque(maxlen=self.max_turns))
            turns.append((question, answer))
            self._data.move_to_end(session_id)
            while len(self._data) > self.max_sessions:
                self._data.popitem(last=False)

    def history(self, session_id: str | None) -> list[dict[str, str]]:
        if not session_id:
            return []
        with self._lock:
            turns = list(self._data.get(session_id, []))
        msgs: list[dict[str, str]] = []
        for q, a in turns:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        return msgs

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._data.pop(session_id, None)


_store: ConversationStore | None = None


def get_conversations(max_turns: int = 4) -> ConversationStore:
    global _store
    if _store is None:
        _store = ConversationStore(max_turns)
    return _store
