"""Thread-safe queue for user updates during a turn."""

from threading import Lock


class TurnInput:
    def __init__(self):
        self._lock = Lock()
        self._messages: list[str] = []
        self._closed = False

    def submit(self, text: str) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._messages.append(text)
            return True

    def restore(self, messages: list[str]) -> None:
        with self._lock:
            self._messages[:0] = messages

    def snapshot(self) -> list[str]:
        with self._lock:
            return self._messages.copy()

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._messages)

    def take(self, *, finish_if_empty: bool = False) -> list[str]:
        with self._lock:
            messages, self._messages = self._messages, []
            if finish_if_empty and not messages:
                self._closed = True
            return messages

    def close(self) -> list[str]:
        with self._lock:
            self._closed = True
            messages, self._messages = self._messages, []
            return messages
