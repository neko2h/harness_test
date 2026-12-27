"""Локальная трассировка ходов беседы."""

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from fcntl import LOCK_EX, flock
from pathlib import Path
from time import monotonic
from uuid import uuid4


class TurnTrace:
    def __init__(self, path: Path | None):
        self.path = path
        self.turn_id = str(uuid4())
        self.step = 0

    def _append(self, event: dict) -> None:
        if self.path is None:
            return
        line = json.dumps({
            "turn_id": self.turn_id,
            "time": datetime.now(timezone.utc).isoformat(),
            **event,
        }, ensure_ascii=False)
        try:
            with self.path.open("a+b") as file:
                flock(file, LOCK_EX)
                # Отделяем оборванную запись, если процесс завершился посреди записи строки.
                end = file.seek(0, 2)
                if end:
                    file.seek(end - 1)
                    if file.read(1) != b"\n":
                        file.write(b"\n")
                file.write((line + "\n").encode("utf-8"))
        except OSError:
            logging.getLogger(__name__).debug("Could not write conversation trace", exc_info=True)

    @contextmanager
    def span(self, event: str, **fields: object):
        self.step += 1
        base = {"event": event, "step": self.step, **fields}
        self._append({**base, "phase": "started"})
        started = monotonic()
        details: dict = {}
        status = "ok"
        try:
            yield details
        except KeyboardInterrupt:
            status = "cancelled"
            raise
        except Exception as exc:
            status = "error"
            details["error_type"] = type(exc).__name__
            raise
        finally:
            self._append({
                **base, "phase": "finished", "status": status,
                "duration_ms": round((monotonic() - started) * 1000), **details,
            })
