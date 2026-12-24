"""Локальное хранилище бесед и их индекс."""

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fcntl import LOCK_EX, flock
from pathlib import Path
from uuid import UUID, uuid4

from .context_window import ContextSummary
from .json_files import write_json
from .usage import TokenUsage, TurnUsage


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    updated_at: str

    def label(self, number: int) -> str:
        updated = datetime.fromisoformat(self.updated_at).astimezone()
        return f"{number}. {self.title} · {updated:%d.%m.%Y %H:%M}"


class ConversationStore:
    def __init__(self, root: Path):
        self.root = root

    @contextmanager
    def _locked(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.root / ".lock").open("a") as lock:
            flock(lock, LOCK_EX)
            yield

    def load(self, conversation_id: str) -> tuple[Conversation, list[dict], list[TurnUsage], ContextSummary | None]:
        try:
            normalized_id = str(UUID(conversation_id))
        except ValueError as exc:
            raise ValueError("Не удалось прочитать идентификатор сохранённой беседы.") from exc
        path = self.root / normalized_id / "history.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError(f"Беседа {normalized_id} не найдена.") from exc
        turn_usage = [
            TurnUsage(
                turn["message_index"],
                [TokenUsage(**request) if request is not None else None for request in turn["requests"]],
            )
            for turn in data.get("turn_usage", [])
        ]
        summary_data = data.get("summary")
        summary = ContextSummary(**summary_data) if summary_data is not None else None
        return Conversation(**data["conversation"]), data["messages"], turn_usage, summary

    def _write_index(self, conversations: list[Conversation]) -> None:
        conversations.sort(key=lambda entry: (entry.updated_at, entry.id), reverse=True)
        write_json(self.root / "index.json", [asdict(entry) for entry in conversations])

    def _read_index(self) -> list[Conversation]:
        histories = {path.parent.name: path for path in self.root.glob("*/history.json")}
        index = self.root / "index.json"
        try:
            index_time = index.stat().st_mtime_ns
            entries = [Conversation(**entry) for entry in json.loads(index.read_text(encoding="utf-8"))]
            if {entry.id for entry in entries} == histories.keys() and all(
                path.stat().st_mtime_ns < index_time for path in histories.values()
            ):
                return entries
        except (FileNotFoundError, ValueError, TypeError):
            pass

        conversations = [self.load(conversation_id)[0] for conversation_id in histories]
        self._write_index(conversations)
        return conversations

    def list(self) -> list[Conversation]:
        if not self.root.exists():
            return []
        with self._locked():
            return self._read_index()

    def save(
        self, previous: Conversation | None, messages: list[dict], turn_usage: list[TurnUsage],
        *, summary: ContextSummary | None = None,
    ) -> Conversation:
        conversation_id = previous.id if previous else str(uuid4())
        title = previous.title if previous else " ".join(messages[0]["content"].split())[:80]
        with self._locked():
            if previous is not None and self.load(conversation_id)[0] != previous:
                raise ValueError("Беседа обновилась в другом процессе. Загрузи её заново через /resume.")
            conversations = self._read_index()
            entry = Conversation(conversation_id, title, datetime.now(timezone.utc).isoformat())
            directory = self.root / conversation_id
            directory.mkdir(mode=0o700, exist_ok=True)
            write_json(directory / "history.json", {
                "conversation": asdict(entry),
                "messages": messages,
                "turn_usage": [asdict(turn) for turn in turn_usage],
                "summary": asdict(summary) if summary is not None else None,
            })
            try:
                self._write_index([entry, *(item for item in conversations if item.id != conversation_id)])
            except OSError:
                # История уже сохранена. Следующий /resume восстановит индекс.
                pass
        return entry
