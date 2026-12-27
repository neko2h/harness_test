"""Local conversation storage and index."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from uuid import UUID, uuid4

from .localization import tr
from .context_window import ContextSummary
from .json_files import write_json
from .usage import TokenUsage, TurnUsage


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    updated_at: str
    project: str | None = None

    def label(self, number: int) -> str:
        updated = datetime.fromisoformat(self.updated_at).astimezone()
        return f"{number}. {self.title} · {updated:%d.%m.%Y %H:%M}"


@dataclass(frozen=True)
class PendingTurn:
    message_index: int
    running_tool_id: str | None = None
    tool_statuses: dict[str, str] = field(default_factory=dict)
    queued_input: list[str] = field(default_factory=list)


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
        conversation, messages, usage, summary, _ = self.load_state(conversation_id)
        return conversation, messages, usage, summary

    def load_state(
        self, conversation_id: str,
    ) -> tuple[Conversation, list[dict], list[TurnUsage], ContextSummary | None, PendingTurn | None]:
        try:
            normalized_id = str(UUID(conversation_id))
        except ValueError as exc:
            raise ValueError(tr(
                "Не удалось прочитать идентификатор сохранённой беседы.",
                "Could not read the saved conversation ID.",
            )) from exc
        path = self.root / normalized_id / "history.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError(tr(
                f"Беседа {normalized_id} не найдена.",
                f"Conversation {normalized_id} was not found.",
            )) from exc
        turn_usage = [
            TurnUsage(
                turn["message_index"],
                [TokenUsage(**request) if request is not None else None for request in turn["requests"]],
            )
            for turn in data.get("turn_usage", [])
        ]
        summary_data = data.get("summary")
        summary = ContextSummary(**summary_data) if summary_data is not None else None
        pending_data = data.get("pending_turn")
        pending = PendingTurn(**pending_data) if pending_data is not None else None
        return Conversation(**data["conversation"]), data["messages"], turn_usage, summary, pending

    @contextmanager
    def lock_turn(self, conversation: Conversation):
        path = self.trace_path(conversation).with_name(".turn.lock")
        with path.open("a") as file:
            try:
                flock(file, LOCK_EX | LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(tr("Беседа выполняется в другом процессе.",
                                    "Another process is working on this conversation.")) from exc
            yield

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
        *, summary: ContextSummary | None = None, project: str | None = None, first_prompt: str | None = None,
        pending_turn: PendingTurn | None = None,
    ) -> Conversation:
        conversation_id = previous.id if previous else str(uuid4())
        if previous is not None:
            title = previous.title
        else:
            title = " ".join((first_prompt if first_prompt is not None else messages[0]["content"]).split())[:80]
        with self._locked():
            if previous is not None and self.load(conversation_id)[0] != previous:
                raise ValueError(tr(
                    "Беседа обновилась в другом процессе. Загрузи её заново через /resume.",
                    "Another process updated this conversation. Reload it with /resume.",
                ))
            conversations = self._read_index()
            entry = Conversation(conversation_id, title, datetime.now(timezone.utc).isoformat(), project)
            directory = self.root / conversation_id
            directory.mkdir(mode=0o700, exist_ok=True)
            write_json(directory / "history.json", {
                "conversation": asdict(entry),
                "messages": messages,
                "turn_usage": [asdict(turn) for turn in turn_usage],
                "summary": asdict(summary) if summary is not None else None,
                "pending_turn": asdict(pending_turn) if pending_turn is not None else None,
            })
            try:
                self._write_index([entry, *(item for item in conversations if item.id != conversation_id)])
            except OSError:
                # History is already saved. The next /resume will rebuild the index.
                pass
        return entry

    def trace_path(self, conversation: Conversation) -> Path:
        return self.root / str(UUID(conversation.id)) / "events.jsonl"
