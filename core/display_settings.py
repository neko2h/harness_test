"""Локальные настройки отображения чата."""

import json
from pathlib import Path

from .json_files import write_json
from .localization import tr


class DisplaySettings:
    def __init__(self, path: Path):
        self.path = path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            data = {}
        self._data = data if isinstance(data, dict) else {}

    @property
    def show_tokens(self) -> bool:
        return self._data.get("show_tokens") is not False

    def handle_command(self, text: str) -> str | None:
        command = text.split()
        if not command or command[0] != "/display":
            return None

        match command[1:]:
            case []:
                show_tokens = not self.show_tokens
            case ["on"]:
                show_tokens = True
            case ["off"]:
                show_tokens = False
            case _:
                raise ValueError(tr("Команды отображения — /display, /display on, /display off.",
                                    "Use /display, /display on, or /display off."))

        data = {**self._data, "show_tokens": show_tokens}
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_json(self.path, data)
        self._data = data
        return tr("Токены отображаются.", "Token statistics are visible.") if show_tokens else tr(
            "Токены скрыты.", "Token statistics are hidden.",
        )
