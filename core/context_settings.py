"""Локальная настройка бюджета контекста."""

import json
from pathlib import Path

from .json_files import write_json
from .localization import tr


CONTEXT_LIMITS = {"200K": 200_000, "400K": 400_000, "600K": 600_000, "800K": 800_000, "1M": 1_000_000}


class ContextSettings:
    def __init__(self, path: Path):
        self.path = path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            data = {}
        saved = data.get("limit") if isinstance(data, dict) else None
        self.label = saved if isinstance(saved, str) and saved in CONTEXT_LIMITS else "200K"

    @property
    def limit(self) -> int:
        return CONTEXT_LIMITS[self.label]

    def handle_command(self, text: str) -> str | None:
        command = text.split()
        if not command or command[0] != "/limit":
            return None
        options = ", ".join(CONTEXT_LIMITS)
        if len(command) == 1:
            return tr(
                f"Лимит контекста — {self.label}. Варианты для /limit — {options}.",
                f"Context limit is {self.label}. Available /limit options: {options}.",
            )
        label = command[1].upper()
        if label == "1KK":
            label = "1M"
        if len(command) != 2 or label not in CONTEXT_LIMITS:
            raise ValueError(tr(f"Доступные лимиты — {options}. Например, /limit 400K.",
                                f"Available limits: {options}. Try /limit 400K."))

        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_json(self.path, {"limit": label})
        self.label = label
        return tr(f"Лимит контекста — {self.label}.", f"Context limit set to {self.label}.")
