"""Локальный выбор модели DeepSeek."""

import json
from pathlib import Path

from .json_files import write_json
from .localization import tr


MODEL_NAMES = {
    "deepseek-flash": "DeepSeek V4.1 Flash",
    "deepseek-v4-pro": "DeepSeek V4 Pro",
}
MODEL_IDS = tuple(MODEL_NAMES)
DEFAULT_MODEL = "deepseek-flash"
MODEL_ALIASES = {"flash": DEFAULT_MODEL, "pro": "deepseek-v4-pro", "deepseek-v4-flash": DEFAULT_MODEL}


class ModelSettings:
    def __init__(self, path: Path):
        self.path = path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            data = {}
        saved = data.get("model") if isinstance(data, dict) else None
        self.model = DEFAULT_MODEL
        if isinstance(saved, str):
            saved = MODEL_ALIASES.get(saved, saved)
            if saved in MODEL_NAMES:
                self.model = saved

    def handle_command(self, text: str) -> str | None:
        command = text.split()
        if not command or command[0] != "/model":
            return None

        hint = tr("Используй /model flash или /model pro.", "Use /model flash or /model pro.")
        if len(command) == 1:
            name = MODEL_NAMES[self.model]
            return tr(f"Текущая модель — {name}.", f"Current model is {name}.") + " " + hint

        argument = command[1].casefold()
        model = MODEL_ALIASES.get(argument, argument)
        if len(command) != 2 or model not in MODEL_NAMES:
            raise ValueError(hint)

        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_json(self.path, {"model": model})
        self.model = model
        name = MODEL_NAMES[model]
        return tr(f"Выбрана модель {name}.", f"Selected {name}.")
