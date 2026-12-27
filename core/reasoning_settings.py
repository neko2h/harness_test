"""Локальные настройки рассуждений модели."""

import json
from pathlib import Path

from .json_files import write_json
from .localization import tr


EFFORT_LEVELS = ("low", "high", "max")


class ReasoningSettings:
    def __init__(self, path: Path):
        self.path = path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            data = {}
        data = data if isinstance(data, dict) else {}
        self.enabled = data.get("enabled") is not False
        effort = data.get("effort")
        self.effort = effort if isinstance(effort, str) and effort in EFFORT_LEVELS else "high"

    def handle_command(self, text: str) -> str | None:
        command = text.split()
        if not command or command[0] not in {"/reasoning", "/effort"}:
            return None

        enabled, effort = self.enabled, self.effort
        argument = command[1].casefold() if len(command) == 2 else ""
        if command[0] == "/reasoning":
            if len(command) == 1:
                notice = tr("Рассуждения включены.", "Reasoning is enabled.") if enabled else tr(
                    "Рассуждения выключены.", "Reasoning is disabled.",
                )
                return notice + " " + tr("Используй /reasoning да или /reasoning нет.", "Use /reasoning on or /reasoning off.")
            if argument not in {"да", "нет", "on", "off", "yes", "no"}:
                raise ValueError(tr("Используй /reasoning да или /reasoning нет.", "Use /reasoning on or /reasoning off."))
            enabled = argument in {"да", "on", "yes"}
            notice = tr("Рассуждения включены.", "Reasoning enabled.") if enabled else tr(
                "Рассуждения выключены.", "Reasoning disabled.",
            )
        else:
            if len(command) == 1:
                return tr(f"Уровень рассуждений — {effort}. Варианты — low, high, max.",
                          f"Reasoning effort is {effort}. Available levels: low, high, max.")
            if argument not in EFFORT_LEVELS:
                raise ValueError(tr("Доступные уровни — /effort low, /effort high и /effort max.",
                                    "Use /effort low, /effort high, or /effort max."))
            effort = argument
            notice = tr(f"Уровень рассуждений — {effort}.", f"Reasoning effort set to {effort}.")
            if not enabled:
                notice += tr(" Рассуждения сейчас выключены.", " Reasoning is currently disabled.")

        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_json(self.path, {"enabled": enabled, "effort": effort})
        self.enabled, self.effort = enabled, effort
        return notice
