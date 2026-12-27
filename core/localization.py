"""Interface language settings and translations."""

import json
from contextvars import ContextVar
from pathlib import Path

from .json_files import write_json


_active_locale: ContextVar["LocaleSettings | None"] = ContextVar("active_locale", default=None)
LANGUAGES = ("ru", "en")
LANGUAGE_LABELS = {"ru": "Русский", "en": "English"}

COMMAND_LABELS = {
    "/new": ("Начать новую беседу", "Start a new conversation"),
    "/settings": ("Настроить язык интерфейса", "Change the interface language"),
    "/model": ("Выбрать модель DeepSeek", "Select the DeepSeek model"),
    "/resume": ("Выбрать сохранённую беседу", "Resume a saved conversation"),
    "/continue": ("Продолжить незавершённый ход", "Continue the unfinished turn"),
    "/display": ("Переключить показ токенов", "Toggle token statistics"),
    "/limit": ("Выбрать лимит контекста", "Set the context limit"),
    "/reasoning": ("Включить или выключить рассуждения", "Toggle reasoning"),
    "/effort": ("Выбрать уровень рассуждений", "Set the reasoning effort"),
    "/compact": ("Сжать старые ходы беседы", "Summarize earlier turns"),
    "/search": ("Найти текст в беседе", "Search this conversation"),
    "/exit": ("Выйти из чата", "Exit the chat"),
    "/list": ("Показать файлы в папке", "List files in a directory"),
    "/mkdir": ("Создать папку", "Create a directory"),
    "/curl": ("Запросить URL", "Fetch a URL"),
    "/bash": ("Запустить команду в песочнице", "Run a sandboxed command"),
    "/bash-pypi": ("Запустить команду с доступом к PyPI", "Run a command with PyPI access"),
}


def tr(russian: str, english: str) -> str:
    locale = _active_locale.get()
    return english if locale is not None and locale.language == "en" else russian


def format_tool_status(status: str, size: int) -> str:
    if status == "ok":
        return tr(f"успешно, символов: {size}", f"succeeded, {size} characters")
    if status == "skipped":
        return tr("пропущен", "skipped")
    return tr("отказ", "denied") if status == "denied" else tr("ошибка", "error")


class LocaleSettings:
    def __init__(self, path: Path):
        self.path = path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            data = {}
        saved = data.get("language") if isinstance(data, dict) else None
        self.language = saved if isinstance(saved, str) and saved in LANGUAGES else "ru"

    def activate(self) -> None:
        _active_locale.set(self)

    def handle_command(self, text: str) -> str | None:
        command = text.split()
        if not command or command[0] != "/settings":
            return None
        if len(command) == 1:
            name = LANGUAGE_LABELS[self.language]
            return tr(
                f"Язык интерфейса — {name}. Используй /settings ru или /settings en.",
                f"Interface language is {name}. Use /settings ru or /settings en.",
            )
        language = command[1].casefold()
        if language == "eng":
            language = "en"
        if len(command) != 2 or language not in LANGUAGES:
            raise ValueError(tr("Используй /settings ru или /settings en.", "Use /settings ru or /settings en."))

        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_json(self.path, {"language": language})
        self.language = language
        self.activate()
        return tr("Язык интерфейса — русский.", "Interface language set to English.")
