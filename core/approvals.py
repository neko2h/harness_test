"""Подтверждения инструментов в пределах одного пользовательского хода."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from .llm import ToolCall


ApprovalChoice = Literal["once", "group", "deny"]
_READ = "чтение в workspace/"
_EDIT = "точечные правки и создание файлов в workspace/"
_BASH = "Bash без сети в workspace/"


def parse_approval(text: str) -> ApprovalChoice:
    answer = text.strip().casefold()
    if answer in {"y", "yes", "д", "да"}:
        return "once"
    if answer in {"a", "all", "г", "группа"}:
        return "group"
    return "deny"


class TurnApprovals:
    def __init__(
        self, workspace: Path | None, ask: Callable[[ToolCall, str | None], ApprovalChoice],
    ):
        self.workspace = workspace
        self.ask = ask
        self.granted: set[str] = set()

    def __call__(self, call: ToolCall) -> bool:
        group = self._eligible_group(call)
        if group is not None and group in self.granted:
            return True
        choice = self.ask(call, group)
        if choice == "group" and group is not None:
            self.granted.add(group)
            return True
        return choice == "once"

    def _eligible_group(self, call: ToolCall) -> str | None:
        arguments = call.tool_arguments
        if self.workspace is None or arguments is None:
            return None
        if call.name == "Bash":
            return _BASH if arguments.get("pypi", False) is False else None
        if call.name not in {"Read", "list_files", "grep", "Edit", "Write"}:
            return None

        path = arguments.get("path", ".")
        if not isinstance(path, str):
            return None
        try:
            target = (self.workspace.parent / path).resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        if not target.is_relative_to(self.workspace):
            return None
        if call.name in {"Read", "list_files", "grep"}:
            return _READ
        if call.name == "Edit" or arguments.get("overwrite", False) is False:
            return _EDIT
        return None
