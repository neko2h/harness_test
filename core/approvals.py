"""Tool approvals scoped to a single user turn."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from .llm import ToolCall
from .localization import tr
from .project_scope import ProjectScope


ApprovalChoice = Literal["once", "group", "deny"]


def explicit_approval(text: str) -> ApprovalChoice | None:
    answer = text.strip().casefold()
    if answer in {"y", "yes", "д", "да"}:
        return "once"
    if answer in {"a", "all", "г", "группа"}:
        return "group"
    if answer in {"", "n", "no", "н", "нет"}:
        return "deny"
    return None


def parse_approval(text: str) -> ApprovalChoice:
    return explicit_approval(text) or "deny"


class TurnApprovals:
    def __init__(
        self, project_scope: ProjectScope | None, ask: Callable[[ToolCall, str | None], ApprovalChoice],
    ):
        self.project_scope = project_scope
        self.directory: Path | None = None
        self.ask = ask
        self.granted: set[str] = set()

    def __call__(self, call: ToolCall) -> bool:
        current = self.project_scope.directory if self.project_scope is not None else None
        if current != self.directory:
            self.granted.clear()
            self.directory = current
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
        if self.project_scope is None or self.directory is None or arguments is None:
            return None
        path_label = f"{self.project_scope.path}/"
        label = tr(f"в {path_label}", f"in {path_label}")
        if call.name in {"GitStatus", "GitDiff", "GitLog", "GitShow"}:
            return tr(f"чтение Git {label}", f"read-only Git {label}")
        if call.name == "Bash":
            return tr(f"Bash без сети {label}", f"offline Bash {label}") if arguments.get("pypi", False) is False else None
        if call.name not in {"Read", "list_files", "grep", "Edit", "Write"}:
            return None

        path = arguments.get("path", ".")
        if not isinstance(path, str):
            return None
        try:
            target = self.project_scope.file_path(path).resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        if not target.is_relative_to(self.directory):
            return None
        if call.name in {"Read", "list_files", "grep"}:
            return tr(f"чтение {label}", f"read files {label}")
        if call.name == "Edit" or arguments.get("overwrite", False) is False:
            return tr(f"точечные правки и создание файлов {label}", f"edit and create files {label}")
        return None
