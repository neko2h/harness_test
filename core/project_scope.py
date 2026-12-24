"""Выбранная папка проекта для беседы и её песочницы."""

import json
import os
from pathlib import Path


PRIVATE_NAMES = frozenset({".git", ".env", ".settings", ".aws", ".codex"})


class ProjectScope:
    def __init__(self, root: Path, *, excluded: tuple[Path, ...]):
        self.root = root.resolve()
        self.excluded = tuple(path.resolve() for path in excluded)
        self.directory: Path | None = None

    @property
    def path(self) -> str | None:
        return self.directory.relative_to(self.root).as_posix() if self.directory is not None else None

    def _checked_directory(self, path: str) -> Path:
        directory = (self.root / path).resolve()
        if not directory.is_relative_to(self.root) or directory == self.root:
            raise PermissionError("Выбери подпапку проекта внутри репозитория.")
        if PRIVATE_NAMES.intersection(directory.relative_to(self.root).parts) or any(
            directory.is_relative_to(item) for item in self.excluded
        ):
            raise PermissionError("Эта папка зарезервирована приложением.")
        if not directory.is_dir():
            raise ValueError(f"Папка проекта {path!r} не найдена.")
        return directory

    def open_project(self, path: str) -> str:
        self.directory = self._checked_directory(path)
        return f"Рабочая папка беседы — {self.path}/. В Bash используй пути относительно этой папки."

    def observe_change(self, path: Path) -> str:
        if self.directory is not None:
            return ""
        parts = path.relative_to(self.root).parts
        if not parts or (len(parts) == 1 and not path.is_dir()):
            return ""
        return " " + self.open_project(parts[0])

    def restore(self, saved_path: str | None, messages: list[dict]) -> None:
        self.directory = None
        if saved_path is not None:
            try:
                self.open_project(saved_path)
            except (OSError, ValueError):
                pass
            return

        # Старые беседы ещё не содержат отдельного поля проекта.
        completed: set[str] = set()
        for message in reversed(messages):
            if message["role"] == "tool" and message["content"].startswith(
                ("Создана папка ", "Создан файл ", "Перезаписан файл ", "Файл ")
            ):
                completed.add(message["tool_call_id"])
            for call in reversed(message.get("tool_calls", [])):
                function = call["function"]
                if call["id"] not in completed or function["name"] not in {"create_dir", "Write", "Edit"}:
                    continue
                try:
                    path = (self.root / json.loads(function["arguments"])["path"]).resolve()
                    if self.observe_change(path):
                        return
                except (KeyError, OSError, TypeError, ValueError):
                    continue

    def sandbox_paths(self) -> tuple[Path, list[str]]:
        path = self.path
        if path is None:
            raise ValueError("Сначала создай или открой папку проекта.")
        directory = self._checked_directory(path)
        if directory != self.directory:
            raise PermissionError("Папка проекта изменилась. Открой её заново.")

        masks = []
        for parent, directories, files in os.walk(directory):
            folder = Path(parent)
            for name in sorted(PRIVATE_NAMES.intersection(directories + files)):
                source = folder / name
                target = f"/project/{source.relative_to(directory).as_posix()}"
                if source.is_symlink():
                    raise PermissionError(f"Служебный путь {source.relative_to(directory)} является ссылкой.")
                if name in directories:
                    masks.extend(("--tmpfs", target, "--remount-ro", target))
                    directories.remove(name)
                elif source.is_file():
                    masks.extend(("--ro-bind", "/dev/null", target))
                else:
                    raise PermissionError(f"Служебный путь {source.relative_to(directory)} нельзя скрыть.")
        return directory, masks
