"""Project directory for the conversation and its sandbox."""

import json
import os
import stat
from pathlib import Path

from .localization import tr

PRIVATE_NAMES = frozenset({".git", ".env", ".settings", ".aws", ".codex"})
INSTRUCTIONS_LIMIT = 32 * 1024


class ProjectScope:
    def __init__(self, root: Path, *, excluded: tuple[Path, ...]):
        self.root = root.resolve()
        self.excluded = tuple(path.resolve() for path in excluded)
        self.directory: Path | None = None

    @property
    def path(self) -> str | None:
        return self.directory.relative_to(self.root).as_posix() if self.directory is not None else None

    def _checked_directory(self, path: str) -> Path:
        requested = self.root / path
        directory = requested.resolve()
        if not directory.is_relative_to(self.root) or directory == self.root:
            raise PermissionError(tr("Выбери подпапку проекта внутри репозитория.", "Choose a project directory inside the repository."))
        lexical = Path(os.path.abspath(requested))
        if PRIVATE_NAMES.intersection(lexical.parts + directory.relative_to(self.root).parts) or any(
            directory.is_relative_to(item) for item in self.excluded
        ):
            raise PermissionError(tr("Эта папка зарезервирована приложением.", "This directory is reserved by the application."))
        if not directory.is_dir():
            raise ValueError(tr(f"Папка проекта {path!r} не найдена.", f"Project directory {path!r} was not found."))
        return directory

    def open_project(self, path: str) -> str:
        self.directory = self._checked_directory(path)
        return tr(
            f"Рабочая папка беседы — {self.path}/. Используй пути относительно этой папки.",
            f"The conversation uses {self.path}/ as its working directory. Use paths relative to it.",
        )

    def read_instructions(self) -> tuple[str, str, bool] | None:
        """Read instructions from the root of the current working directory."""
        try:
            directory = self.root
            project = self.path
            if project is not None:
                directory = self._checked_directory(project)
                if directory != self.directory:
                    return None

            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                for name in ("AGENTS.md", "AGENTS.MD"):
                    try:
                        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
                    except FileNotFoundError:
                        continue
                    with os.fdopen(fd, "rb") as file:
                        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                            return None
                        data = file.read(INSTRUCTIONS_LIMIT + 1)
                    content = data[:INSTRUCTIONS_LIMIT].decode("utf-8-sig", errors="replace").strip()
                    if content:
                        source = (directory / name).relative_to(self.root).as_posix()
                        return source, content, len(data) > INSTRUCTIONS_LIMIT
                    return None
            finally:
                os.close(directory_fd)
        except (OSError, RuntimeError, ValueError):
            return None
        return None

    def file_path(self, path: str | Path) -> Path:
        requested = Path(path)
        if self.directory is None or requested.is_absolute():
            return self.root / requested
        prefix = self.directory.relative_to(self.root).parts
        if requested.parts[:len(prefix)] == prefix:
            return self.root / requested
        return self.directory / requested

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

        # Older conversations lack a dedicated project field.
        completed: set[str] = set()
        for message in reversed(messages):
            if message["role"] == "tool" and message["content"].startswith(
                ("Создана папка ", "Создан файл ", "Перезаписан файл ", "Файл ",
                 "Created directory ", "Created file ", "Overwrote file ", "Updated file ")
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
            raise ValueError(tr("Сначала создай или открой папку проекта.", "Create or open a project directory first."))
        directory = self._checked_directory(path)
        if directory != self.directory:
            raise PermissionError(tr("Папка проекта изменилась. Открой её заново.",
                                     "The project directory changed. Open it again."))

        masks = []

        def abort_walk(error: OSError) -> None:
            raise error

        for parent, directories, files in os.walk(directory, onerror=abort_walk):
            folder = Path(parent)
            for name in sorted(PRIVATE_NAMES.intersection(directories + files)):
                source = folder / name
                target = f"/project/{source.relative_to(directory).as_posix()}"
                if source.is_symlink():
                    relative = source.relative_to(directory)
                    raise PermissionError(tr(f"Служебный путь {relative} является ссылкой.",
                                             f"Reserved path {relative} is a symbolic link."))
                if name in directories:
                    masks.extend(("--tmpfs", target, "--remount-ro", target))
                    directories.remove(name)
                elif source.is_file():
                    masks.extend(("--ro-bind", "/dev/null", target))
                else:
                    relative = source.relative_to(directory)
                    raise PermissionError(tr(f"Служебный путь {relative} нельзя скрыть.",
                                             f"Reserved path {relative} cannot be hidden."))
        return directory, masks
