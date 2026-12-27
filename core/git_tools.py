"""Read-only Git tools for the current conversation's working directory."""

import os
import selectors
import shutil
import subprocess
from pathlib import Path
from time import monotonic

from .localization import tr
from .project_scope import PRIVATE_NAMES, ProjectScope
from .tool_spec import Tool, make_tool


_OUTPUT_LIMIT = 24_000
_TIMEOUT = 8
_GIT_ENV = {
    "PATH": os.defpath,
    "LANG": "C.UTF-8",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_ALLOW_PROTOCOL": "",
}
_DIFF_OPTIONS = ("--no-ext-diff", "--no-textconv", "--no-renames", "--no-color", "--ignore-submodules=all")


def _git(directory: Path, *args: str, accepted_codes: tuple[int, ...] = (0,)) -> str:
    executable = shutil.which("git", path=os.defpath)
    if executable is None:
        raise RuntimeError(tr("В системе не найден git.", "Git was not found on the system."))
    command = [
        executable, "--no-pager", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=" + os.devnull,
        "-C", str(directory), *args,
    ]
    with subprocess.Popen(
        command, env=_GIT_ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as process:
        pipe = process.stdout
        assert pipe is not None
        deadline = monotonic() + _TIMEOUT
        output = bytearray()
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(pipe, selectors.EVENT_READ)
                while len(output) <= _OUTPUT_LIMIT:
                    remaining = deadline - monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise subprocess.TimeoutExpired(command, _TIMEOUT)
                    chunk = os.read(pipe.fileno(), _OUTPUT_LIMIT + 1 - len(output))
                    if not chunk:
                        break
                    output.extend(chunk)
            text = output[:_OUTPUT_LIMIT].decode("utf-8", errors="replace")
            if len(output) > _OUTPUT_LIMIT:
                return text + tr("\n…[вывод Git обрезан]", "\n…[Git output truncated]")
            if process.wait(timeout=max(0, deadline - monotonic())) not in accepted_codes:
                raise RuntimeError(text.strip() or tr("Git завершился с ошибкой.", "Git exited with an error."))
            return text
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(tr(
                f"Git не завершился за {_TIMEOUT} секунд.",
                f"Git did not finish within {_TIMEOUT} seconds.",
            )) from exc
        finally:
            if process.poll() is None:
                process.kill()


def make_git_tools(scope: ProjectScope) -> list[Tool]:
    def repository() -> tuple[Path, Path, list[str]]:
        directory = scope.directory or scope.root
        if directory.resolve() != directory or not directory.is_dir():
            raise ValueError(tr(
                "Рабочая папка изменилась. Открой проект заново.",
                "The working directory has changed. Reopen the project.",
            ))
        root = Path(_git(directory, "rev-parse", "--show-toplevel").strip()).resolve()
        if not root.is_relative_to(scope.root) or not directory.is_relative_to(root):
            raise PermissionError(tr(
                "Git-репозиторий находится за пределами рабочей папки harness.",
                "The Git repository is outside the harness working directory.",
            ))
        include = [f":(top,literal){directory.relative_to(root).as_posix()}"] if directory != root else []
        excluded_paths = [
            f":(top,exclude,literal){path.relative_to(root).as_posix()}"
            for path in scope.excluded if path.is_relative_to(root)
        ]
        excluded_names = [
            f":(top,exclude,glob)**/{name}{suffix}"
            for name in sorted(PRIVATE_NAMES) for suffix in ("", "/**")
        ]
        return root, directory, [*include, *excluded_paths, *excluded_names]

    def commit(root: Path, revision: str) -> str:
        if not revision.strip() or revision.startswith("-") or ":" in revision:
            raise ValueError(tr(
                "Укажи SHA, имя ветки, тег или ссылку вроде HEAD~1.",
                "Enter a SHA, branch name, tag, or a reference such as HEAD~1.",
            ))
        return _git(root, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").strip()

    def disable_worktree_filters(root: Path) -> list[str]:
        keys = _git(
            root, "config", "--includes", "--null", "--name-only", "--get-regexp",
            r"^filter\..*\.(clean|smudge|process|required)$", accepted_codes=(0, 1),
        )
        if keys and (not keys.endswith("\0") or "\ufffd" in keys):
            raise RuntimeError(tr(
                "Не удалось безопасно прочитать конфигурацию фильтров Git.",
                "Could not safely read the Git filter configuration.",
            ))
        return [
            option
            for key in dict.fromkeys(keys.rstrip("\0").split("\0")) if key
            for option in ("-c", f"{key}={'false' if key.endswith('.required') else ''}")
        ]

    def git_status() -> str:
        root, _, paths = repository()
        return _git(
            root, *disable_worktree_filters(root), "status", "--porcelain=v1", "--branch", "--untracked-files=all",
            "--no-renames", "--ignore-submodules=all", "--", *paths,
        ).rstrip()

    def git_diff(base: str = "", target: str = "", staged: bool = False) -> str:
        root, _, paths = repository()
        if target and not base:
            raise ValueError(tr(
                "Для сравнения двух версий укажи base и target.",
                "Set base and target to compare two versions.",
            ))
        if staged and target:
            raise ValueError(tr("Для сравнения двух коммитов убери staged.", "Omit staged to compare two commits."))
        revisions = [commit(root, value) for value in (base, target) if value]
        index_option = ["--cached"] if staged else []
        filters = disable_worktree_filters(root) if not target and not staged else []
        result = _git(root, *filters, "diff", *_DIFF_OPTIONS, *index_option, *revisions, "--", *paths)
        return result or tr("Изменений нет.", "No changes.")

    def git_log(limit: int = 20) -> str:
        if not 1 <= limit <= 100:
            raise ValueError(tr("Укажи от 1 до 100 коммитов.", "Request between 1 and 100 commits."))
        root, _, paths = repository()
        result = _git(
            root, "log", f"--max-count={limit}", "--date=iso-strict", "--format=%h %ad%d %s",
            "--decorate=short", "--no-show-signature", "--no-notes", "--", *paths,
        )
        return result.rstrip() or tr("Коммитов для этой папки нет.", "No commits for this directory.")

    def git_show(path: str, revision: str = "HEAD") -> str:
        root, directory, _ = repository()
        requested = Path(os.path.abspath(scope.file_path(path)))
        resolved = requested.resolve()
        if requested == directory or not all(item.is_relative_to(directory) for item in (requested, resolved)):
            raise PermissionError(tr("Укажи файл внутри активной папки.", "Choose a file inside the active directory."))
        if any(
            PRIVATE_NAMES.intersection(item.relative_to(root).parts)
            or any(item.is_relative_to(excluded) for excluded in scope.excluded)
            for item in (requested, resolved)
        ):
            raise PermissionError(tr(
                "Этот путь зарезервирован приложением.",
                "This path is reserved by the application.",
            ))
        object_id = commit(root, revision)
        return _git(root, "cat-file", "blob", f"{object_id}:{requested.relative_to(root).as_posix()}")

    return [
        make_tool(git_status, "Показывает статус Git в активной папке и текущую ветку.", name="GitStatus"),
        make_tool(
            git_diff, "Показывает изменения отслеживаемых файлов в активной папке. "
            "Без параметров показывает незастейдженные изменения.",
            name="GitDiff", params={
                "base": "Начальный коммит, ветка или тег. Если target пропущен, сравнивает с рабочими файлами.",
                "target": "Конечный коммит, ветка или тег.",
                "staged": "При true показывает изменения, подготовленные к коммиту.",
            },
        ),
        make_tool(
            git_log, "Показывает историю коммитов активной папки и ссылки на ветки и теги в этой истории.",
            name="GitLog", params={"limit": "Число коммитов от 1 до 100, по умолчанию 20."},
        ),
        make_tool(
            git_show, "Читает версию файла из коммита, включая файл, удалённый из рабочей папки.",
            name="GitShow", params={"path": "Путь к файлу в проекте.", "revision": "SHA, ветка, тег или HEAD~1."},
        ),
    ]
