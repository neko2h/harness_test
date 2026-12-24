"""Фабрика локальных инструментов для агентного цикла."""

import os
import re
import subprocess
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from pathlib import Path
from stat import S_IMODE, S_ISREG
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from .project_scope import PRIVATE_NAMES, ProjectScope
from .tool_spec import Tool, make_tool


def make_curl_tool() -> Tool:
    def curl(url: str) -> str:
        target = urlsplit(url)
        if target.scheme not in {"http", "https"} or not target.hostname:
            raise ValueError("Укажи полный URL с http:// или https://.")

        response = subprocess.run(
            [
                "curl", "--disable", "--globoff", "--proto", "=http,https",
                "--silent", "--show-error", "--fail", "--max-time", "10",
                "--max-filesize", "262144", "--write-out", "\n%{http_code}\t%{redirect_url}",
                "--", url,
            ],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=12,
        )
        if response.returncode:
            detail = response.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(detail or f"curl завершился с кодом {response.returncode}.")

        body, _, metadata = response.stdout.decode("utf-8", errors="replace").rpartition("\n")
        status, _, redirect = metadata.partition("\t")
        limit = 20_000
        if len(body) > limit:
            body = body[:limit] + "\n…[обрезано]"
        heading = f"HTTP {status}"
        if redirect:
            heading += f"\nПеренаправление: {redirect}"
        return f"{heading}\n{body or '(пустое тело ответа)'}"

    return make_tool(
        curl,
        "Выполняет один GET-запрос по HTTP или HTTPS и возвращает статус и текст тела ответа. "
        "Используй, чтобы прочитать ресурс по указанному URL. "
        "Запрос ограничен 10 секундами и 256 КиБ, в ответе до 20 000 символов тела. "
        "Переход по перенаправлениям требует отдельного вызова.",
        params={"url": "Полный URL ресурса, например https://example.com/."},
    )


def make_file_tools(
    root: Path, *, exclude: tuple[Path, ...] = (), project_scope: ProjectScope | None = None,
) -> list[Tool]:
    """Создаёт инструменты для работы с файлами в пределах заданной папки."""
    root = Path(root).resolve()
    excluded = {path for entry in exclude for path in (entry.absolute(), entry.resolve())}
    root.mkdir(parents=True, exist_ok=True)

    def is_private(path: Path) -> bool:
        return bool(PRIVATE_NAMES.intersection(path.relative_to(root).parts)) or any(
            path.is_relative_to(entry) for entry in excluded
        )

    def resolve(path: str) -> Path:
        destination = (root / path).resolve()
        if not destination.is_relative_to(root):
            raise PermissionError(f"Путь {path!r} выходит за пределы рабочей папки.")
        if is_private(destination):
            raise PermissionError(f"Путь {path!r} зарезервирован приложением.")
        return destination

    def list_files(path: str = ".") -> str:
        directory = resolve(path)
        entries = []
        for entry in sorted(directory.iterdir()):
            if is_private(entry) or entry.is_symlink():
                continue
            relative_path = entry.relative_to(root).as_posix()
            if entry.is_dir():
                entries.append(relative_path + "/")
            elif entry.is_file():
                entries.append(relative_path)
        return "\n".join(entries) or "(пусто)"

    def read_file(path: str, offset: int = 1, limit: int = 0) -> str:
        if offset < 1 or limit < 0:
            raise ValueError("Номер первой строки должен быть положительным, число строк — неотрицательным.")
        file_path = resolve(path)
        if not file_path.is_file():
            raise ValueError(f"'{path}' не является обычным файлом.")

        remaining = 20_000
        lines: list[str] = []
        with file_path.open(encoding="utf-8", newline="") as file:
            for _ in range(offset - 1):
                if not file.readline():
                    return ""
            while not limit or len(lines) < limit:
                line = file.readline(remaining + 1)
                if not line:
                    break
                lines.append(line[:remaining])
                remaining -= len(line)
                if remaining < 0:
                    lines.append("\n…[обрезано]")
                    break
        return "".join(lines)

    def resolve_destination(path: str) -> Path:
        requested = Path(path)
        if requested.name in {"", ".."}:
            raise ValueError("Укажи имя нового файла или папки.")
        destination = resolve(str(requested.parent)) / requested.name
        if is_private(destination):
            raise PermissionError(f"Путь {path!r} зарезервирован приложением.")
        return destination

    def changed(path: Path) -> str:
        return project_scope.observe_change(path) if project_scope is not None else ""

    def create_dir(path: str) -> str:
        destination = resolve_destination(path)
        destination.mkdir()
        return f"Создана папка {destination.relative_to(root).as_posix()}." + changed(destination)

    @contextmanager
    def locked_file(destination: Path):
        descriptor = os.open(destination, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, encoding="utf-8", newline="") as file:
            flock(file, LOCK_EX)
            snapshot = os.fstat(file.fileno())
            if not S_ISREG(snapshot.st_mode):
                raise ValueError("Инструмент принимает только обычные файлы.")
            yield file, snapshot

    def publish_text(destination: Path, content: str, previous: os.stat_result | None = None) -> None:
        with TemporaryDirectory(dir=destination.parent) as temporary_dir:
            temporary_file = Path(temporary_dir) / "content"
            temporary_file.write_text(content, encoding="utf-8", newline="")
            if previous is None:
                os.link(temporary_file, destination)
                return

            temporary_file.chmod(S_IMODE(previous.st_mode) & 0o777)
            current = destination.lstat()
            if not os.path.samestat(previous, current) or current.st_ctime_ns != previous.st_ctime_ns:
                raise ValueError("Файл изменился после чтения. Прочитай его заново и повтори правку.")
            temporary_file.replace(destination)

    def write_file(path: str, content: str, overwrite: bool = False) -> str:
        destination = resolve_destination(path)
        try:
            publish_text(destination, content)
        except FileExistsError:
            if not overwrite:
                raise FileExistsError("Файл уже существует. Используй Edit или явно укажи overwrite=true.") from None
            with locked_file(destination) as (_, snapshot):
                publish_text(destination, content, snapshot)
            return f"Перезаписан файл {destination.relative_to(root).as_posix()}." + changed(destination)
        return f"Создан файл {destination.relative_to(root).as_posix()}." + changed(destination)

    def edit_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        if not old_string or old_string == new_string:
            raise ValueError("Укажи непустой исходный фрагмент и отличающийся текст замены.")
        destination = resolve_destination(path)
        with locked_file(destination) as (file, snapshot):
            content = file.read()
            matches = content.count(old_string)
            if not matches:
                raise ValueError("Исходный фрагмент не найден. Прочитай актуальное содержимое через Read.")
            if matches > 1 and not replace_all:
                raise ValueError("Найдено несколько совпадений. Уточни фрагмент или укажи replace_all=true.")
            updated = content.replace(old_string, new_string)
            publish_text(destination, updated, snapshot)
        return f"Файл {destination.relative_to(root).as_posix()} обновлён. Заменено фрагментов: {matches}." + changed(destination)

    def grep(pattern: str, path: str = ".") -> str:
        directory_path = resolve(path)
        if not directory_path.is_dir():
            raise ValueError(f"{path!r} не является папкой.")
        regex = re.compile(pattern)
        results = []
        errors = []

        def report_walk_error(exc: OSError) -> None:
            path = Path(exc.filename).relative_to(root) if exc.filename else Path(".")
            errors.append(f"Ошибка обхода {path}: {exc.strerror or exc}")

        paths = []
        for directory, subdirectories, names in os.walk(directory_path, onerror=report_walk_error):
            folder = Path(directory)
            subdirectories[:] = [name for name in subdirectories if not is_private(folder / name)]
            paths.extend(folder / name for name in names if not is_private(folder / name))
        for file_path in sorted(paths):
            if file_path.is_symlink() or not file_path.is_file():
                continue
            relative_path = file_path.relative_to(root).as_posix()
            try:
                with resolve(relative_path).open(encoding="utf-8") as file:
                    for number, line in enumerate(file, start=1):
                        text = line.rstrip("\n")
                        match = regex.search(text)
                        if match is None:
                            continue
                        start = max(0, match.start() - 100)
                        snippet = text[start:start + 500]
                        if start:
                            snippet = "…" + snippet
                        if start + 500 < len(text):
                            snippet += "…"
                        results.append(f"{relative_path}:{number}:{snippet}")
                        if len(results) == 100:
                            return "\n".join([*results, "Достигнут лимит в 100 строк.", *errors])
            except UnicodeDecodeError:
                errors.append(f"Ошибка чтения {relative_path}: файл не в UTF-8.")
            except OSError as exc:
                errors.append(f"Ошибка чтения {relative_path}: {exc}")
        if errors and not results:
            return "\n".join(["Поиск завершён с ошибками.", *errors])
        return "\n".join([*results, *errors]) or "Совпадений нет."

    return [
        make_tool(
            grep,
            "Ищет текст по регулярному выражению Python в файлах рабочей папки и её подпапок. "
            "Используй, чтобы найти упоминания, определения и другие строки по содержимому. "
            "Возвращает до 100 совпавших строк в формате путь:номер строки:фрагмент. "
            "Если нужно прочитать файл по известному пути, используй Read.",
            params={
                "pattern": "Регулярное выражение для поиска в каждой строке, например 'TODO|FIXME'.",
                "path": "Путь к папке поиска от корня репозитория.",
            },
        ),
        make_tool(
            list_files,
            "Показывает один уровень папки. Используй, чтобы узнать имена файлов и подпапок. "
            "Возвращает пути относительно рабочей папки. Имена подпапок заканчиваются на '/'.",
            params={"path": "Путь к папке от корня, например 'core'. По умолчанию '.' означает корень."},
        ),
        make_tool(
            read_file,
            "Читает текст UTF-8 по известному пути и возвращает его содержимое. "
            "Возвращает до 20 000 символов. Для длинного файла читай диапазоны строк.",
            name="Read",
            params={
                "path": "Путь к файлу от корня рабочей папки, например 'core/tools.py'.",
                "offset": "Номер первой строки, начиная с 1.",
                "limit": "Максимальное число строк. 0 означает чтение до лимита символов.",
            },
        ),
        make_tool(
            create_dir,
            "Создаёт одну новую папку внутри рабочей папки и возвращает её относительный путь. "
            "Путь к родительской папке должен существовать. Если имя занято, возвращает ошибку.",
            params={"path": "Путь к новой папке от корня рабочей папки, например 'notes' или 'core/examples'."},
        ),
        make_tool(
            write_file,
            "Записывает полный текст UTF-8 в файл. Создаёт файл в существующей папке. "
            "Для существующего файла предпочитай Edit. Полная перезапись требует overwrite=true.",
            name="Write",
            params={
                "path": "Путь к новому файлу от корня рабочей папки, например 'core/notes.txt'.",
                "content": "Полное содержимое файла.",
                "overwrite": "Разрешить полную перезапись существующего файла. По умолчанию false.",
            },
        ),
        make_tool(
            edit_file,
            "Заменяет точный фрагмент текста UTF-8 в существующем файле. "
            "Сначала прочитай файл через Read. По умолчанию требуется ровно одно совпадение.",
            name="Edit",
            params={
                "path": "Путь к существующему файлу от корня рабочей папки.",
                "old_string": "Исходный фрагмент с точными пробелами и переносами строк.",
                "new_string": "Новый текст. Пустая строка удаляет фрагмент.",
                "replace_all": "Заменить все совпадения. По умолчанию false.",
            },
        ),
    ]
