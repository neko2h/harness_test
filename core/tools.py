"""Фабрика локальных инструментов для агентного цикла."""

import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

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


def make_file_tools(root: Path) -> list[Tool]:
    """Создаёт инструменты для работы с файлами в пределах заданной папки."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def resolve(path: str) -> Path:
        destination = (root / path).resolve()
        if not destination.is_relative_to(root):
            raise PermissionError(f"Путь {path!r} выходит за пределы рабочей папки.")
        return destination

    def list_files(path: str = ".") -> str:
        directory = resolve(path)
        entries = []
        for entry in sorted(directory.iterdir()):
            if entry.is_symlink():
                continue
            relative_path = entry.relative_to(root).as_posix()
            if entry.is_dir():
                entries.append(relative_path + "/")
            elif entry.is_file():
                entries.append(relative_path)
        return "\n".join(entries) or "(пусто)"

    def read_file(path: str) -> str:
        file_path = resolve(path)
        if not file_path.is_file():
            raise ValueError(f"'{path}' не является обычным файлом.")

        limit = 20_000
        with file_path.open(encoding="utf-8") as file:
            text = file.read(limit + 1)
        if len(text) > limit:
            return text[:limit] + "\n…[обрезано]"
        return text

    def resolve_destination(path: str) -> Path:
        requested = Path(path)
        if requested.name in {"", ".."}:
            raise ValueError("Укажи имя нового файла или папки.")
        return resolve(str(requested.parent)) / requested.name

    def create_dir(path: str) -> str:
        destination = resolve_destination(path)
        destination.mkdir()
        return f"Создана папка {destination.relative_to(root).as_posix()}."

    def create_file(path: str, content: str = "") -> str:
        destination = resolve_destination(path)

        # Публикуем готовый файл целиком. os.link отклоняет занятое имя.
        with TemporaryDirectory(dir=destination.parent) as temporary_dir:
            temporary_file = Path(temporary_dir) / "content"
            temporary_file.write_text(content, encoding="utf-8")
            os.link(temporary_file, destination)
        return f"Создан файл {destination.relative_to(root).as_posix()}."

    def grep(pattern: str) -> str:
        regex = re.compile(pattern)
        results = []
        errors = []

        def report_walk_error(exc: OSError) -> None:
            path = Path(exc.filename).relative_to(root) if exc.filename else Path(".")
            errors.append(f"Ошибка обхода {path}: {exc.strerror or exc}")

        paths = (
            Path(directory) / name
            for directory, _, names in os.walk(root, onerror=report_walk_error)
            for name in names
        )
        for path in sorted(paths):
            if path.is_symlink() or not path.is_file():
                continue
            relative_path = path.relative_to(root).as_posix()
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
            "Если нужно прочитать файл по известному пути, используй read_file.",
            params={"pattern": "Регулярное выражение для поиска в каждой строке, например 'TODO|FIXME'."},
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
            "Пустая строка означает, что файл прочитан и пуст. "
            "Если в файле больше 20 000 символов, возвращает начало текста с отметкой об обрезке.",
            params={"path": "Путь к файлу от корня рабочей папки, например 'core/tools.py'."},
        ),
        make_tool(
            create_dir,
            "Создаёт одну новую папку внутри рабочей папки и возвращает её относительный путь. "
            "Путь к родительской папке должен существовать. Если имя занято, возвращает ошибку.",
            params={"path": "Путь к новой папке от корня рабочей папки, например 'notes' или 'core/examples'."},
        ),
        make_tool(
            create_file,
            "Создаёт новый текстовый файл UTF-8 в существующей папке и возвращает путь к нему. "
            "Используй по явной просьбе пользователя создать файл. Если имя занято, возвращает ошибку.",
            params={
                "path": "Путь к новому файлу от корня рабочей папки, например 'core/notes.txt'.",
                "content": "Точный текст файла. Если аргумент пропущен, файл будет пустым.",
            },
        ),
    ]
