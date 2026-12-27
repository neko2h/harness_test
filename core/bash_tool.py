"""Подтверждаемый запуск Bash в локальной песочнице bubblewrap."""

import os
import shutil
import signal
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile

from .localization import tr
from .project_scope import ProjectScope
from .pypi_proxy import PYPI_ADDRESS, pypi_proxy
from .tool_spec import Tool, make_tool


_TIMEOUT = 30
_PYPI_TIMEOUT = 120
_OUTPUT_LIMIT = 20_000


def make_bash_tool(project_scope: ProjectScope) -> Tool:
    def bash(command: str, pypi: bool = False) -> str:
        if not command.strip():
            raise ValueError(tr("Укажи команду Bash.", "Enter a Bash command."))
        bwrap = shutil.which("bwrap", path=os.defpath)
        if bwrap is None:
            raise RuntimeError(tr("Для Bash нужен bubblewrap (bwrap).", "Bash requires bubblewrap (bwrap)."))

        timeout = _PYPI_TIMEOUT if pypi else _TIMEOUT
        network: list[str] = []
        project, private_mounts = project_scope.sandbox_paths()
        with ExitStack() as stack:
            directory = os.open(project, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, directory)
            if pypi:
                local_socat = project_scope.root / ".settings" / "runtime" / "usr" / "bin" / "socat"
                socat = shutil.which("socat", path=os.defpath) or shutil.which(str(local_socat))
                if socat is None:
                    raise RuntimeError(tr("Для доступа к PyPI нужен socat.", "PyPI access requires socat."))
                socket_path = stack.enter_context(pypi_proxy())
                network = [
                    "--ro-bind", socat, "/harness-socat",
                    "--ro-bind", str(socket_path), "/harness-proxy.sock",
                    "--setenv", "PIP_INDEX_URL", f"{PYPI_ADDRESS}/simple/",
                    "--setenv", "PIP_TRUSTED_HOST", "127.0.0.1",
                    "--setenv", "PIP_CONFIG_FILE", "/dev/null",
                    "--setenv", "PIP_DISABLE_PIP_VERSION_CHECK", "1",
                ]
            arguments = [
                bwrap,
                "--unshare-all", "--unshare-user", "--disable-userns", "--assert-userns-disabled",
                "--die-with-parent", "--new-session", "--cap-drop", "ALL",
                "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
                "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8",
                "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64",
                "--dev", "/dev",
                "--size", "268435456", "--tmpfs", "/tmp",
                "--bind-fd", str(directory), "/project",
                *private_mounts,
                "--ro-bind", str(Path(__file__).with_name("bash_bootstrap.py")), "/harness-bash.py",
                *network,
                "--remount-ro", "/", "--chdir", "/project",
                "--", "/usr/bin/prlimit",
                "--core=0:0", "--cpu=20:20", "--as=805306368:805306368",
                "--fsize=33554432:33554432", "--nofile=256:256", "--nproc=128:128",
                "--", "/usr/bin/python3", "-I", "-S", "/harness-bash.py", "pypi" if pypi else "offline", command,
            ]
            with TemporaryFile() as output:
                process = subprocess.Popen(
                    arguments,
                    env={"PATH": os.defpath},
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    pass_fds=(directory,),
                    start_new_session=True,
                )
                try:
                    exit_code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    exit_code = None
                finally:
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                output.seek(0)
                data = output.read(_OUTPUT_LIMIT + 1)
                if len(data) > _OUTPUT_LIMIT:
                    half = _OUTPUT_LIMIT // 2
                    output.seek(-half, os.SEEK_END)
                    data = data[:half] + tr(
                        "\n…[середина вывода обрезана]…\n",
                        "\n…[middle of output truncated]…\n",
                    ).encode() + output.read(half)
        text = data.decode("utf-8", errors="replace")
        if exit_code is None:
            raise RuntimeError(tr(
                f"Команда остановлена по тайм-ауту ({timeout} с).\n{text}",
                f"The command timed out after {timeout} seconds.\n{text}",
            ).rstrip())
        result = tr(f"Код выхода: {exit_code}\n{text}", f"Exit code: {exit_code}\n{text}").rstrip()
        if exit_code != 0:
            raise RuntimeError(result)
        return result

    return make_tool(
        bash,
        "Запускает команду Bash в изолированной среде. По умолчанию внешней сети нет. "
        "Укажи pypi=true для установки пакетов через локальный индекс pip. "
        "Прокси загружает данные по HTTPS только с pypi.org и files.pythonhosted.org. "
        "Команда запускается в активной папке проекта. Используй относительные пути. "
        "Адрес 127.0.0.1 внутри команды доступен только в этой песочнице. "
        "После завершения вызова фоновые процессы останавливаются. "
        "Успешная HTTP-проверка внутри Bash не означает, что сервис доступен с хоста. "
        "Тайм-аут — 30 секунд без сети и 120 секунд с PyPI. "
        "Ненулевой код выхода и тайм-аут считаются ошибкой.",
        name="Bash",
        params={
            "command": "Команда Bash в активной папке проекта.",
            "pypi": "Разрешить доступ к PyPI для этой команды. По умолчанию false.",
        },
    )
