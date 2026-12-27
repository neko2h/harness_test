import http.client
import io
import json
import shutil
import socket
import subprocess
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from core.bash_bootstrap import restrict_command, start_relay
from core.bash_tool import make_bash_tool
from core.project_scope import ProjectScope
from core.pypi_proxy import PYPI_ADDRESS, _PyPIHandler, pypi_proxy


class BashTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.project = self.root / "project"
        self.project.mkdir()
        (self.project / ".env").write_text("MASK_ME", encoding="utf-8")
        scope = ProjectScope(self.root, excluded=())
        scope.open_project("project")
        self.bash = make_bash_tool(scope).fn

    def test_offline_process_uses_project_and_masks_reserved_files(self):
        def launch(args, **options):
            self.assertEqual(args[0], "/usr/bin/bwrap")
            self.assertIn("--unshare-all", args)
            self.assertIn("--clearenv", args)
            self.assertEqual(args[args.index("--chdir") + 1], "/project")
            self.assertIn("/project/.env", args)
            self.assertNotIn("PIP_INDEX_URL", args)
            self.assertEqual(args[-2:], ["offline", "pwd"])
            options["stdout"].write(b"/project\n")
            return Mock(poll=Mock(return_value=0), wait=Mock(return_value=0))

        with patch("core.bash_tool.shutil.which", return_value="/usr/bin/bwrap"):
            with patch("core.bash_tool.subprocess.Popen", side_effect=launch):
                self.assertIn("/project", self.bash("pwd"))

    def test_pypi_mode_supplies_local_index_and_preserves_nonzero_exit(self):
        def launch(args, **options):
            self.assertIn("/harness-proxy.sock", args)
            self.assertEqual(args[args.index("PIP_INDEX_URL") + 1], PYPI_ADDRESS + "/simple/")
            self.assertEqual(args[-2:], ["pypi", "pip list"])
            options["stdout"].write(b"mock command failure")
            return Mock(poll=Mock(return_value=2), wait=Mock(return_value=2))

        with (
            patch("core.bash_tool.shutil.which", side_effect=lambda name, **_: "/usr/bin/" + name),
            patch("core.bash_tool.pypi_proxy", return_value=nullcontext(self.root / "proxy.sock")),
            patch("core.bash_tool.subprocess.Popen", side_effect=launch),
            self.assertRaisesRegex(RuntimeError, "mock command failure"),
        ):
            self.bash("pip list", pypi=True)

    def test_timeout_terminates_process_group(self):
        process = Mock(pid=4242, poll=Mock(return_value=None),
                       wait=Mock(side_effect=[subprocess.TimeoutExpired("test", 30), 0]))
        with (
            patch("core.bash_tool.shutil.which", return_value="/usr/bin/bwrap"),
            patch("core.bash_tool.subprocess.Popen", return_value=process),
            patch("core.bash_tool.os.killpg") as kill,
            self.assertRaises(RuntimeError),
        ):
            self.bash("sleep 100")
        self.assertEqual(kill.call_args.args[0], process.pid)
        self.assertEqual(process.wait.call_count, 2)

    def test_real_bubblewrap_smoke_if_user_namespaces_available(self):
        bwrap = shutil.which("bwrap")
        if bwrap is None:
            self.skipTest("Bubblewrap executable is unavailable")
        probe = subprocess.run(
            [bwrap, "--unshare-user", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
             "--symlink", "usr/lib64", "/lib64", "--", "/usr/bin/true"],
            capture_output=True, timeout=5,
        )
        if probe.returncode and any(word in probe.stderr.lower() for word in
                                    (b"no permissions", b"permission denied", b"operation not permitted")):
            self.skipTest("The host does not allow Bubblewrap user namespaces")
        self.assertEqual(probe.returncode, 0, probe.stderr.decode(errors="replace"))
        (self.project / "visible.txt").write_text("PUBLIC_DATA", encoding="utf-8")
        # A reserved file may be empty or unreadable, depending on the mount.
        result = self.bash("pwd && cat visible.txt && { cat .env || true; }")
        self.assertIn("/project", result)
        self.assertIn("PUBLIC_DATA", result)
        self.assertNotIn("MASK_ME", result)


class BootstrapTests(unittest.TestCase):
    def test_seccomp_setup_releases_context_and_propagates_load_failure(self):
        library = Mock()
        library.seccomp_init.return_value = 5
        library.seccomp_syscall_resolve_name.return_value = 1
        library.seccomp_rule_add_array.return_value = 0
        library.seccomp_load.return_value = 0
        with patch("core.bash_bootstrap.ctypes.CDLL", return_value=library):
            restrict_command()
            library.seccomp_load.assert_called_once_with(5)
            library.seccomp_release.assert_called_once_with(5)
            library.seccomp_load.return_value = -1
            with self.assertRaises(RuntimeError):
                restrict_command()
        self.assertEqual(library.seccomp_release.call_count, 2)

    def test_relay_waits_for_local_connection(self):
        relay = Mock(poll=Mock(return_value=None))
        with (
            patch("core.bash_bootstrap.subprocess.Popen", return_value=relay) as launch,
            patch("core.bash_bootstrap.socket.create_connection", return_value=nullcontext()) as connect,
        ):
            start_relay()
        self.assertIn("UNIX-CONNECT:/harness-proxy.sock", launch.call_args.args[0])
        connect.assert_called_once_with(("127.0.0.1", 3128), timeout=0.1)


class PyPIProxyTests(unittest.TestCase):
    @staticmethod
    def request(path, target):
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(2)
            connection.connect(str(path))
            connection.sendall(f"GET {target} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode())
            with http.client.HTTPResponse(connection) as response:
                response.begin()
                return response.status, response.read()

    def test_proxy_handler_routes_index_and_package_requests(self):
        package_path = "/packages/aa/sample-1.whl"
        index = {"files": [
            {"url": "https://files.pythonhosted.org" + package_path},
            {"url": "https://other.example.invalid" + package_path},
        ]}
        destinations = []

        @contextmanager
        def upstream(host, path, *, accept):
            destinations.append((host, path))
            payload = json.dumps(index).encode() if host == "pypi.org" else b"wheel bytes"
            stream = Mock(status=200, read=io.BytesIO(payload).read)
            stream.getheader.return_value = str(len(payload))
            yield stream

        handler = _PyPIHandler.__new__(_PyPIHandler)
        handler._headers = Mock()
        handler.send_error = Mock()
        with patch("core.pypi_proxy._request", side_effect=upstream):
            handler.path = "/simple/sample/"
            handler.wfile = io.BytesIO()
            handler.do_GET()
            self.assertEqual(json.loads(handler.wfile.getvalue())["files"], [{"url": PYPI_ADDRESS + package_path}])
            handler.path = package_path
            handler.wfile = io.BytesIO()
            handler.do_GET()
            self.assertEqual(handler.wfile.getvalue(), b"wheel bytes")
            handler.path = "/robots.txt"
            handler.do_GET()
            handler.send_error.assert_called_once_with(403)
        self.assertEqual(destinations, [("pypi.org", "/simple/sample/"), ("files.pythonhosted.org", package_path)])

    def test_proxy_socket_serves_and_cleans_up_if_available(self):
        with TemporaryDirectory() as directory:
            with socket.socket(socket.AF_UNIX) as probe:
                try:
                    probe.bind(str(Path(directory) / "probe.sock"))
                except PermissionError:
                    self.skipTest("The host does not allow binding local Unix sockets")
        with pypi_proxy() as path:
            self.assertEqual(self.request(path, "/robots.txt")[0], 403)
        self.assertFalse(path.exists())
