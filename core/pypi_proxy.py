"""Local proxy for the PyPI index and package files."""

import http.client
import ipaddress
import json
import re
import socket
import ssl
from collections.abc import Iterator
from contextlib import contextmanager, closing
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Thread
from urllib.parse import unquote, urlsplit


PYPI_ADDRESS = "http://127.0.0.1:3128"
_INDEX_HOST = "pypi.org"
_FILES_HOST = "files.pythonhosted.org"
_INDEX_PATH = re.compile(r"/simple/[a-z0-9][a-z0-9._-]*/", re.ASCII)
_FILE_PATH = re.compile(r"/packages/(?:[a-z0-9_-]+/)+[a-z0-9_.+%-]+", re.ASCII | re.IGNORECASE)
_INDEX_FORMAT = "application/vnd.pypi.simple.v1+json"
_INDEX_LIMIT = 16 * 1024 * 1024
_FILE_LIMIT = 128 * 1024 * 1024
_TIMEOUT = 5


def _is_package_path(path: str) -> bool:
    decoded = unquote(path)
    return (
        decoded.count("/") == path.count("/")
        and "%" not in decoded
        and decoded.rsplit("/", 1)[-1] not in {".", ".."}
        and _FILE_PATH.fullmatch(path) is not None
        and _FILE_PATH.fullmatch(decoded) is not None
    )


def _rewrite_index(data: bytes) -> bytes:
    index = json.loads(data)
    files = []
    for package in index["files"]:
        url = urlsplit(package["url"])
        if url.scheme == "https" and url.netloc == _FILES_HOST and _is_package_path(url.path) and not url.query:
            files.append({**package, "url": PYPI_ADDRESS + url.path})
    index["files"] = files
    return json.dumps(index, ensure_ascii=False).encode("utf-8")


@contextmanager
def _request(host: str, path: str, *, accept: str) -> Iterator[http.client.HTTPResponse]:
    # Connect to the validated public address while preserving TLS hostname verification.
    for _, _, _, _, address in socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM):
        ip = ipaddress.ip_address(address[0])
        if not ip.is_global or ip.is_multicast:
            continue
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as raw:
            raw.settimeout(_TIMEOUT)
            try:
                raw.connect(address)
            except OSError:
                continue
            with closing(http.client.HTTPSConnection(host, timeout=_TIMEOUT)) as connection:
                connection.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
                connection.request("GET", path, headers={"Accept": accept})
                with closing(connection.getresponse()) as response:
                    yield response
                return
    raise OSError("PyPI недоступен.")


class _PyPIHandler(BaseHTTPRequestHandler):
    started_response = False

    def setup(self) -> None:
        self.request.settimeout(_TIMEOUT)
        super().setup()

    def do_GET(self) -> None:
        if _INDEX_PATH.fullmatch(self.path):
            host, accept = _INDEX_HOST, _INDEX_FORMAT
        elif _is_package_path(self.path):
            host, accept = _FILES_HOST, "application/octet-stream"
        else:
            self.send_error(403)
            return

        try:
            with _request(host, self.path, accept=accept) as upstream:
                if upstream.status != 200:
                    self.send_error(404 if upstream.status == 404 else 502)
                    return
                if host == _INDEX_HOST:
                    data = upstream.read(_INDEX_LIMIT + 1)
                    if len(data) > _INDEX_LIMIT:
                        self.send_error(502)
                        return
                    data = _rewrite_index(data)
                    self._headers(_INDEX_FORMAT, len(data))
                    self.wfile.write(data)
                else:
                    self._send_package(upstream)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            # Close an incomplete download once the headers have been sent.
            if not self.started_response:
                self.send_error(502)

    def do_CONNECT(self) -> None:
        self.send_error(403)

    def _headers(self, content_type: str, length: int) -> None:
        self.started_response = True
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.end_headers()

    def _send_package(self, upstream: http.client.HTTPResponse) -> None:
        length = int(upstream.getheader("Content-Length") or "-1")
        if not 0 <= length <= _FILE_LIMIT:
            self.send_error(502)
            return
        self._headers("application/octet-stream", length)
        while chunk := upstream.read(65536):
            self.wfile.write(chunk)

    def log_message(self, format: str, *args: object) -> None:
        return


class _Proxy(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str):
        self.slots = BoundedSemaphore(12)
        super().__init__(path, _PyPIHandler)

    def process_request(self, request: socket.socket, client_address: str) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request: socket.socket, client_address: str) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request: socket.socket, client_address: str) -> None:
        return


@contextmanager
def pypi_proxy() -> Iterator[Path]:
    with TemporaryDirectory(prefix="harness-pypi-") as directory:
        path = Path(directory) / "proxy.sock"
        with _Proxy(str(path)) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            thread.start()
            try:
                yield path
            finally:
                server.shutdown()
                thread.join()
