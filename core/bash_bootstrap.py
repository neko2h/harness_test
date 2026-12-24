"""Подготовка доверенного сетевого моста перед запуском команды в песочнице."""

import ctypes
import errno
import os
import socket
import subprocess
import sys
from time import monotonic, sleep


class _SyscallArgument(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint), ("op", ctypes.c_int),
        ("value", ctypes.c_uint64), ("unused", ctypes.c_uint64),
    ]


def restrict_command() -> None:
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_uint, ctypes.POINTER(_SyscallArgument),
    ]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]

    allow = 0x7FFF0000
    deny = 0x00050000 | errno.EPERM
    equal = 4
    context = seccomp.seccomp_init(allow)
    if not context:
        raise RuntimeError("Не удалось создать фильтр seccomp.")
    try:
        unix_socket = _SyscallArgument(0, equal, socket.AF_UNIX, 0)
        rules = [
            (b"socket", unix_socket),
            (b"io_uring_setup", None),
            (b"ptrace", None),
            (b"process_vm_writev", None),
            (b"pidfd_getfd", None),
        ]
        for name, argument in rules:
            number = seccomp.seccomp_syscall_resolve_name(name)
            if number < 0 or seccomp.seccomp_rule_add_array(
                context, deny, number, int(argument is not None),
                ctypes.byref(argument) if argument is not None else None,
            ) != 0:
                raise RuntimeError(f"Не удалось ограничить системный вызов {name.decode()}.")
        if seccomp.seccomp_load(context) != 0:
            raise RuntimeError("Не удалось включить фильтр seccomp.")
    finally:
        seccomp.seccomp_release(context)


def start_relay() -> None:
    relay = subprocess.Popen(
        [
            "/harness-socat", "-T", "10",
            "TCP4-LISTEN:3128,bind=127.0.0.1,reuseaddr,fork,max-children=12",
            "UNIX-CONNECT:/harness-proxy.sock",
        ],
        stdin=subprocess.DEVNULL,
    )
    deadline = monotonic() + 2
    while monotonic() < deadline and relay.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", 3128), timeout=0.1):
                return
        except OSError:
            sleep(0.02)
    raise RuntimeError("Не удалось запустить локальный мост socat.")


if __name__ == "__main__":
    mode, command = sys.argv[1:]
    if mode == "pypi":
        start_relay()
    restrict_command()
    os.execv("/usr/bin/bash", ["/usr/bin/bash", "--noprofile", "--norc", "-o", "pipefail", "-c", command])
