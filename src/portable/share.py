"""Offers the files of ``bundle.py`` to another clone: on the local network, with a code, or in a zip.

The server only reads. It answers for the files of its list, by their position (never a path that comes in
the request), to whoever has the code of this time, and closes after a few wrong ones. It is plain HTTP: for the
network at home, not for the internet.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import socket
import threading
import zipfile
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8601
LIST = "list.json"
MAX_WRONG = 20
CHANGED = 410                                          # the file is not the one of the list any more
_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"          # without 0, O, 1 and I: it is typed by hand
_BLOCK = 2**20


@dataclass(frozen=True)
class Entry:
    name: str                   # its place in the clone
    size: int
    sha256: str
    mtime: int


def digest(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def listing(files: dict[str, Path]) -> list[Entry]:
    out = []
    for name, path in files.items():
        st = path.stat()
        out.append(Entry(name, st.st_size, digest(path), int(st.st_mtime)))
    return out


def new_code() -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(8))


def local_address() -> str:
    """The address of this machine on its network (nothing is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, files: dict[str, Path], entries: list[Entry], code: str, host: str = "0.0.0.0", port: int = PORT) -> None:
        self.paths = [files[e.name] for e in entries]
        self.stamps = [(e.size, e.mtime) for e in entries]
        self.list = json.dumps([asdict(e) for e in entries]).encode("utf-8")
        self.code, self.wrong, self.sent = code, 0, 0
        self.lock = threading.Lock()
        super().__init__((host, port), _Handler)

    def allows(self, given: str | None) -> bool:
        with self.lock:
            if self.wrong >= MAX_WRONG:
                return False
            good = hmac.compare_digest((given or "").encode("utf-8"), f"Bearer {self.code}".encode("utf-8"))
            self.wrong += not good
            return good


class _Handler(BaseHTTPRequestHandler):
    server: Server
    protocol_version = "HTTP/1.1"
    timeout = 60

    def log_message(self, *args) -> None:
        """Quiet: the terminal shows the progress."""

    def _refuse(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        if not self.server.allows(self.headers.get("Authorization")):
            return self._refuse(403)
        what = self.path.removeprefix("/")
        if what == LIST:
            self._head(len(self.server.list))
            self.wfile.write(self.server.list)
            return None
        if not what.isascii() or not what.isdigit() or int(what) >= len(self.server.paths):
            return self._refuse(404)
        position = int(what)
        try:
            f = open(self.server.paths[position], "rb")
        except OSError:
            return self._refuse(CHANGED)
        try:
            with f:
                st = os.fstat(f.fileno())
                if (st.st_size, int(st.st_mtime)) != self.server.stamps[position]:
                    return self._refuse(CHANGED)
                self._head(st.st_size)
                while block := f.read(_BLOCK):
                    self.wfile.write(block)
        except OSError:                          # the other side closed
            self.close_connection = True
            return None
        with self.server.lock:
            self.server.sent += 1
        return None

    def _head(self, size: int) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.end_headers()


def write_zip(files: dict[str, Path], entries: list[Entry], target: Path) -> int:
    """The same in a zip, for a USB stick. Returns its size."""
    part = target.with_name(target.name + ".part")
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:      # nearly everything is compressed already
            z.writestr(LIST, json.dumps([asdict(e) for e in entries]))
            for i, entry in enumerate(entries):
                z.write(files[entry.name], str(i))
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target.stat().st_size
