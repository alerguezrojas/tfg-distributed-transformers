"""Seguridad de las rutas que escriben que no es una dependencia de FastAPI: el token de
escritura (estilo Jupyter) y el límite real del cuerpo.

El token lo genera ``paravit web`` al arrancar, se guarda con permisos 0600 y se imprime en la
URL de arranque. Quien abre esa URL recibe una cookie ``HttpOnly`` y ``SameSite=Strict``; sin ella
las rutas que escriben dan 403 (otro usuario de la misma máquina, que puede llegar a 127.0.0.1,
no la tiene). Las lecturas siguen abiertas. El token se recibe ya generado: aquí no se lee el
fichero en cada petición.
"""
from __future__ import annotations

import json
import os
import re
import secrets
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.i18n import tr

COOKIE = "paravit_token"
MAX_BODY_BYTES = 65_536


def new_token() -> str:
    return secrets.token_urlsafe(32)


def default_token_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "paravit" / "web_token"


def write_token_file(token: str, path: Path | None = None) -> Path:
    """Save ``token`` with mode 0600, creating the folder if needed. An existing file (or link)
    is removed first and the new one is created exclusively, so the mode is never looser than
    0600 and a link planted by someone else is not followed."""
    path = Path(path) if path else default_token_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(token)
    return path


def cookie_value(headers: list[tuple[bytes, bytes]]) -> str | None:
    raw = dict(headers).get(b"cookie")
    if not raw:
        return None
    jar: SimpleCookie = SimpleCookie()
    try:
        jar.load(raw.decode("latin-1"))
    except Exception:       # a malformed Cookie header is just "no cookie"
        return None
    morsel = jar.get(COOKIE)
    return morsel.value if morsel else None


def token_matches(given: str | None, token: str) -> bool:
    """Constant-time comparison."""
    return given is not None and secrets.compare_digest(given.encode(), token.encode())


class TokenCookieMiddleware:
    """A GET with the right ``?token=`` sets the cookie and redirects to the same URL without it
    (so the token does not stay in the address bar, history or ``Referer``). A wrong token does
    nothing: the page is served as usual and no cookie is set."""

    def __init__(self, app: ASGIApp, token: str | None) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.token is None or scope["type"] != "http" or scope["method"] != "GET":
            await self.app(scope, receive, send)
            return
        pairs = parse_qsl(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True)
        given = next((v for k, v in pairs if k == "token"), None)
        if given is None or not token_matches(given, self.token):
            await self.app(scope, receive, send)
            return
        rest = urlencode([(k, v) for k, v in pairs if k != "token"])
        location = scope["path"] + (f"?{rest}" if rest else "")
        headers = [(b"location", location.encode("latin-1")), (b"content-length", b"0"),
                   (b"cache-control", b"no-store"),
                   (b"set-cookie", f"{COOKIE}={self.token}; HttpOnly; SameSite=Strict; Path=/".encode())]
        await send({"type": "http.response.start", "status": 303, "headers": headers})
        await send({"type": "http.response.body", "body": b""})


class _TooLarge(Exception):
    pass


class BodyLimitMiddleware:
    """Rejects a POST to ``/api`` whose body is over ``limit`` bytes: by ``Content-Length`` before
    reading and, with no length (chunked), by counting the bytes as they are read (413). ``larger``
    gives the routes that take a file their own limit: a regular expression of the whole path."""

    def __init__(self, app: ASGIApp, limit: int = MAX_BODY_BYTES, larger: dict[str, int] | None = None) -> None:
        self.app = app
        self.limit = limit
        self.larger = [(re.compile(path), size) for path, size in (larger or {}).items()]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith("/api"):
            await self.app(scope, receive, send)
            return
        limit = next((size for path, size in self.larger if path.fullmatch(scope["path"])), self.limit)
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            await self._reject(send)
            return
        seen = 0
        over = False
        started = False

        async def counting() -> Message:
            nonlocal seen, over
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    over = True
                    raise _TooLarge
            return message

        async def tracking(message: Message) -> None:
            nonlocal started
            if over:                       # FastAPI turns a failed read into its own 400: drop it
                return
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counting, tracking)
        except _TooLarge:
            pass
        if over and not started:
            await self._reject(send)

    @staticmethod
    async def _reject(send: Send) -> None:
        body = json.dumps({"detail": tr("The request is too large.", "La petición es demasiado grande.")}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
