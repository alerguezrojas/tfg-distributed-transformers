"""Idioma de las frases que genera el servidor (docs/web_idiomas.md, sección 3).

Un ``ContextVar`` guarda el idioma de la petición en curso: la API lo fija con la cabecera
``X-Paravit-Lang`` (``src/api/app.py``) y Streamlit no lo toca, así que sigue en inglés. Quien
construye una frase llama a :func:`tr` con las dos versiones. Módulo puro: sin Streamlit, sin
torch, sin I/O.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

LANGS = ("en", "es")
DEFAULT_LANG = "en"
THIN = " "            # espacio fino sin salto: separador de miles en español

_lang: ContextVar[str] = ContextVar("paravit_lang", default=DEFAULT_LANG)


def normalize(lang: str | None) -> str:
    """``"es"`` o ``"en"``; cualquier otro valor (o ninguno) cae a inglés."""
    code = (lang or "").strip().lower()
    return code if code in LANGS else DEFAULT_LANG


def get_lang() -> str:
    return _lang.get()


def set_lang(lang: str | None) -> Token:
    """Fija el idioma y devuelve el token para restaurarlo con :func:`reset_lang`."""
    return _lang.set(normalize(lang))


def reset_lang(token: Token) -> None:
    _lang.reset(token)


@contextmanager
def use_lang(lang: str | None) -> Iterator[None]:
    token = set_lang(lang)
    try:
        yield
    finally:
        reset_lang(token)


def is_es() -> bool:
    return _lang.get() == "es"


def tr(en: str, es: str, **kw) -> str:
    """La frase en el idioma actual, con ``{campos}`` rellenados con ``kw`` (``str.format``)."""
    text = es if is_es() else en
    return text.format(**kw) if kw else text


# ── Números (misma regla que frontend/src/lib/format.ts) ──────────────────────

def group(text: str) -> str:
    """Miles de un número ya formateado en inglés (``15,807`` pasa a ``15 807`` en español)."""
    return text.replace(",", THIN) if is_es() else text


def fmt_int(value: float, digits: int = 0) -> str:
    """Número con separador de miles; ``digits`` decimales como máximo."""
    return group(f"{value:,.{digits}f}")


def pct(value: str) -> str:
    """``"20%"`` en inglés, ``"20 %"`` en español (con espacio, como ``frontend/src/i18n/es.ts``)."""
    return f"{value} %" if is_es() else f"{value}%"


def join_and(items: list[str]) -> str:
    """``"a, b and c"`` / ``"a, b y c"``."""
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + tr(" and ", " y ") + items[-1]


def cat(en: str, catalog: dict[str, str]) -> str:
    """``en`` as is, or its Spanish entry of ``catalog`` (keyed by the English text) in Spanish.
    For module constants that other code (tests, Streamlit) keeps comparing in English."""
    return catalog.get(en, en) if is_es() else en
