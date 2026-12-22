"""Descarga una red de timm o un dataset de MedMNIST: ``python -m src.explore.fetch model|dataset NOMBRE``.

Es el proceso que lanza la web (``src/jobs/downloads.py``) y también ``paravit download``. Solo acepta
nombres del catálogo, comprueba el espacio libre antes de empezar y la suma publicada al terminar
(SHA-256 los pesos, MD5 los datasets). Escribe una línea ``progress <hechos> <total>`` por segundo, que es
lo que lee la web.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import signal
import socket
import sys
import time
from pathlib import Path

from src.explore import catalog, local
from src.i18n import LANGS, fmt_int, set_lang, tr

KINDS = ("model", "dataset")
MARGIN = 500_000_000                 # bytes left free after the download
PROGRESS = "progress"
_STALL_S = 60
_SHA256 = re.compile(r"[0-9a-f]{64}")


class Refused(RuntimeError):
    """The download does not start (unknown name, no folder, no space)."""


def size_of(kind: str, name: str) -> int:
    """Bytes of a catalogued download. Raises ``Refused`` for anything else."""
    if kind == "model" and name in catalog.models():
        return catalog.models()[name].bytes
    if kind == "dataset" and name in local.DATASET_BYTES:
        return local.DATASET_BYTES[name]
    raise Refused(tr("{n} is not in the catalogue", "{n} no está en el catálogo", n=name))


def target_folder(kind: str, name: str) -> Path:
    if kind == "model":
        return local.hub_cache()
    folder = local.dataset_folder(name)
    if folder is None:
        raise Refused(tr("this machine has no folder for MedMNIST: set data_roots.medmnist in its profile (configs/machines/)",
                         "esta máquina no tiene carpeta para MedMNIST: indiquen data_roots.medmnist en su perfil (configs/machines/)"))
    if not folder.is_dir() and not folder.parent.is_dir():      # a disk that is not mounted
        raise Refused(tr("{f} does not exist: is its disk mounted?", "{f} no existe: ¿está montado su disco?", f=folder.parent))
    return folder


def check(kind: str, name: str) -> tuple[int, Path]:
    """``(bytes, folder)`` if it can start; raises ``Refused`` with the reason if not."""
    size, folder = size_of(kind, name), target_folder(kind, name)
    free = local.free_bytes(folder)
    if free < size + MARGIN:
        raise Refused(tr("it needs {s} GB and {f} has {g} GB free", "hacen falta {s} GB y en {f} quedan {g} GB libres",
                         s=fmt_int((size + MARGIN) / 1e9, 1), f=folder, g=fmt_int(free / 1e9, 1)))
    return size, folder


class Reporter:
    """Prints the progress, at most once a second and at the end."""

    def __init__(self, every: float = 1.0) -> None:
        self.every, self.last = every, 0.0

    def __call__(self, done: int, total: int) -> None:
        now = time.monotonic()
        if now - self.last >= self.every or done >= total:
            self.last = now
            print(PROGRESS, done, total, flush=True)


def _bar(report: Reporter, size: int):
    """The progress bar class ``huggingface_hub`` asks for, writing to ``report``."""
    from tqdm.auto import tqdm

    class Bar(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            super().__init__(*args, **{**kwargs, "disable": True})
            self.seen = kwargs.get("initial", 0) or 0
            self.whole = kwargs.get("total") or size

        def update(self, n=1):
            self.seen += n or 0
            report(int(min(self.seen, self.whole)), int(self.whole))

    return Bar


def _published_sha256(repo: str) -> str:
    """The SHA-256 the server announces for the weights. The name of the file in the cache does not
    serve: with Xet it is another hash."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    found = (get_hf_file_metadata(hf_hub_url(repo, local.WEIGHTS), token=False).etag or "").strip('"')
    if not _SHA256.fullmatch(found):
        raise OSError(tr("the server does not publish the SHA-256 of {n}, so it could not be checked: nothing was downloaded",
                         "el servidor no publica el SHA-256 de {n} y no se podría comprobar: no se ha descargado nada",
                         n=local.WEIGHTS))
    return found


def _check_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        while path.is_symlink():                 # snapshot -> blob -> shared blob
            target = path.parent / path.readlink()
            path.unlink()
            path = target
        path.unlink(missing_ok=True)
        raise OSError(tr("the SHA-256 is not the published one: the file has been removed",
                         "el SHA-256 no es el publicado: se ha borrado el fichero"))


def _weights(name: str, size: int, report: Reporter) -> Path:
    from huggingface_hub import hf_hub_download
    repo = catalog.models()[name].repo
    try:
        expected = _published_sha256(repo)
        path = Path(hf_hub_download(repo, local.WEIGHTS, token=False, tqdm_class=_bar(report, size)))
    except OSError:
        raise
    except Exception as err:         # the HTTP client of the hub has its own errors, which are not OSError
        raise OSError(tr("Hugging Face did not answer: {e}", "Hugging Face no respondió: {e}",
                         e=str(err) or type(err).__name__)) from err
    _check_sha256(path, expected)
    return path


def fetch(kind: str, name: str, report: Reporter | None = None) -> Path:
    report = report or Reporter()
    size, folder = check(kind, name)
    if kind == "model":
        path = _weights(name, size, report)
    else:
        from src.data.medmnist import SUBSETS, download
        path = download(SUBSETS[name], folder, progress=report)
    print(PROGRESS, size, size, flush=True)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download weights of timm or a MedMNIST dataset")
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("name")
    parser.add_argument("--lang", choices=LANGS, default="en", help="language of the messages")
    args = parser.parse_args(argv)
    set_lang(args.lang)
    socket.setdefaulttimeout(_STALL_S)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))      # lets the partial file be removed
    try:
        print(f"saved in {fetch(args.kind, args.name)}")
    except (Refused, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
