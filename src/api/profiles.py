"""Model cards and dataset shapes for the predictor, without torch in the API process.

The curated ``MODEL_TABLE`` models at 3 x 224 px need nothing. Any other model, channel count or
resolution has to be profiled (parameters, FLOPs and saved activations come from running the model
once), which needs torch: ``ProfileStore`` does it in a child process (``profile_worker``) and
keeps the answer in memory and in a small JSON file, so each combination is profiled once. The
same goes for a dataset's channels and classes, which only the registry knows.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from src.data import hf_store
from src.performance_model import MODEL_TABLE, ModelSpec

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_S = 240
_SAFE_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,120}")
_MISSING = object()
_TABLE_SHAPE = (3, 224)          # channels and pixels of the curated table

#: Answer of a lookup that is not cached when computing is off.
PENDING = object()

#: Version of the cached model profiles: bump it when ``ModelSpec`` gains a measured field, so the
#: cards cached before are profiled again instead of being read without it. 2 = with
#: ``saved_amp_gb_per_img`` (19/12/2026).
MODEL_PROFILE_VERSION = 3


def default_cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "paravit" / "web_profiles.json"


def table_spec(name: str, in_chans: int, img_size: int) -> ModelSpec | None:
    """The curated entry when ``name`` is in the table at its own setup, else None."""
    entry = MODEL_TABLE.get(name.strip().split(".", 1)[0])
    return entry if entry is not None and (in_chans, img_size) == _TABLE_SHAPE else None


class ProfileStore:
    """Profiles of models and datasets: table, memory, file, then a child process."""

    def __init__(self, path: Path | None = None, run=None) -> None:
        self._path = path if path is not None else default_cache_path()
        self._run = run or self._subprocess
        self._lock = threading.Lock()
        self._one_at_a_time = threading.Lock()      # a profile holds ~1 GB: never two at once
        self._data: dict[str, object] | None = None

    # ── cache ───────────────────────────────────────────────────────────────────

    def _load(self) -> dict[str, object]:
        if self._data is None:
            try:
                loaded = json.loads(self._path.read_text())
                self._data = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                self._data = {}
        return self._data

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(self._data, f)
            os.replace(tmp, self._path)
        except OSError:
            pass                 # a cache that cannot be written is only slower

    def _get(self, key: str):
        with self._lock:
            return self._load().get(key, _MISSING)

    def _put(self, key: str, value) -> None:
        with self._lock:
            self._load()[key] = value
            self._save()

    # ── child process ───────────────────────────────────────────────────────────

    @staticmethod
    def _subprocess(args: list[str]):
        """Run the worker; the decoded JSON, or ``_MISSING`` if it failed (not cached)."""
        try:
            done = subprocess.run([sys.executable, "-m", "src.api.profile_worker", *args],
                                  cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT_S)
            return json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else _MISSING
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return _MISSING

    def _profile(self, key: str, args: list[str]):
        """The answer of the worker, kept under ``key``; ``_MISSING`` if it failed. Whoever waited for
        another request to profile the same takes its answer instead of profiling it again."""
        with self._one_at_a_time:
            cached = self._get(key)
            if cached is _MISSING:
                cached = self._run(args)
                if cached is not _MISSING:
                    self._put(key, cached)
        return cached

    # ── lookups ─────────────────────────────────────────────────────────────────

    def model(self, name: str, in_chans: int, num_classes: int, img_size: int,
              compute: bool = True):
        """The model card (``ModelSpec``), ``None`` if it cannot be profiled, or ``PENDING``
        (``compute`` is off and it is not known yet)."""
        spec = table_spec(name, in_chans, img_size)
        if spec is not None:
            return spec
        if not _SAFE_NAME.fullmatch(name):
            return None
        key = f"model|v{MODEL_PROFILE_VERSION}|{name}|{in_chans}|{num_classes}|{img_size}"
        cached = self._get(key)
        if cached is _MISSING:
            if not compute:
                return PENDING
            cached = self._profile(key, ["model", name, str(in_chans), str(num_classes), str(img_size)])
            if cached is _MISSING:
                return None
        return None if cached is None else ModelSpec(**cached)

    def dataset(self, name: str, compute: bool = True):
        """``(in_channels, num_classes)`` of a registered dataset, ``None`` or ``PENDING`` (same
        conventions as :meth:`model`)."""
        if not _SAFE_NAME.fullmatch(name):
            return None
        if hf_store.is_hub(name):                     # its card says it; nothing to import
            meta = hf_store.read_meta(name)
            return None if meta is None else (3, len(meta.classes))
        key = f"dataset|{name}"
        cached = self._get(key)
        if cached is _MISSING:
            if not compute:
                return PENDING
            cached = self._profile(key, ["dataset", name])
            if cached is _MISSING:
                return None
        return None if cached is None else (int(cached[0]), int(cached[1]))

    def catalog(self) -> dict[str, dict] | None:
        """What the registry says of every dataset (``classes``, ``task``, ``in_channels``,
        ``ordinal``, ``loose_images``), or None if it cannot be read. It is kept in the cache file under the date of
        the dataset modules, so a new or edited dataset is read again."""
        newest = max((f.stat().st_mtime_ns for f in (ROOT / "src" / "data").glob("*.py")), default=0)
        key = f"catalog|v2|{newest}"                  # v2: with loose_images
        cached = self._get(key)
        if cached is _MISSING:
            cached = self._profile(key, ["catalog"])
            if cached is _MISSING:
                return None
        return {**cached, **_hub_entries()} if isinstance(cached, dict) else None


def _hub_entries() -> dict[str, dict]:
    """The datasets of Hugging Face on this machine, as the registry describes the others."""
    metas = [m for n in hf_store.names() if (m := hf_store.read_meta(n)) is not None]
    return {m.name: {"classes": list(m.classes), "task": m.task, "in_channels": 3, "ordinal": False, "loose_images": True}
            for m in metas}
