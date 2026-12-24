"""``paravit sync``: trae a ``logs/<env>/`` los logs de un clúster remoto mientras entrena.

Solo reutiliza una conexión SSH que abrió el usuario (ControlMaster) o un alias de ``~/.ssh/config``:
``BatchMode=yes`` (nunca pregunta una contraseña), ``ControlMaster=no`` (nunca abre una maestra) y
tiempos cortos. No guarda ni pide credenciales; el host y las opciones de SSH vienen de la línea de
comandos o del entorno, nunca del repositorio. Copia solo lo reciente y solo lo que es log
(``train_*.log``, ``events_*.jsonl`` o su ``.gz``, ``run_*.json``, CSV), con ``rsync -a --update`` (conserva la
fecha original y no pisa un fichero local más nuevo) y sin ``--delete``. Sin torch.

Los tiempos de un run remoto van con el reloj del clúster; el desfase medido (``date +%s`` remoto
frente al local) queda en el estado para que la web decida si el run sigue vivo.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.jobs import runner
from src.log_storage import is_packed, stored
from src.remote import state as remote_state

ENV_HOST = "PARAVIT_SYNC_HOST"
ENV_SSH_OPTS = "PARAVIT_SYNC_SSH_OPTS"
DEFAULT_SINCE_HOURS = 24.0
CONNECT_TIMEOUT_S = 10
LIST_TIMEOUT_S = 60
RSYNC_TIMEOUT_S = 300
PATTERNS = ("train_*.log", "events_*.jsonl", "events_*.jsonl.gz", "run_*.json", "*.csv")
_HOST_RE = re.compile(r"^[A-Za-z0-9_.@:\[\]-]+$")
_STAMP_RE = re.compile(r"_(\d{8}_\d{6})\.[A-Za-z0-9]+(?:\.gz)?$")

# Mensajes cortos para el estado: nunca llevan el host, el usuario ni la salida de ssh.
ERRORS = {
    "no_connection": "No SSH connection (is the master connection open?)",
    "timeout": "The remote did not answer in time",
    "remote_failed": "The remote command failed (does the logs folder exist?)",
    "rsync_failed": "rsync failed copying the logs",
    "no_rsync": "rsync or ssh is not installed on this machine",
    "unexpected": "Unexpected error while syncing",
}


class SyncError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(ERRORS[code])
        self.code = code


@dataclass(frozen=True)
class RemoteConfig:
    logs_dirs: tuple[str, ...]
    queue_cmd: str | None = None


@dataclass
class SyncOptions:
    host: str
    ssh_options: list[str] = field(default_factory=list)
    since_hours: float = DEFAULT_SINCE_HOURS


def remote_config(profile_remote: Mapping[str, Any]) -> RemoteConfig:
    """Validate the ``remote:`` section of a machine profile."""
    dirs = profile_remote.get("logs_dirs")
    if (not isinstance(dirs, list) or not dirs
            or not all(isinstance(d, str) and d.strip() for d in dirs)):
        raise ValueError("remote.logs_dirs debe ser una lista de rutas del clúster")
    for d in dirs:
        check_remote_path(d)
    queue = profile_remote.get("queue_cmd")
    if queue is not None and not isinstance(queue, str):
        raise ValueError("remote.queue_cmd debe ser un texto")
    return RemoteConfig(tuple(dirs), queue or None)


def check_remote_path(path: str) -> str:
    if ".." in Path(path).parts or "\n" in path or "\0" in path:
        raise ValueError(f"ruta remota no válida: {path!r}")
    return path


def check_host(host: str) -> str:
    if not host or host.startswith("-") or not _HOST_RE.match(host):
        raise ValueError("host no válido (usuario@host o un alias de ~/.ssh/config)")
    return host


def resolve_options(host: str | None, ssh_options: Sequence[str] | None, since_hours: float,
                    environ: Mapping[str, str] | None = None) -> SyncOptions:
    """Host and SSH options from the command line, else from the environment."""
    env = os.environ if environ is None else environ
    host = host or env.get(ENV_HOST)
    if not host:
        raise ValueError(f"falta el destino SSH: --host o {ENV_HOST} (usuario@host o un alias)")
    opts = [tok for o in (ssh_options or []) for tok in shlex.split(o)]
    if not opts and env.get(ENV_SSH_OPTS):
        opts = shlex.split(env[ENV_SSH_OPTS])
    if since_hours <= 0:
        raise ValueError("--since-hours debe ser mayor que 0")
    return SyncOptions(check_host(host), opts, since_hours)


def remote_path(path: str) -> str:
    """A path for the remote shell: ``~`` stays expandable, the rest is quoted."""
    check_remote_path(path)
    if path == "~":
        return "~"
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    return shlex.quote(path)


SSH = "ssh"


def rsync_path(path: str) -> str:
    """A path for rsync's source: with ``--files-from`` (so ``-R``) and ``--protect-args`` rsync
    sends it as is, so no quoting; the remote working directory already is the home (a leading
    ``~/`` would be escaped by rsync >= 3.2.4 and not found)."""
    check_remote_path(path)
    if path == "~":
        return "."
    return path[2:] if path.startswith("~/") else path


def ssh_base(opts: SyncOptions) -> list[str]:
    """``ssh`` without the destination. Ours go first (ssh keeps the first value of an option)."""
    return [SSH, "-o", "BatchMode=yes", "-o", "ControlMaster=no",
            "-o", f"ConnectTimeout={CONNECT_TIMEOUT_S}", "-o", "ServerAliveInterval=15",
            *opts.ssh_options]


def find_command(directory: str, since_hours: float) -> str:
    """Remote shell line: the remote clock, then the recent log files of ``directory`` (relative)."""
    names = " -o ".join(f"-name {shlex.quote(p)}" for p in PATTERNS)
    minutes = max(1, int(since_hours * 60))
    return (f"date +%s; cd {remote_path(directory)} && find . -type f -mmin -{minutes} "
            f"-not -path '*/checkpoints/*' \\( {names} \\) -printf '%P\\n'")


def _run(cmd: list[str], *, timeout: float, input_text: str | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, input=input_text, stdin=None if input_text is not None else subprocess.DEVNULL,
                              capture_output=True, text=True, errors="replace", timeout=timeout,
                              check=False)
    except subprocess.TimeoutExpired as exc:
        raise SyncError("timeout") from exc
    except FileNotFoundError as exc:
        raise SyncError("no_rsync") from exc


def _failure(proc: subprocess.CompletedProcess, kind: str) -> SyncError:
    # 255 is ssh's own failure (no master connection, refused, timeout): no connection.
    return SyncError("no_connection" if proc.returncode == 255 else kind)


def list_recent(opts: SyncOptions, directory: str) -> tuple[float, list[str]]:
    """(remote clock, files modified in the last ``since_hours`` relative to ``directory``)."""
    proc = _run([*ssh_base(opts), opts.host, find_command(directory, opts.since_hours)],
                timeout=LIST_TIMEOUT_S)
    if proc.returncode != 0:
        raise _failure(proc, "remote_failed")
    lines = proc.stdout.splitlines()
    try:
        remote_now = float(lines[0])
    except (IndexError, ValueError) as exc:
        raise SyncError("remote_failed") from exc
    files = []
    for line in lines[1:]:
        if line and not line.startswith("/") and ".." not in Path(line).parts:
            files.append(line)
    return remote_now, files


def rsync_command(opts: SyncOptions, directory: str, dest: Path) -> list[str]:
    # NEVER --delete: what the cluster erased stays here. --update: a newer local file is kept.
    # --no-links: a symlink the cluster planted is not followed nor copied.
    return ["rsync", "-a", "--no-links", "--update", "--files-from=-", "--protect-args",
            f"--timeout={CONNECT_TIMEOUT_S * 6}", "--out-format=%l|%n", "-e", shlex.join(ssh_base(opts)),
            f"{opts.host}:{rsync_path(directory)}/", f"{dest}/"]


def copy_files(opts: SyncOptions, directory: str, dest: Path, files: list[str]) -> list[tuple[str, int]]:
    """Copy ``files`` (relative to ``directory``) into ``dest``; (name, size) of each transferred."""
    dest.mkdir(parents=True, exist_ok=True)
    proc = _run(rsync_command(opts, directory, dest), timeout=RSYNC_TIMEOUT_S,
                input_text="\n".join(files) + "\n")
    if proc.returncode not in (0, 24):      # 24: files vanished meanwhile (a log rotated): partial success
        raise _failure(proc, "rsync_failed")
    out = []
    for line in proc.stdout.splitlines():
        size, _, name = line.partition("|")
        if size.isdigit() and name and not name.endswith("/"):
            out.append((name, int(size)))
    return out


def packed_here(dest: Path, name: str) -> bool:
    """Whether ``name`` is an events file that ``paravit compact`` already packed here (only complete
    ones are): it would come again, next to its packed copy."""
    return Path(name).name.startswith("events_") and is_packed(stored(dest / name))


def run_ids(names: Sequence[str]) -> list[str]:
    """Run timestamps (``DDMMYYYY_HHMMSS``) of the files touched, in order of first appearance."""
    seen: dict[str, None] = {}
    for name in names:
        m = _STAMP_RE.search(name)
        if m:
            seen.setdefault(m.group(1))
    return list(seen)


def parse_queue(text: str) -> list[dict[str, str]]:
    """Slurm ``squeue -o '%i|%j|%T|%M|%N|%R'``: id, name, state, elapsed, node (or reason)."""
    rows = []
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) < 6 or not parts[0].strip():
            continue
        node, reason = parts[4].strip(), parts[5].strip()
        rows.append({"id": parts[0].strip(), "name": parts[1].strip(), "state": parts[2].strip(),
                     "elapsed": parts[3].strip(), "where": node if node and node != "(null)" else reason})
    return rows


def read_queue(opts: SyncOptions, queue_cmd: str) -> list[dict[str, str]] | None:
    """The cluster's queue, or None when it cannot be read (it never fails the sync)."""
    try:
        proc = _run([*ssh_base(opts), opts.host, queue_cmd], timeout=LIST_TIMEOUT_S)
    except SyncError:
        return None
    return parse_queue(proc.stdout) if proc.returncode == 0 else None


def sync_once(name: str, env: str, config: RemoteConfig, opts: SyncOptions, *,
              logs_dir: Path | None = None, jobs_dir: Path | None = None,
              now: Callable[[], float] = time.time) -> dict[str, Any]:
    """One pass: copy what changed, read the queue and write ``jobs/remote/<name>.json``."""
    dest = Path(logs_dir or runner.LOGS_DIR) / env
    previous = remote_state.read_state(name, jobs_dir) or {}
    tried = now()
    state: dict[str, Any] = {
        **{k: previous.get(k) for k in ("last_ok", "queue", "queue_at", "clock_offset_s")},
        "name": name, "env": env, "last_try": tried, "ok": False, "error": None, "error_code": None,
        "files_copied": 0, "bytes": 0, "runs": []}
    copied: list[tuple[str, int]] = []
    try:
        for directory in config.logs_dirs:
            t0 = now()
            remote_now, files = list_recent(opts, directory)
            state["clock_offset_s"] = round(remote_now - (t0 + now()) / 2)
            files = [f for f in files if not packed_here(dest, f)]
            if files:
                copied += copy_files(opts, directory, dest, files)
        state.update(ok=True, last_ok=now())
    except SyncError as exc:
        state.update(error=str(exc), error_code=exc.code)
    except (OSError, ValueError):      # e.g. a full disk: the --every loop must not die
        state.update(error=ERRORS["unexpected"], error_code="unexpected")

    state.update(files_copied=len(copied), bytes=sum(s for _, s in copied),
                 runs=run_ids([n for n, _ in copied]))
    if state["ok"] and config.queue_cmd:
        queue = read_queue(opts, config.queue_cmd)
        state.update(queue=queue, queue_at=now() if queue is not None else state["queue_at"])
    remote_state.write_state(name, state, jobs_dir)
    return state


def describe(state: Mapping[str, Any]) -> str:
    if state.get("ok"):
        return f"{state['name']}: {state['files_copied']} ficheros, {state['bytes']} bytes, {len(state['runs'])} runs"
    return f"{state['name']}: ERROR {state.get('error')}"


def run_sync(name: str, env: str, config: RemoteConfig, opts: SyncOptions, *, every: float | None = None,
             logs_dir: Path | None = None, jobs_dir: Path | None = None,
             echo: Callable[[str], None] = print,
             sleep: Callable[[float], None] = time.sleep) -> int:
    """Sync once (exit code 0 if it worked, 1 if not) or every ``every`` seconds until Ctrl+C."""
    try:
        while True:
            state = sync_once(name, env, config, opts, logs_dir=logs_dir, jobs_dir=jobs_dir)
            echo(describe(state))
            if every is None:
                return 0 if state["ok"] else 1
            sleep(every)
    except KeyboardInterrupt:
        echo("Sincronización detenida.")
        return 0
