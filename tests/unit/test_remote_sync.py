"""``paravit sync``: comandos construidos, seguridad y estado (src/remote); sin red ni SSH."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.remote import state as remote_state
from src.remote import sync as rs

CFG = rs.RemoteConfig(("~/paravit-bloques/logs/verode",), "squeue -h")
OPTS = rs.SyncOptions("alguien@clusterX", ["-o", "ControlPath=/tmp/cm"], 24.0)
HOST_SECRETS = ("alguien", "clusterX")


def _cp(stdout="", returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout, "stderr con alguien@clusterX")


class Fake:
    """Replaces subprocess.run: answers by the program and records every call."""

    def __init__(self, find=None, rsync=None, queue=None):
        self.calls = []
        self.find = find if find is not None else _cp("1000\nvit/train_20122026_100000.log\n"
                                                        "vit/events_20122026_100000.jsonl\n")
        self.rsync = rsync if rsync is not None else _cp(
            "120|vit/train_20122026_100000.log\n30|vit/\n80|vit/events_20122026_100000.jsonl\n")
        self.queue = queue if queue is not None else _cp("4711|vit|RUNNING|0:12:03|nodo01|None\n"
                                                         "4712|bert|PENDING|0:00|(null)|Resources\n")

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if cmd[0] == "rsync":
            return self.rsync
        return self.find if "find" in cmd[-1] else self.queue


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(subprocess, "run", f)
    return f


def _sync(tmp_path, **kw):
    return rs.sync_once("verode", "verode", CFG, OPTS, logs_dir=tmp_path / "logs",
                        jobs_dir=tmp_path / "jobs", now=iter(range(2000, 3000)).__next__, **kw)


def test_ssh_never_asks_for_a_password_nor_opens_a_master(fake, tmp_path):
    _sync(tmp_path)
    for cmd, kw in fake.calls:
        flat = " ".join(cmd)
        assert "BatchMode=yes" in flat and "ControlMaster=no" in flat and "ConnectTimeout=" in flat
        assert flat.index("BatchMode=yes") < flat.index("ControlPath=/tmp/cm")   # ours first
        assert kw["timeout"] > 0 and "--delete" not in flat


def test_find_command_is_recent_only_without_checkpoints_and_quoted(fake, tmp_path):
    _sync(tmp_path)
    find = fake.calls[0][0][-1]
    assert find.startswith("date +%s; cd ~/paravit-bloques/logs/verode && find . -type f -mmin -1440")
    assert "-not -path '*/checkpoints/*'" in find
    for p in ("'train_*.log'", "'events_*.jsonl'", "'run_*.json'", "'*.csv'"):
        assert p in find


def test_rsync_keeps_dates_updates_only_and_never_deletes(fake, tmp_path):
    state = _sync(tmp_path)
    cmd, kw = fake.calls[1]
    assert cmd[:6] == ["rsync", "-a", "--no-links", "--update", "--files-from=-", "--protect-args"]
    assert "--delete" not in cmd and not any(c.startswith("--delete") for c in cmd)
    assert "BatchMode=yes" in cmd[cmd.index("-e") + 1]
    assert cmd[-2] == "alguien@clusterX:paravit-bloques/logs/verode/"      # relative to the remote home
    assert cmd[-1] == f"{tmp_path / 'logs' / 'verode'}/"
    assert kw["input"] == "vit/train_20122026_100000.log\nvit/events_20122026_100000.jsonl\n"
    assert (state["files_copied"], state["bytes"], state["runs"]) == (2, 200, ["20122026_100000"])


def test_remote_paths_are_quoted_and_validated():
    assert rs.remote_path("~/a b/c;rm") == "~/'a b/c;rm'"
    assert rs.remote_path("~") == "~"
    for bad in ("~/../etc", "../x", "a/../../b"):
        with pytest.raises(ValueError):
            rs.remote_path(bad)
    with pytest.raises(ValueError):
        rs.remote_config({"logs_dirs": ["~/a/../b"]})
    with pytest.raises(ValueError):
        rs.remote_config({"logs_dirs": []})


def test_files_the_remote_lists_outside_the_folder_are_dropped(monkeypatch, tmp_path):
    f = Fake(find=_cp("1000\n../../etc/passwd\n/etc/passwd\nok/train_20122026_100000.log\n"))
    monkeypatch.setattr(subprocess, "run", f)
    _sync(tmp_path)
    assert f.calls[1][1]["input"] == "ok/train_20122026_100000.log\n"


def test_the_state_file_has_the_agreed_shape_and_the_queue(fake, tmp_path):
    state = _sync(tmp_path)
    on_disk = json.loads((tmp_path / "jobs" / "remote" / "verode.json").read_text())
    assert on_disk == state
    assert {"name", "env", "last_try", "last_ok", "ok", "error", "files_copied", "bytes", "runs",
            "queue", "queue_at"} <= set(state)
    assert state["ok"] is True and state["last_ok"] is not None
    assert state["queue"] == [
        {"id": "4711", "name": "vit", "state": "RUNNING", "elapsed": "0:12:03", "where": "nodo01"},
        {"id": "4712", "name": "bert", "state": "PENDING", "elapsed": "0:00", "where": "Resources"}]
    assert isinstance(state["clock_offset_s"], int)
    assert not list((tmp_path / "jobs" / "remote").glob("*.tmp"))


def test_nothing_new_copies_nothing(monkeypatch, tmp_path):
    f = Fake(find=_cp("1000\n"))
    monkeypatch.setattr(subprocess, "run", f)
    state = _sync(tmp_path)
    assert state["ok"] and state["files_copied"] == 0
    assert all(c[0][0] != "rsync" for c in f.calls)


def test_no_connection_is_a_clean_failure_without_host_or_user(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", Fake(find=_cp("", 255)))
    state = _sync(tmp_path)
    assert state["ok"] is False and state["error_code"] == "no_connection"
    assert "master connection" in state["error"]
    raw = (tmp_path / "jobs" / "remote" / "verode.json").read_text()
    assert not any(s in raw for s in HOST_SECRETS)


def test_a_failure_keeps_the_last_good_sync_and_queue(fake, monkeypatch, tmp_path):
    good = _sync(tmp_path)
    monkeypatch.setattr(subprocess, "run", Fake(find=_cp("", 255)))
    bad = _sync(tmp_path)
    assert bad["ok"] is False and bad["last_ok"] == good["last_ok"] and bad["queue"] == good["queue"]


def test_timeout_and_missing_rsync_have_their_message(monkeypatch, tmp_path):
    def boom(exc):
        def run(cmd, **kw):
            raise exc
        return run
    monkeypatch.setattr(subprocess, "run", boom(subprocess.TimeoutExpired("ssh", 1)))
    assert _sync(tmp_path)["error_code"] == "timeout"
    monkeypatch.setattr(subprocess, "run", boom(FileNotFoundError("rsync")))
    assert _sync(tmp_path)["error_code"] == "no_rsync"


def test_rsync_failure_and_unreadable_queue(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", Fake(rsync=_cp("", 23)))
    assert _sync(tmp_path)["error_code"] == "rsync_failed"
    monkeypatch.setattr(subprocess, "run", Fake(queue=_cp("", 1)))
    state = _sync(tmp_path)
    assert state["ok"] is True and state["queue"] is None


def test_options_come_from_the_command_line_or_the_environment():
    o = rs.resolve_options(None, None, 6, {"PARAVIT_SYNC_HOST": "h", "PARAVIT_SYNC_SSH_OPTS":
                                           "-o ControlPath=/x"})
    assert (o.host, o.ssh_options, o.since_hours) == ("h", ["-o", "ControlPath=/x"], 6)
    o = rs.resolve_options("u@h", ["-o ControlPath=/y", "-v"], 24, {"PARAVIT_SYNC_SSH_OPTS": "-q"})
    assert o.ssh_options == ["-o", "ControlPath=/y", "-v"]
    with pytest.raises(ValueError, match="PARAVIT_SYNC_HOST"):
        rs.resolve_options(None, None, 24, {})
    for bad in ("-oProxyCommand=x", "a b", "h;ls"):
        with pytest.raises(ValueError):
            rs.resolve_options(bad, None, 24, {})


def test_repeating_stops_cleanly_on_ctrl_c(fake, tmp_path):
    lines, naps = [], []

    def sleep(s):
        naps.append(s)
        if len(naps) == 2:
            raise KeyboardInterrupt

    code = rs.run_sync("verode", "verode", CFG, OPTS, every=30, logs_dir=tmp_path / "logs",
                       jobs_dir=tmp_path / "jobs", echo=lines.append, sleep=sleep)
    assert code == 0 and naps == [30, 30] and len(lines) == 3


def test_a_single_run_exits_with_1_when_it_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", Fake(find=_cp("", 255)))
    assert rs.run_sync("verode", "verode", CFG, OPTS, logs_dir=tmp_path / "logs",
                       jobs_dir=tmp_path / "jobs", echo=lambda _: None) == 1


def test_the_versioned_profile_has_no_personal_data():
    from src.machine import load_profile
    p = load_profile("verode")
    cfg = rs.remote_config(p.remote)
    assert cfg.logs_dirs == ("~/paravit-bloques/logs/verode",) and "squeue" in cfg.queue_cmd
    assert remote_state.state_path("verode", Path("j")).name == "verode.json"
    with pytest.raises(ValueError):
        remote_state.state_path("../x", Path("j"))


def test_rsync_code_24_is_a_partial_success(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", Fake(rsync=_cp("120|vit/train_20122026_100000.log\n", 24)))
    state = _sync(tmp_path)
    assert state["ok"] is True and state["files_copied"] == 1


def test_an_oserror_or_odd_output_is_a_failed_state_and_not_a_dead_loop(monkeypatch, tmp_path):
    def boom(cmd, **kw):
        raise OSError("disk full")
    monkeypatch.setattr(subprocess, "run", boom)
    state = _sync(tmp_path)
    assert state["ok"] is False and state["error_code"] == "unexpected"
    assert (tmp_path / "jobs" / "remote" / "verode.json").is_file()


def test_the_output_is_decoded_leniently(fake, tmp_path):
    _sync(tmp_path)
    assert all(kw["errors"] == "replace" for _, kw in fake.calls)


FAKE_SSH = """#!/bin/sh
# ssh de mentira: descarta las opciones -o y el host y ejecuta el resto en local, con HOME falso.
while [ "$1" = "-o" ] || [ "$1" = "-l" ]; do shift 2; done
shift
cd "$FAKE_HOME" && HOME="$FAKE_HOME" exec sh -c "$*"
"""


@pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")
@pytest.mark.parametrize("folder", ["logs/verode", "logs con espacios/verode"])
def test_the_real_rsync_copies_from_a_tilde_path_and_from_one_with_spaces(tmp_path, monkeypatch, folder):
    home = tmp_path / "home"
    run = home / folder / "bigearthnet" / "ddp" / "vit"
    run.mkdir(parents=True)
    (run / "train_20122026_100000.log").write_text("hola\n")
    (run / "events_20122026_100000.jsonl").write_text("{}\n")
    (run / "weights.pt").write_text("no")
    fake = tmp_path / "fakessh"
    fake.write_text(FAKE_SSH)
    fake.chmod(0o755)
    monkeypatch.setenv("FAKE_HOME", str(home))
    monkeypatch.setattr(rs, "SSH", str(fake))
    cfg = rs.RemoteConfig((f"~/{folder}",), None)
    state = rs.sync_once("verode", "verode", cfg, rs.SyncOptions("alguien@clusterX", []),
                         logs_dir=tmp_path / "logs", jobs_dir=tmp_path / "jobs")
    assert state["ok"] is True, state
    got = sorted(p.name for p in (tmp_path / "logs" / "verode").rglob("*") if p.is_file())
    assert got == ["events_20122026_100000.jsonl", "train_20122026_100000.log"]
    assert state["runs"] == ["20122026_100000"]
