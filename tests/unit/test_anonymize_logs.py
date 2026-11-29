"""scripts/anonymize_logs.py: reescribe run_*.json y events_*.jsonl sin datos personales."""
import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "anonymize_logs", Path(__file__).resolve().parents[2] / "scripts" / "anonymize_logs.py")
anonymize_logs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(anonymize_logs)

_RUN = {"v": 1, "type": "run_manifest", "run_id": "r",
        "config": {"data": {"root": "/home/ana/datasets/panda"}, "output": {"env": "verode"}},
        "env": {"host": "verode21", "python": "3.12"}, "command": "t.py --config /home/ana/c.yaml"}


def _setup(tmp_path):
    d = tmp_path / "logs" / "verode" / "panda" / "single" / "m"
    d.mkdir(parents=True)
    (d / "run_r.json").write_text(json.dumps(_RUN, indent=2) + "\n")
    ev = {"v": 1, "type": "run_start", **{k: _RUN[k] for k in ("config", "env")}}
    (d / "events_r.jsonl").write_text(json.dumps(ev) + "\n" + '{"type": "epoch", "n": 1}\n')
    return tmp_path / "logs", d


def test_dry_run_changes_nothing(tmp_path, capsys):
    logs, d = _setup(tmp_path)
    before = (d / "run_r.json").read_text()
    anonymize_logs.main(["--logs", str(logs), "--dry-run", "--home", "/home/ana"])
    assert (d / "run_r.json").read_text() == before
    assert "2 fichero(s) por cambiar" in capsys.readouterr().out


def test_rewrites_both_files_and_is_idempotent(tmp_path, capsys):
    logs, d = _setup(tmp_path)
    args = ["--logs", str(logs), "--home", "/home/ana", "--root", "panda=/home/ana/datasets/panda"]
    anonymize_logs.main(args)
    run = json.loads((d / "run_r.json").read_text())
    assert run["config"]["data"]["root"] == "<data_root:panda>"
    assert run["env"]["host"] == "verode" and run["command"] == "t.py --config <abs>/c.yaml"
    lines = (d / "events_r.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["env"]["host"] == "verode"
    assert lines[1] == '{"type": "epoch", "n": 1}'          # the rest of the stream is untouched
    snapshot = {p.name: p.read_text() for p in d.iterdir()}
    capsys.readouterr()
    anonymize_logs.main(args)
    assert "0 fichero(s) cambiados" in capsys.readouterr().out
    assert {p.name: p.read_text() for p in d.iterdir()} == snapshot
