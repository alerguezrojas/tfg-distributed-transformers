"""Traer runs de otra máquina (src/run_import.py): qué se copia, dónde y qué no se toca nunca."""
from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src import run_import
from src.run_import import BadArchive, import_runs, wanted
from src.runs.run_registry import discover_runs

STAMP = "20122026_101500"
RUN = {f"train_{STAMP}.log": b"log", f"run_{STAMP}.json": b"{}", f"events_{STAMP}.jsonl": b'{"v":1}\n',
       f"epoch_metrics_{STAMP}.csv": b"epoch\n1\n", f"test_{STAMP}.csv": b"a\n",
       f"inspect_{STAMP}/epoch_001.npz": b"npz"}


def _zip(files: dict[str, bytes], date=(2026, 12, 20, 10, 15, 0)) -> io.BytesIO:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(zipfile.ZipInfo(name, date), data)
    buf.seek(0)
    return buf


def _under(prefix: str, files=None) -> dict[str, bytes]:
    return {prefix + k: v for k, v in (files or RUN).items()}


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("prefix", ["logs/kaggle/panda/ddp/vit/", "kaggle/panda/ddp/vit/",
                                    "salida/tfg/logs/kaggle/panda/ddp/vit/", "output/kaggle/panda/ddp/vit/"])
def test_a_run_goes_whole_to_its_folder(tmp_path, prefix):
    report = import_runs(_zip(_under(prefix)), tmp_path / "logs")
    assert _tree(tmp_path / "logs") == _under("kaggle/panda/ddp/vit/")
    assert report.runs == [f"kaggle/panda/ddp/vit/train_{STAMP}.log"] and report.files == len(RUN)
    (run,) = discover_runs(tmp_path)
    assert (run.env, run.dataset, run.mode, run.model) == ("kaggle", "panda", "ddp", "vit")


def test_a_loose_run_goes_where_its_manifest_says(tmp_path):
    files = {**RUN, f"run_{STAMP}.json": json.dumps(
        {"mode": "single", "model": "vit_tiny", "dataset": "medmnist_derma"}).encode()}
    report = import_runs(_zip(files), tmp_path)
    assert set(_tree(tmp_path)) == set(_under("imported/medmnist_derma/single/vit_tiny/"))
    assert report.unplaced == []


def test_a_loose_run_without_a_manifest_is_reported_and_not_guessed(tmp_path):
    report = import_runs(_zip({f"train_{STAMP}.log": b"log"}), tmp_path)
    assert _tree(tmp_path) == {} and report.unplaced == [f"train_{STAMP}.log"]


def test_nothing_is_overwritten(tmp_path):
    log = tmp_path / f"kaggle/ddp/vit/train_{STAMP}.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"mine")
    report = import_runs(_zip(_under("logs/kaggle/ddp/vit/")), tmp_path)
    # Nor is the rest of that run brought: it would mix the data of two.
    assert _tree(tmp_path) == {f"kaggle/ddp/vit/train_{STAMP}.log": b"mine"}
    assert sorted(report.different) == sorted(_under("kaggle/ddp/vit/"))
    assert report.runs == [] and report.runs_present == 1


def test_a_second_import_changes_nothing(tmp_path):
    files = _under("logs/kaggle/ddp/vit/")
    import_runs(_zip(files), tmp_path)
    before = _tree(tmp_path)
    report = import_runs(_zip(files), tmp_path)
    assert _tree(tmp_path) == before
    assert (report.files, report.repeated, report.different) == (0, len(RUN), [])


def test_events_that_are_here_compressed_are_not_brought_again(tmp_path):
    folder = tmp_path / "kaggle/ddp/vit"
    folder.mkdir(parents=True)
    (folder / f"events_{STAMP}.jsonl.gz").write_bytes(gzip.compress(RUN[f"events_{STAMP}.jsonl"]))
    report = import_runs(_zip(_under("logs/kaggle/ddp/vit/")), tmp_path)
    assert not (folder / f"events_{STAMP}.jsonl").exists()
    assert (report.repeated, report.different) == (1, [])


def test_events_that_are_here_only_in_part_are_named_and_not_called_repeated(tmp_path):
    folder = tmp_path / "kaggle/ddp/vit"
    folder.mkdir(parents=True)
    (folder / f"events_{STAMP}.jsonl").write_bytes(b"{")
    name = f"events_{STAMP}.jsonl.gz"
    report = import_runs(_zip({f"logs/kaggle/ddp/vit/{name}": gzip.compress(b'{"v":1}\n')}), tmp_path)
    assert (report.repeated, report.different) == (0, [f"kaggle/ddp/vit/{name}"])


def test_without_the_environment_the_dataset_is_not_taken_for_one(tmp_path):
    import_runs(_zip(_under("panda/ddp/vit/")), tmp_path)
    assert _tree(tmp_path) == _under("imported/panda/ddp/vit/")


def test_a_folder_above_called_like_a_mode_says_nothing(tmp_path):
    there = tmp_path / "single" / "out" / "kaggle" / "panda" / "ddp" / "vit"
    there.mkdir(parents=True)
    (there / f"train_{STAMP}.log").write_bytes(b"log")
    for given in (tmp_path / "single", there.parents[3], there.parents[2]):
        shutil.rmtree(tmp_path / "logs", ignore_errors=True)
        import_runs(given, tmp_path / "logs")
        assert list(_tree(tmp_path / "logs")) == [f"kaggle/panda/ddp/vit/train_{STAMP}.log"]


def test_a_run_that_is_here_in_another_folder_does_not_come_in_twice(tmp_path):
    here = tmp_path / "kaggle/panda/ddp/vit"
    here.mkdir(parents=True)
    (here / f"train_{STAMP}.log").write_bytes(b"log")
    files = {**RUN, f"run_{STAMP}.json": json.dumps({"mode": "ddp", "model": "vit", "dataset": "panda"}).encode()}
    report = import_runs(_zip(files), tmp_path)
    assert (report.runs, report.runs_present) == ([], 1)
    assert set(_tree(tmp_path)) == set(_under("kaggle/panda/ddp/vit/"))      # and what it lacked goes there


@pytest.mark.parametrize("how", ["damaged", "encrypted", "unknown version"])
def test_a_manifest_that_cannot_be_read_is_an_error_too(tmp_path, how):
    name = f"run_{STAMP}.json"
    data = bytearray(_zip({name: b'{"mode": "ddp"}'}).getvalue())
    central = data.index(b"PK\x01\x02")
    if how == "damaged":
        data[data.index(b'"mode"')] ^= 0xFF
    elif how == "encrypted":
        data[6] |= 1
        data[central + 8] |= 1
    else:
        data[central + 6] = 99
    with pytest.raises(BadArchive):
        import_runs(io.BytesIO(bytes(data)), tmp_path)


def test_the_dates_are_kept_so_an_old_run_does_not_look_alive(tmp_path):
    import_runs(_zip(_under("logs/kaggle/ddp/vit/"), date=(2020, 1, 2, 3, 4, 6)), tmp_path)
    log = tmp_path / f"kaggle/ddp/vit/train_{STAMP}.log"
    assert log.stat().st_mtime < 1_600_000_000


@pytest.mark.parametrize("name", [
    f"logs/../../fuera/ddp/vit/train_{STAMP}.log", f"/logs/../x/ddp/vit/train_{STAMP}.log",
    f"logs/.git/ddp/train_{STAMP}.log", "logs/kaggle/ddp/vit/run.sh", "logs/kaggle/ddp/vit/run_notes.json",
    f"logs/kaggle/ddp/vit/inspect_{STAMP}/x.html", "logs/run_notes.json", f"logs/run_notes.json/ddp/vit/train_{STAMP}.log", f"logs/train_{STAMP}.log",
])
def test_what_is_not_a_run_or_points_elsewhere_stays_out(tmp_path, name):
    logs = tmp_path / "a" / "logs"
    import_runs(_zip({name: b"x"}), logs)
    assert _tree(tmp_path) == {}


def test_a_link_inside_logs_that_leads_out_is_not_followed(tmp_path):
    out, logs = tmp_path / "out", tmp_path / "logs"
    out.mkdir(), logs.mkdir()
    (logs / "kaggle").symlink_to(out)
    with pytest.raises(BadArchive, match="link"):           # said, not passed over
        import_runs(_zip(_under("logs/kaggle/ddp/vit/")), logs)
    assert _tree(out) == {}


def test_from_a_folder_of_another_copy_of_the_project(tmp_path):
    there = tmp_path / "otra" / "logs" / "kaggle" / "ddp" / "vit"
    for name, data in RUN.items():
        (there / name).parent.mkdir(parents=True, exist_ok=True)
        (there / name).write_bytes(data)
    os.utime(there / f"train_{STAMP}.log", (1e9, 1e9))
    # The folder given may be any of them.
    import_runs(there, tmp_path / "logs")
    assert _tree(tmp_path / "logs") == _under("kaggle/ddp/vit/")
    assert (tmp_path / f"logs/kaggle/ddp/vit/train_{STAMP}.log").stat().st_mtime == 1e9
    # And importing logs/ into itself does nothing.
    assert import_runs(tmp_path / "logs", tmp_path / "logs").files == 0


def test_a_damaged_or_foreign_file_is_an_error_and_leaves_no_run(tmp_path):
    with pytest.raises(BadArchive):
        import_runs(io.BytesIO(b"not a zip"), tmp_path)
    data = bytearray(_zip(_under("logs/kaggle/ddp/vit/")).getvalue())
    data[data.index(b"log", data.index(f"train_{STAMP}.log".encode()) + 20)] ^= 0xFF     # the log's bytes
    with pytest.raises(BadArchive):
        import_runs(io.BytesIO(bytes(data)), tmp_path)
    assert not list(tmp_path.rglob("train_*")) and not list(tmp_path.rglob(".import_*"))


def test_a_zip_that_does_not_fit_is_refused_before_writing(tmp_path, monkeypatch):
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(run_import.shutil, "disk_usage", lambda _: usage._replace(free=run_import._FREE_MARGIN))
    with pytest.raises(BadArchive):
        import_runs(_zip(_under("logs/kaggle/ddp/vit/")), tmp_path)
    assert _tree(tmp_path) == {}


def test_every_file_the_repository_keeps_of_a_run_is_brought():
    """The names of the real logs/: a new kind of file must be added to the list."""
    root = Path(__file__).resolve().parents[2] / "logs"
    names = [p for p in root.rglob("*") if p.is_file() and run_import.re.search(run_import._STAMP, p.name)]
    assert names and [p.name for p in names if not wanted(p.parts)] == []


def test_it_does_not_import_torch():
    code = "import sys, src.run_import; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2]).returncode == 0
