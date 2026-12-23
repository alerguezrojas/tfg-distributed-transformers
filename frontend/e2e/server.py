"""The web on a throwaway copy of the repository's logs/, for the browser tests (``pnpm test:e2e``).

Only the files under git are copied, so the numbers are the same on every machine, plus a synthetic run with
monitor and radiograph files (which are not in git) and the two checkpoints that a test deletes. The tests
write: never point this at the real ``logs/``.

    python frontend/e2e/server.py PORT
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
WITH_CHECKPOINTS = "local/panda/single/vit_small_patch16_224/21112026_110930"
OLD = 1_790_000_000         # of every file: a run that wrote less than an hour ago keeps its checkpoints


def build(root: Path) -> None:
    listed = subprocess.run(["git", "ls-files", "-z", "logs", "configs"], cwd=REPO, check=True, capture_output=True, text=True)
    for name in filter(None, listed.stdout.split("\0")):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / name, target)
        os.utime(target, (OLD, OLD))
    from tests.fixtures.make_xray_run import make_xray_run
    make_xray_run(root)
    folder = root / "checkpoints" / WITH_CHECKPOINTS
    folder.mkdir(parents=True)
    for name in ("best.pt", "last.pt"):
        (folder / name).write_bytes(b"\1" * 300_000)
        os.utime(folder / name, (OLD, OLD))


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="paravit-e2e-") as tmp:
        os.environ["XDG_CACHE_HOME"] = str(Path(tmp, "cache"))      # nor the index of the runs of this machine
        root = Path(tmp, "project")
        build(root)
        from src.api.app import create_app, serve
        from src.api.index_store import IndexStore
        # The index first: what is tested is the pages, not how long a slow machine takes to read all the runs.
        create_app(root, index=IndexStore(root)).state.store.warm().join()
        serve(int(sys.argv[1]), root=root)


if __name__ == "__main__":
    main()
