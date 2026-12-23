"""Cola de trabajos (src/jobs/job_queue.py) y su trabajador (queue_worker.py).

Sin procesos reales: ``runner.launch`` y ``runner.status`` son falsos y el sondeo no espera.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.jobs import hardware, job_queue as q, preflight, queue_worker as w, runner
from src.jobs.preflight import Check
from src.jobs.spec import JobSpec

CONFIG = "configs/train.yaml"


def spec(**kw):
    return JobSpec(config=CONFIG, model="vit_tiny_patch16_224", epochs=1, **kw)


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "_check_dataset", lambda s: Check("dataset", True, "ok"))
    return tmp_path


def ids(jobs_dir):
    return [e["id"] for e in q.pending(jobs_dir)]


class Fake:
    """``launch``/``status`` falsos: cada job dura ``rounds`` sondeos."""

    def __init__(self, jobs_dir, rounds=1, fail=()):
        self.jobs_dir, self.rounds, self.fail = jobs_dir, rounds, set(fail)
        self.launched, self.polls, self.calls = [], {}, 0

    def launch(self, s, jobs_dir=None):
        self.calls += 1
        n = self.calls
        if n in self.fail:
            raise OSError("no se pudo arrancar")
        job_id = f"06122026_10{n:02d}00_ab{n:02d}"
        self.launched.append((job_id, s))
        self.polls[job_id] = self.rounds
        return runner.JobRecord(id=job_id, command=[], pid=0, pgid=0, gpus=[], started=time.time(),
                                user="u", git=None, spec=s.to_dict())

    def status(self, job_id, jobs_dir=None):
        self.polls[job_id] -= 1
        return runner.RUNNING if self.polls[job_id] >= 0 else runner.FINISHED

    def run(self, **kw):
        return w.run(self.jobs_dir, poll_s=0, sleep=lambda s: None, launch=self.launch,
                     status=self.status, gpus=lambda: [], **kw)


# ── Entries ───────────────────────────────────────────────────────────────────────────────

def test_enqueue_keeps_order_and_stores_spec_user_and_time(jobs):
    a = q.enqueue(spec(seed=1), jobs)
    b = q.enqueue(spec(seed=2), jobs)
    assert ids(jobs) == [a["id"], b["id"]]
    first = q.pending(jobs)[0]
    assert first["spec"]["seed"] == 1 and first["user"] and first["queued"] > 0
    assert (jobs / "queue" / a_name(jobs, a)).is_file()


def a_name(jobs, entry):
    return next(e["file"] for e in q.pending(jobs) if e["id"] == entry["id"])


def test_enqueue_rejects_an_invalid_spec_and_writes_nothing(jobs):
    with pytest.raises(ValueError, match="config"):
        q.enqueue(JobSpec(config="configs/no_existe.yaml"), jobs)
    assert q.pending(jobs) == []


def test_move_swaps_with_the_neighbour_and_stops_at_the_ends(jobs):
    a, b, c = (q.enqueue(spec(seed=i), jobs)["id"] for i in range(3))
    assert q.move(c, "up", jobs) and ids(jobs) == [a, c, b]
    assert q.move(a, "down", jobs) and ids(jobs) == [c, a, b]
    assert not q.move(c, "up", jobs) and not q.move(b, "down", jobs)
    assert not q.move("0" * 8, "up", jobs)
    assert [e["spec"]["seed"] for e in q.pending(jobs)] == [2, 0, 1]
    with pytest.raises(ValueError):
        q.move(a, "sideways", jobs)


def test_remove_deletes_only_a_pending_entry(jobs):
    a, b = (q.enqueue(spec(seed=i), jobs)["id"] for i in range(2))
    assert q.remove(a, jobs) and ids(jobs) == [b]
    assert not q.remove(a, jobs) and not q.remove("../../x", jobs)


def test_pause_and_resume_use_a_file(jobs):
    assert not q.is_paused(jobs)
    q.pause(jobs)
    assert (jobs / "queue" / "paused").exists() and q.is_paused(jobs)
    q.resume(jobs)
    assert not q.is_paused(jobs)


def test_list_jobs_ignores_the_queue_folder(jobs):
    q.enqueue(spec(), jobs)
    q.pause(jobs)
    assert runner.list_jobs(jobs) == []


def test_history_is_trimmed_and_latest_first(jobs, monkeypatch):
    monkeypatch.setattr(q, "HISTORY_KEPT", 3)
    for i in range(5):
        q.enqueue(spec(seed=i), jobs)
        q.finish(q.claim_next(jobs), job_id=f"job{i}", jobs_dir=jobs)
    assert [e["job_id"] for e in q.history(jobs, 10)] == ["job4", "job3", "job2"]


# ── Worker ────────────────────────────────────────────────────────────────────────────────

def test_worker_launches_in_order_one_after_another_and_exits_when_empty(jobs):
    for i in range(3):
        q.enqueue(spec(seed=i), jobs)
    fake = Fake(jobs, rounds=2)
    assert fake.run() == 3
    assert [s.seed for _, s in fake.launched] == [0, 1, 2]
    assert q.pending(jobs) == []
    done = q.history(jobs)
    assert [e["state"] for e in done] == [q.LAUNCHED] * 3
    assert [e["job_id"] for e in done] == [j for j, _ in reversed(fake.launched)]
    assert all(v < 0 for v in fake.polls.values())              # it waited for each to end


def test_the_run_of_a_job_is_saved_when_it_ends_even_if_nobody_looks(jobs, monkeypatch):
    fake, attached = Fake(jobs), []

    def attach(job_id, jobs_dir):
        attached.append(job_id)
        if len(attached) == 1:
            raise OSError("full disk")

    monkeypatch.setattr(runner, "attach_run", attach)
    q.enqueue(spec(), jobs)
    q.enqueue(spec(), jobs)
    assert fake.run() == 2                              # a failure does not stop the queue
    assert attached == [j for j, _ in fake.launched]


def test_worker_waits_while_another_job_runs(jobs, monkeypatch):
    q.enqueue(spec(), jobs)
    busy = iter([True, True, False])
    monkeypatch.setattr(w, "busy", lambda d: next(busy, False))
    slept = []
    fake = Fake(jobs)
    n = w.run(jobs, poll_s=5, sleep=slept.append, launch=fake.launch, status=fake.status, gpus=lambda: [])
    assert n == 1 and slept[:2] == [5, 5]


def test_busy_sees_running_jobs_of_any_origin(jobs, monkeypatch):
    assert not w.busy(jobs)
    monkeypatch.setattr(runner, "list_jobs", lambda d=None: [{"status": runner.RUNNING, "state": "started",
                                                               "started": time.time()}])
    assert w.busy(jobs)


def test_a_failing_job_does_not_stop_the_queue(jobs):
    for i in range(3):
        q.enqueue(spec(seed=i), jobs)
    fake = Fake(jobs, fail={2})
    assert fake.run() == 2
    states = [(e["spec"]["seed"], e["state"]) for e in reversed(q.history(jobs))]
    assert states == [(0, q.LAUNCHED), (1, q.DISCARDED), (2, q.LAUNCHED)]
    assert "no se pudo arrancar" in q.history(jobs)[1]["reason"]


def test_worker_revalidates_and_discards_with_the_reason(jobs, monkeypatch):
    q.enqueue(spec(seed=1), jobs)
    q.enqueue(spec(seed=2), jobs)
    entry = q.pending(jobs)[0]
    path = jobs / "queue" / entry["file"]
    data = json.loads(path.read_text())
    data["spec"]["config"] = "configs/ya_no_existe.yaml"        # the config vanished while it waited
    path.write_text(json.dumps(data))
    fake = Fake(jobs)
    assert fake.run() == 1
    bad, good = reversed(q.history(jobs))
    assert bad["state"] == q.DISCARDED and "configs/ya_no_existe.yaml" in bad["reason"]
    assert good["state"] == q.LAUNCHED


def test_worker_discards_when_the_preflight_fails(jobs, monkeypatch):
    q.enqueue(spec(seed=1), jobs)
    q.enqueue(spec(seed=2), jobs)
    answers = iter([[Check("dataset", False, "data.root not found: /x")], []])
    monkeypatch.setattr(preflight, "preflight", lambda s, g, d=None: next(answers))
    fake = Fake(jobs)
    assert fake.run() == 1
    bad, good = reversed(q.history(jobs))
    assert bad["state"] == q.DISCARDED and "data.root not found" in bad["reason"]
    assert good["state"] == q.LAUNCHED


def _answers(monkeypatch, *rounds):
    it = iter(rounds)
    monkeypatch.setattr(preflight, "preflight", lambda s, g, d=None: next(it, []))


@pytest.mark.parametrize("check", [Check("gpus free", False, "in use: 0 (9000 MB)"),
                                   Check(preflight.CLASH, False, "already running on them: x")])
def test_a_busy_gpu_or_a_job_that_slipped_in_means_wait_not_discard(jobs, monkeypatch, check):
    q.enqueue(spec(seed=1), jobs)
    _answers(monkeypatch, [check], [check], [])
    slept = []
    fake = Fake(jobs)
    n = w.run(jobs, poll_s=5, sleep=slept.append, launch=fake.launch, status=fake.status, gpus=lambda: [])
    assert n == 1 and slept[:2] == [5, 5]
    assert [e["state"] for e in q.history(jobs)] == [q.LAUNCHED]


def test_an_empty_nvidia_smi_answer_waits_and_only_gives_up_after_many_polls(jobs, monkeypatch):
    q.enqueue(spec(seed=1, gpus=(0,)), jobs)
    one = hardware.GpuInfo(0, "Tesla T4", 15360, 100, 0, (), "GPU-0")
    lists = iter([[], one])
    fake = Fake(jobs)
    slept = []
    n = w.run(jobs, poll_s=5, sleep=slept.append, launch=fake.launch, status=fake.status,
              gpus=lambda: [] if (x := next(lists)) == [] else [x])
    assert n == 1 and slept == [5, 5][:len(slept)] and q.history(jobs)[0]["state"] == q.LAUNCHED
    monkeypatch.setattr(w, "BLIND_POLLS", 3)                    # a machine that never shows a GPU
    q.enqueue(spec(seed=3, gpus=(0,)), jobs)
    assert Fake(jobs).run() == 0
    last = q.history(jobs)[0]
    assert last["state"] == q.DISCARDED and "nvidia-smi" in last["reason"]


def test_a_hand_edited_entry_is_discarded_and_the_queue_goes_on(jobs):
    for i in range(3):
        q.enqueue(spec(seed=i), jobs)
    first, second = q.pending(jobs)[:2]
    for entry, patch in ((first, {"spec": {"model": 123, "config": CONFIG}}), (second, {"spec": {"epochs": "x"}})):
        path = jobs / "queue" / entry["file"]
        data = json.loads(path.read_text())
        data.update(patch)
        path.write_text(json.dumps(data))
    fake = Fake(jobs)
    assert fake.run() == 1
    states = [e["state"] for e in reversed(q.history(jobs))]
    assert states == [q.DISCARDED, q.DISCARDED, q.LAUNCHED]


def test_a_failing_launch_with_any_exception_is_discarded(jobs):
    q.enqueue(spec(), jobs)
    q.enqueue(spec(seed=2), jobs)

    fake = Fake(jobs)

    def boom(s, jobs_dir=None):
        if s.seed is None:
            raise AttributeError("'list' object has no attribute 'get'")
        return fake.launch(s, jobs_dir)

    n = w.run(jobs, poll_s=0, sleep=lambda s: None, launch=boom, status=fake.status, gpus=lambda: [])
    assert n == 1 and "has no attribute" in q.history(jobs)[1]["reason"]


def test_damaged_entries_are_left_out_of_every_reader(jobs):
    good = q.enqueue(spec(seed=1), jobs)
    for i, bad in enumerate(({"id": "aaaaaaa1", "spec": ["x"], "queued": 1},
                             {"id": "aaaaaaa2", "spec": {}, "queued": "yesterday"},
                             {"id": "aaaaaaa3", "spec": {}, "queued": True},
                             {"id": "aaaaaaa4", "queued": 1})):
        (jobs / "queue" / f"{999999999999990 + i}_{bad['id']}.json").write_text(json.dumps(bad))
    assert ids(jobs) == [good["id"]]
    assert q.history(jobs) == []


def test_claim_next_only_takes_the_entry_that_was_looked_at(jobs):
    a, b = (q.enqueue(spec(seed=i), jobs)["id"] for i in range(2))
    assert q.claim_next(jobs, expect=b) is None and ids(jobs) == [a, b]
    assert q.claim_next(jobs, expect=a)["id"] == a


def test_a_worker_that_starts_while_another_leaves_waits_for_the_lock(jobs):
    """Race: the lock is taken when the new worker starts and freed a moment later."""
    q.enqueue(spec(), jobs)
    held = q.acquire_worker_lock(jobs)
    tries = []

    def sleep(s):
        tries.append(s)
        if len(tries) == 3:
            held.close()

    fake = Fake(jobs)
    assert w.run(jobs, poll_s=0, sleep=sleep, launch=fake.launch, status=fake.status, gpus=lambda: []) == 1
    assert len(tries) >= 3 and q.pending(jobs) == []


def test_a_worker_gives_up_when_the_lock_never_comes_free(jobs):
    q.enqueue(spec(), jobs)
    held = q.acquire_worker_lock(jobs)
    slept = []
    assert w.run(jobs, sleep=slept.append) == 0 and len(q.pending(jobs)) == 1
    assert sum(slept) >= w.LOCK_WAIT_S - 0.2
    held.close()


def test_an_entry_added_while_the_worker_leaves_is_picked_up(jobs, monkeypatch):
    """Race: the queue looked empty, then something was added before the lock was released."""
    real, calls = q.pending, []

    def pending(jobs_dir=None):
        calls.append(1)
        out = real(jobs_dir)
        if len(calls) == 1:
            q.enqueue(spec(seed=5), jobs_dir)               # arrives right after the look
        return out

    monkeypatch.setattr(q, "pending", pending)
    fake = Fake(jobs)
    assert fake.run() == 1
    assert [s.seed for _, s in fake.launched] == [5] and real(jobs) == []


def test_without_fcntl_the_queue_is_off_with_a_clear_message(jobs, monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", None)             # import fcntl -> ImportError
    assert not q.queue_available() and not q.worker_alive(jobs)
    assert not q.ensure_worker(jobs, spawn=lambda *a, **k: pytest.fail("no worker without fcntl"))
    with pytest.raises(q.QueueUnavailable, match="fcntl"):
        q.enqueue(spec(), jobs)
    assert q.pending(jobs) == [] and q.history(jobs) == []      # reading still works
    assert w.main(["--jobs-dir", str(jobs)]) == 1


def test_without_proc_a_recent_unknown_job_counts_as_running(jobs, monkeypatch):
    now = time.time()
    rows = [{"status": runner.UNKNOWN, "state": "started", "started": now - 60}]
    monkeypatch.setattr(runner, "list_jobs", lambda d=None: rows)
    monkeypatch.setattr(runner, "_PROC", jobs / "no-proc")
    assert w.busy(jobs)
    rows[0]["started"] = now - w.UNKNOWN_BUSY_S - 10
    assert not w.busy(jobs)
    monkeypatch.setattr(runner, "_PROC", Path("/proc"))
    rows[0]["started"] = now - 60
    assert not w.busy(jobs) or not Path("/proc").exists()       # with /proc, unknown = gone


def test_a_paused_queue_launches_nothing(jobs):
    q.enqueue(spec(), jobs)
    q.pause(jobs)
    fake = Fake(jobs)
    assert fake.run() == 0 and fake.launched == [] and len(q.pending(jobs)) == 1


def test_pausing_while_a_job_runs_lets_it_finish_and_stops_there(jobs):
    q.enqueue(spec(seed=1), jobs)
    q.enqueue(spec(seed=2), jobs)
    fake = Fake(jobs, rounds=3)
    real = fake.status
    fake.status = lambda j, d=None: (q.pause(jobs), real(j, d))[1]
    assert fake.run() == 1 and len(q.pending(jobs)) == 1


def test_only_one_worker_holds_the_lock(jobs):
    q.enqueue(spec(), jobs)
    lock = q.acquire_worker_lock(jobs)
    assert lock is not None and q.worker_alive(jobs)
    assert q.acquire_worker_lock(jobs) is None
    assert Fake(jobs).run() == 0                                # a second worker leaves at once
    assert len(q.pending(jobs)) == 1
    lock.close()                                                # a dead worker frees the lock
    assert not q.worker_alive(jobs)
    assert Fake(jobs).run() == 1


def test_entry_left_launching_by_a_dead_worker_is_interrupted_not_retried(jobs):
    q.enqueue(spec(seed=1), jobs)
    q.claim_next(jobs)                                          # the worker died right after this
    fake = Fake(jobs)
    assert fake.run() == 0 and fake.launched == []
    (only,) = q.history(jobs)
    assert only["state"] == q.INTERRUPTED and only["reason"]


def test_worker_state_and_ensure_worker(jobs):
    assert q.worker_state(jobs) == q.STOPPED
    spawned = []
    assert q.ensure_worker(jobs, spawn=lambda *a, **k: spawned.append((a, k)))
    argv = spawned[0][0][0]
    assert argv[1:3] == ["-m", "src.jobs.queue_worker"] and spawned[0][1]["start_new_session"]
    lock = q.acquire_worker_lock(jobs)
    assert q.worker_state(jobs) == q.RUNNING
    assert not q.ensure_worker(jobs, spawn=lambda *a, **k: pytest.fail("a worker is alive"))
    lock.close()
    q.pause(jobs)
    assert q.worker_state(jobs) == q.PAUSED
    assert not q.ensure_worker(jobs, spawn=lambda *a, **k: pytest.fail("paused"))


def test_worker_process_exits_at_once_on_an_empty_queue(jobs):
    """The real entry point, with nothing to launch: it ends and writes nothing else."""
    out = subprocess.run([sys.executable, "-m", "src.jobs.queue_worker", "--jobs-dir", str(jobs)],
                         cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "0 job(s) launched" in out.stdout
    assert not q.worker_alive(jobs)
