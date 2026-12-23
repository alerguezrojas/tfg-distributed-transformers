"""Barridos (src/jobs/sweeps.py): valores, reparto en la cola y lo que queda escrito de cada uno."""
import pytest

from src.jobs import job_queue as q, runner, sweeps
from src.jobs.spec import OVERRIDE_KEYS
from tests.unit.test_job_queue import Fake, jobs, spec  # noqa: F401  (jobs is a fixture)

LR = "training.lr"


def sweep(jobs_dir, key=LR, texts=("1e-4", "0.0003", "0.001"), **kw):
    values = sweeps.parse_values(key, texts)
    return sweeps.add(key, values, [sweeps.vary(spec(**kw), key, v) for v in values], jobs_dir)


@pytest.mark.parametrize("key,text,value", [
    (LR, "1e-4", "0.0001"), (LR, " 0.00010 ", "0.0001"), (LR, "1", "1"), (LR, "10", "10"),
    ("training.max_hours", "2.50", "2.5"), ("seed", "007", "7"), ("batch_size", "32", "32"),
    ("training.grad_checkpointing", "True", "true"), ("precision", "amp", "amp"),
    ("model", "vit_tiny_patch16_224", "vit_tiny_patch16_224")])
def test_a_value_is_read_one_way(key, text, value):
    assert sweeps.parse_value(key, text) == value


@pytest.mark.parametrize("key,text,code", [
    (LR, "abc", "number"), (LR, "nan", "number"), (LR, "-0.1", "number"), (LR, "0", "number"), (LR, "1e999999", "number"),
    ("seed", "1.5", "whole"), ("seed", "-1", "whole"), ("training.grad_checkpointing", "1", "switch"),
    ("precision", "int8", "precision"), ("training.ema_decay", "1", "decay"), ("training.ema_decay", "0", "number"),
    ("training.grad_accum_steps", "0", "one"), ("training.max_hours", "0", "number"), ("data.image_size", "384", "key"), ("data.root", "/etc", "key"), ("strategy", "ddp", "key")])
def test_a_bad_value_says_why(key, text, code):
    with pytest.raises(sweeps.BadSweep) as err:
        sweeps.parse_value(key, text)
    assert err.value.code == code and str(err.value)


def test_values_need_to_be_several_and_different():
    for texts, code in ((["0.1"], "count"), ([str(i) for i in range(1, 14)], "count"), (["1e-4", "0.0001"], "repeated")):
        with pytest.raises(sweeps.BadSweep) as err:
            sweeps.parse_values(LR, texts)
        assert err.value.code == code
    assert sweeps.parse_option("seed=1, 2,,3") == ("seed", ["1", "2", "3"])
    with pytest.raises(ValueError, match="key=value"):
        sweeps.parse_option("seed")


def test_only_that_setting_changes():
    base = spec(overrides=(f"{LR}=0.5", "training.ema_decay=0.99"))
    one = sweeps.vary(base, LR, "0.0001")
    assert set(one.overrides) == {"training.ema_decay=0.99", f"{LR}=0.0001"}
    assert sweeps.vary(base, "seed", "7").seed == 7 and sweeps.vary(base, "seed", "7").overrides == base.overrides
    # Everything Launch lets change can be varied, but for the size: the image and the network go together.
    assert set(OVERRIDE_KEYS) - set(sweeps.SWEEP_KEYS) == {"data.image_size", "model.img_size"}


def test_they_go_together_in_order_after_what_was_waiting(jobs):  # noqa: F811
    before = q.enqueue(spec(), jobs)
    added = sweep(jobs)
    waiting = q.pending(jobs)
    assert [e["id"] for e in waiting] == [before["id"], *(e["id"] for e in added["entries"])]
    assert [e["spec"]["overrides"] for e in waiting[1:]] == [[f"{LR}=0.0001"], [f"{LR}=0.0003"], [f"{LR}=0.001"]]
    [found] = sweeps.recent(jobs)
    assert (found.id, found.key) == (added["id"], LR)
    assert [(i.value, i.state) for i in found.items] == [("0.0001", "waiting"), ("0.0003", "waiting"), ("0.001", "waiting")]


def test_nothing_is_queued_when_one_is_not_valid(jobs):  # noqa: F811
    with pytest.raises(ValueError, match="batch_size=99999"):
        sweep(jobs, "batch_size", ["8", "99999"])
    assert q.pending(jobs) == [] and sweeps.recent(jobs) == []


def test_a_setting_that_the_strategy_ignores_is_refused(jobs):  # noqa: F811
    """``fp32`` is the default and the heterogeneous loop ignores it: both would be the same training."""
    with pytest.raises(ValueError, match="ignores it"):
        sweep(jobs, "precision", ["fp32", "amp"], strategy="heterogeneous")
    assert q.pending(jobs) == []


def test_what_became_of_each_value_outlives_the_history(jobs, monkeypatch):  # noqa: F811
    added = sweep(jobs)
    fake = Fake(jobs, fail=(2,))
    fake.run()
    monkeypatch.setattr(runner, "status", lambda job_id, jobs_dir=None: "finished")
    monkeypatch.setattr(q, "HISTORY_KEPT", 0)
    for path in (q.queue_dir(jobs) / q.DONE_DIR).iterdir():
        path.unlink()
    [found] = sweeps.recent(jobs)
    assert found.id == added["id"]
    assert [i.state for i in found.items] == ["finished", "discarded", "finished"]
    assert found.items[0].job_id == fake.launched[0][0] and "no se pudo arrancar" in found.items[1].reason


def test_one_left_half_way_is_interrupted(jobs):  # noqa: F811
    sweep(jobs)
    q.claim_next(jobs)                                       # the worker dies here
    assert sweeps.recent(jobs)[0].items[0].state == "launching"
    q.mark_interrupted(jobs)
    assert [i.state for i in sweeps.recent(jobs)[0].items] == ["interrupted", "waiting", "waiting"]


def test_cancel_takes_out_only_what_has_not_started(jobs):  # noqa: F811
    added, other = sweep(jobs), q.enqueue(spec(), jobs)
    entry = q.claim_next(jobs)
    q.finish(entry, job_id="06122026_100000_ab12", jobs_dir=jobs)
    assert sweeps.cancel(added["id"], jobs) == 2
    assert [e["id"] for e in q.pending(jobs)] == [other["id"]]
    assert [i.state for i in sweeps.recent(jobs)[0].items][1:] == ["removed", "removed"]
    assert sweeps.cancel(added["id"], jobs) == 0
    assert sweeps.cancel("20200101_000000_abcd", jobs) is None and sweeps.cancel("../../etc", jobs) is None


def test_a_full_disk_half_way_queues_nothing(jobs, monkeypatch):  # noqa: F811
    write, calls = q._write, []

    def full(path, data):
        calls.append(path)
        if len(calls) == 3:
            path.with_name(path.name + ".tmp").write_text("{", encoding="utf-8")
            raise OSError(28, "No space left on device")
        write(path, data)

    monkeypatch.setattr(q, "_write", full)
    with pytest.raises(OSError):
        sweep(jobs)
    assert q.pending(jobs) == [] and sweeps.recent(jobs) == []
    assert not list(jobs.rglob("*.tmp")) and not list(q.sweeps_dir(jobs).iterdir())


def test_a_job_that_the_file_does_not_have_is_taken_from_the_history(jobs, monkeypatch):  # noqa: F811
    sweep(jobs)
    entry = q.claim_next(jobs)
    write = q._write

    def full(path, data):
        if path.parent == q.sweeps_dir(jobs):
            raise OSError(28, "No space left on device")
        write(path, data)

    monkeypatch.setattr(q, "_write", full)
    q.finish(entry, job_id="06122026_100000_ab12", jobs_dir=jobs)           # and the worker goes on
    item = sweeps.recent(jobs)[0].items[0]
    assert item.job_id == "06122026_100000_ab12" and item.state != "launched"


def test_a_damaged_file_is_left_out(jobs):  # noqa: F811
    added = sweep(jobs)
    (q.sweeps_dir(jobs) / "20990101_000000_abcd.json").write_text("{", encoding="utf-8")
    (q.sweeps_dir(jobs) / "20990101_000001_abcd.json").write_text('{"id": "x"}', encoding="utf-8")
    assert [s.id for s in sweeps.recent(jobs)] == [added["id"]]
