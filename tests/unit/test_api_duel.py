"""``GET /api/compare/duel``: two of the compared runs on the images that the monitor follows in both."""
import base64
import shutil

import numpy as np
import pytest

from src.analysis.dynamics import sample_correct
from src.analysis.io import load_epoch, load_monitor_set
from src.analysis.relief import shortfall
from tests.unit.test_api_monitor_views import M, STAMP, make_client  # noqa: F401

OTHER, THIRD = "04122026_100000", "05122026_100000"
ES = {"X-Paravit-Lang": "es"}


def _url(*runs, **more):
    return "/api/compare/duel?runs=" + ",".join(runs) + "".join(f"&{k}={v}" for k, v in more.items())


def _change(path, **arrays):
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    np.savez(path, **{**data, **arrays})


def _twin(client, stamp, seed):
    """Another run on the same images, with other answers."""
    folder = client.inspect_dir.parent
    for kind, ext in (("train", "log"), ("events", "jsonl")):
        text = (folder / f"{kind}_{STAMP}.{ext}").read_text(encoding="utf-8")
        (folder / f"{kind}_{stamp}.{ext}").write_text(text.replace(STAMP, stamp), encoding="utf-8")
    d = folder / f"inspect_{stamp}"
    shutil.copytree(client.inspect_dir, d)
    rng = np.random.default_rng(seed)
    for path in d.glob("epoch_*.npz"):
        with np.load(path) as z:
            shape = z["probs"].shape
        _change(path, probs=rng.random(shape).astype(np.float16))
    return d


@pytest.fixture
def pair(make_client):  # noqa: F811
    def _make(task="multiclass", **kw):
        c = make_client(task=task, **kw)
        c.twin = _twin(c, OTHER, 7)
        return c
    return _make


@pytest.mark.parametrize("task", ["multiclass", "binary", "multilabel"])
def test_both_answer_the_same_images(pair, task):
    c = pair(task)
    j = c.get(_url(STAMP, OTHER)).json()
    assert j["available"] and j["runs"] == [{"id": STAMP, "epoch": 5}, {"id": OTHER, "epoch": 5}]      # the best epoch
    y = load_monitor_set(c.inspect_dir).targets
    a, b = (load_epoch(d, 5).probs for d in (c.inspect_dir, c.twin))
    right = [sample_correct(p, y, task, 0.5) for p in (a, b)]
    assert [s["right"] for s in j["sides"]] == [pytest.approx(r.mean(), abs=1e-4) for r in right]
    assert [s["correct"] for s in j["sides"]] == [r.tolist() for r in right]
    assert j["who"] == [0 if p and q else 1 if p else 2 if q else 3 for p, q in zip(*right)]
    lead = np.frombuffer(base64.b64decode(j["lead"]["data"]), "<f2")
    np.testing.assert_allclose(lead, shortfall(b, y, task) - shortfall(a, y, task), atol=1e-3)
    for side, sign in zip(j["ahead"], (1, -1)):
        assert all(sign * lead[i] >= 0.249 for i in side) and side == sorted(side, key=lambda i: -abs(lead[i]))
    assert [s["drawn"] for s in j["sides"]] == [3, 3] and all(s["floor"]["shape"] == [M, 2] for s in j["sides"])


def test_the_classes_add_up_to_what_each_one_gets_right(pair):
    j = pair().get(_url(STAMP, OTHER)).json()
    assert sum(k["images"] for k in j["classes"]) == M
    for i in (0, 1):
        assert sum(k["images"] * k["right"][i] for k in j["classes"]) == pytest.approx(M * j["sides"][i]["right"], abs=0.02)


def test_with_several_labels_a_class_counts_where_it_is_said(pair):
    c = pair("multilabel")
    j = c.get(_url(STAMP, OTHER)).json()
    y, p = load_monitor_set(c.inspect_dir).targets > 0, load_epoch(c.inspect_dir, 5).probs > 0.5
    assert {k["group"]: k["right"][0] for k in j["classes"]} == {g: pytest.approx(p[y[:, g], g].mean(), abs=1e-4) for g in range(y.shape[1]) if y[:, g].any()}


def test_the_two_can_be_chosen_among_the_ones_that_share_images(pair):
    c = pair()
    _twin(c, THIRD, 8)
    ids = lambda **kw: [s["id"] for s in c.get(_url(STAMP, OTHER, THIRD, **kw)).json()["sides"]]  # noqa: E731
    assert ids() == [STAMP, OTHER] and ids(first=THIRD) == [THIRD, STAMP] and ids(second=STAMP) == [OTHER, STAMP]
    assert ids(first=OTHER, second=THIRD) == [OTHER, THIRD]
    assert c.get(_url(STAMP, OTHER, first=THIRD)).status_code == 422
    assert c.get(_url(STAMP, OTHER, first=STAMP, second=STAMP)).status_code == 422
    assert c.get(_url(STAMP, "31122099_000000")).status_code == 404


def test_runs_that_follow_other_images_are_not_put_face_to_face(pair):
    c = pair()
    _twin(c, THIRD, 8)
    _change(c.twin / "monitor_set.npz", indices=np.arange(M))
    j = c.get(_url(STAMP, OTHER), headers=ES).json()
    assert not j["available"] and "mismas imágenes" in j["reason"] and len(j["runs"]) == 1
    assert [r["id"] for r in c.get(_url(OTHER, STAMP, THIRD)).json()["runs"]] == [STAMP, THIRD]


def test_runs_that_were_not_monitored_have_nothing_to_say(pair):
    c = pair()
    shutil.rmtree(c.twin)
    shutil.rmtree(c.inspect_dir)
    j = c.get(_url(STAMP, OTHER)).json()
    assert not j["available"] and j["runs"] == []


def test_answers_that_cannot_be_read_and_maps_that_are_not_there(pair):
    c = pair(emb=(1, 5))
    _change(c.twin / "epoch_005.npz", embeddings=np.full((M, 6), np.nan))
    assert [s["drawn"] for s in c.get(_url(STAMP, OTHER)).json()["sides"]] == [5, 1]        # the last one that can be read
    c2 = c.inspect_dir / "epoch_005.npz"
    _change(c2, probs=np.full((M, 3), np.nan))
    j = c.get(_url(STAMP, OTHER)).json()
    assert not j["available"] and j["reason"] and len(j["runs"]) == 2


def test_without_embeddings_there_are_figures_but_no_map(pair):
    j = pair(emb=()).get(_url(STAMP, OTHER)).json()
    assert j["available"] and [s["floor"] for s in j["sides"]] == [None, None] and j["zones"] is None


def _validation(folder, rng, n=90, classes=3, **over):
    y = np.eye(classes, dtype=np.uint8)[np.arange(n) % classes]
    p = rng.random((n, classes)).astype(np.float16)
    _change(folder / "epoch_005.npz", **{"val_probs": p, "val_targets": y, **over})
    return p, y


def test_which_is_better_is_told_by_the_whole_validation_if_both_kept_it(pair):
    c = pair()
    before = c.get(_url(STAMP, OTHER)).json()
    rng = np.random.default_rng(1)
    (p, y), (q, _) = _validation(c.inspect_dir, rng), _validation(c.twin, rng)
    j = c.get(_url(STAMP, OTHER)).json()
    assert (before["whole"], before["images"], j["whole"], j["images"]) == (False, M, True, 90)
    right = [x.argmax(axis=1) == y.argmax(axis=1) for x in (p, q)]
    assert [s["right"] for s in j["sides"]] == [pytest.approx(r.mean(), abs=1e-4) for r in right]
    assert [k["images"] for k in j["classes"]] == [30, 30, 30]
    assert (j["who"], j["lead"], j["ahead"]) == (before["who"], before["lead"], before["ahead"])       # the ones that are drawn


@pytest.mark.parametrize("change", [
    {"val_targets": np.eye(3, dtype=np.uint8)[np.zeros(90, dtype=int)]}, {"val_probs": np.full((90, 3), np.nan)},
    {"val_probs": np.zeros((80, 3)), "val_targets": np.eye(3, dtype=np.uint8)[np.arange(80) % 3]}])
def test_another_validation_is_not_put_beside_it(pair, change):
    c = pair()
    _validation(c.inspect_dir, np.random.default_rng(1))
    _validation(c.twin, np.random.default_rng(2), **change)
    j = c.get(_url(STAMP, OTHER)).json()
    assert j["available"] and (j["whole"], j["images"]) == (False, M)
