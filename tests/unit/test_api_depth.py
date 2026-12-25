"""``GET /api/runs/{id}/depth``: in which block each answer is settled, epoch by epoch."""
import numpy as np
import pytest

from tests.unit.test_api_monitor_views import M, STAMP, make_client  # noqa: F401

URL = f"/api/runs/{STAMP}/depth"
BLOCKS = 4


def _add(client, epochs, probs=True, near=True, blocks=BLOCKS, spoil=None):
    """The blocks in the files of the monitor: at the first half they answer the opposite of the end."""
    for e in epochs:
        path = client.inspect_dir / f"epoch_{e:03d}.npz"
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        final = data["probs"]
        early = np.roll(final, 1, axis=1) if final.shape[1] > 1 else 1 - final
        data["depth_blocks"] = np.array([f"backbone.blocks.{i}" for i in range(blocks)])
        if probs:
            data["depth_probs"] = np.stack([early if i < blocks // 2 else final for i in range(blocks)])
        if near:
            data["depth_near"] = np.linspace(0.2, 0.8, blocks, dtype=np.float16)[:, None].repeat(M, 1)
        if spoil:
            data[spoil] = np.full_like(data[spoil], np.nan)
        np.savez_compressed(path, **data)


def test_the_block_where_each_answer_is_settled(make_client):  # noqa: F811
    c = make_client()
    _add(c, (1, 3))
    j = c.get(URL).json()
    assert j["available"] and [e["epoch"] for e in j["epochs"]] == [1, 3] and len(j["blocks"]) == BLOCKS
    last = j["epochs"][-1]
    assert last["settled"] == [0, 0, 1, 1] and last["half"] == 3 and set(last["block"]) == {3}
    assert last["right"][-1] == pytest.approx(np.mean(last["correct"]), abs=1e-3)
    assert last["near"] == pytest.approx([0.2, 0.4, 0.6, 0.8], abs=1e-3) and 0 < j["chance"] < 1
    assert len(j["group"]) == M and j["groups"][-2:] == ["multiple", "none"] and j["k"] == 10
    assert c.get(f"/api/runs/{STAMP}").json()["has_depth"] is True


@pytest.mark.parametrize("task", ["binary", "multilabel"])
def test_the_other_tasks(make_client, task):  # noqa: F811
    c = make_client(task=task)
    _add(c, (1,))
    e = c.get(URL).json()["epochs"][0]
    assert e["settled"][-1] == 1 and 1 <= min(e["block"]) and max(e["block"]) <= 3


def test_a_network_that_cannot_be_read_early(make_client):  # noqa: F811
    c = make_client()
    _add(c, (1, 3), probs=False)
    e = c.get(URL).json()["epochs"][0]
    assert e["settled"] is None and e["block"] is None and e["half"] is None and len(e["near"]) == BLOCKS


def test_what_diverged_or_does_not_fit_is_left_out(make_client):  # noqa: F811
    c = make_client()
    _add(c, (3,))
    _add(c, (1,), near=False, spoil="depth_probs")
    j = c.get(URL, headers={"X-Paravit-Lang": "es"}).json()
    assert [e["epoch"] for e in j["epochs"]] == [3] and j["notes"] == ["Sin datos válidos: época 1."]
    _add(c, (1,), blocks=6)         # another network under the same name
    assert [e["epoch"] for e in c.get(URL).json()["epochs"]] == [3]


def test_a_run_from_before_says_so(make_client):  # noqa: F811
    c = make_client()
    j = c.get(URL).json()
    assert not j["available"] and "--monitor" in j["reason"]
    assert c.get(f"/api/runs/{STAMP}").json()["has_depth"] is False
    assert c.get("/api/runs/31122099_000000/depth").status_code == 404
