"""El diagnóstico de un run: qué se contesta a cada pregunta (src/analysis/diagnosis.py) y su ruta."""
from __future__ import annotations

import pytest

from src.analysis.diagnosis import BAD, OK, UNKNOWN, WARN, Classes, Facts, diagnose
from tests.unit.test_api_monitor_views import STAMP, make_client  # noqa: F401


def facts(metric=(0.5, 0.6, 0.65, 0.66, 0.66, 0.66), train=None, val=None, **more) -> Facts:
    n = len(metric)
    return Facts(metric_name="QWK", epochs=range(1, n + 1), metric=metric,
                 train_loss=train or [1 / (k + 1) for k in range(n)], val_loss=val or [1 / (k + 1) for k in range(n)], **more)


def answer(topic: str, f: Facts):
    return next(a for a in diagnose(f) if a.topic == topic)


def test_it_asks_for_more_epochs_only_if_it_was_still_rising():
    rising = answer("epochs", facts((0.5, 0.6, 0.65, 0.7, 0.72, 0.74)))
    assert rising.level == WARN
    assert "0.090" in rising.text                    # 0.74 against the 0.65 of three epochs before
    flat = answer("epochs", facts((0.5, 0.6, 0.65, 0.65, 0.65, 0.651)))
    assert flat.level == OK
    assert "0.001" in flat.text
    assert "its best epoch was 4" in answer("epochs", facts((0.5, 0.6, 0.65, 0.7, 0.69, 0.69))).text
    assert answer("epochs", facts(running=True)).level == UNKNOWN


def test_learning_by_heart_needs_the_metric_to_fall_too():
    train, val = (1, 0.8, 0.6, 0.4, 0.3, 0.2), (1, 0.8, 0.7, 0.8, 0.9, 1.0)
    fell = answer("memory", facts((0.5, 0.6, 0.7, 0.69, 0.67, 0.65), train, val))
    assert fell.level == WARN
    assert "from epoch 3" in fell.text
    assert "0.050" in fell.text
    held = answer("memory", facts((0.5, 0.6, 0.7, 0.71, 0.72, 0.72), train, val))
    assert held.level == OK
    assert "since epoch 3" in held.text
    assert "No sign" in answer("memory", facts()).text


@pytest.mark.parametrize(("f", "level"), [
    (facts(alerts=[{"code": "nan_loss", "epoch": 2}]), BAD),
    (facts(alerts=[{"code": "grad_explosion", "epoch": 2}]), WARN),
    (facts(alerts=[{"code": "grad_explosion", "epoch": 2}], grad_clip=1.0), OK),
    (facts((0.5, 0.6, 0.65, 0.62, 0.66, 0.62)), WARN),
    (facts((0.5, 0.6)), UNKNOWN),
])
def test_stable(f, level):
    assert answer("stable", f).level == level


def test_the_worst_class_is_compared_with_the_rest():
    c = Classes(("a", "b", "c"), (0.9, 0.2, 0.8), (100, 100, 100), ((90, 5, 5), (10, 20, 70), (10, 10, 80)))
    weak = answer("classes", facts(classes=c))
    assert weak.level == WARN
    assert "b: 20 % of its 100 images. It mostly takes them for c (70)." in weak.text
    assert "badly labelled" in weak.advice
    scarce = answer("classes", facts(classes=Classes(c.names, c.recall, (100, 30, 100), c.confusion)))
    assert "fewest images" in scarce.advice
    assert answer("classes", facts(classes=Classes(c.names, (0.6, 0.5, 0.6), c.support))).level == OK


def test_a_class_with_a_handful_of_images_is_not_judged():
    few = Classes(("a", "b", "c"), (0.9, 0.0, 0.8), (100, 3, 100))
    left_out = answer("classes", facts(classes=few))
    assert left_out.level == OK
    assert "One class with fewer than 20 images is left out." in left_out.text
    assert answer("classes", facts()).level == UNKNOWN
    # Without the counts, one that is never recognised may just have no images.
    unknown = answer("classes", facts(classes=Classes(few.names, few.recall)))
    assert unknown.level == OK
    assert "one is never recognised, or has no images" in unknown.text


def test_the_parts_of_the_network_that_went_silent():
    silent = [{"code": "units_off", "group": "blocks.1"}, {"code": "units_off", "group": "blocks.1"}, {"code": "rank_collapse", "group": "blocks.2"}]
    assert "2 parts" in answer("network", facts(has_monitor=True, alerts=silent)).text
    assert answer("network", facts(has_monitor=True)).level == OK
    assert answer("network", facts()).level == UNKNOWN


@pytest.mark.parametrize(("wait", "level"), [(0.5, WARN), (0.05, OK), (0.0, OK), (None, UNKNOWN)])
def test_waiting_for_the_data(wait, level):
    assert answer("speed", facts(data_wait=wait)).level == level


@pytest.mark.parametrize(("test", "level"), [(0.60, WARN), (0.655, OK), (0.70, OK), (None, UNKNOWN)])
def test_validation_against_test(test, level):
    assert answer("test", facts(test=test)).level == level


def test_what_needs_a_look_goes_first():
    levels = [a.level for a in diagnose(facts(data_wait=0.5, alerts=[{"code": "nan_loss"}]))]
    assert levels[:2] == [BAD, WARN]
    assert levels == sorted(levels, key=[BAD, WARN, OK, UNKNOWN].index)


def test_a_run_without_anything_does_not_fail():
    assert {a.level for a in diagnose(Facts(metric_name="F1"))} == {UNKNOWN}


def test_the_route_answers_every_question_in_the_language_asked(make_client):  # noqa: F811
    c = make_client()
    got = c.get(f"/api/runs/{STAMP}/diagnosis", headers={"X-Paravit-Lang": "es"}).json()
    assert {a["topic"] for a in got["answers"]} == {"epochs", "memory", "stable", "classes", "network", "speed", "test"}
    assert all(a["question"].startswith("¿") for a in got["answers"])
    assert c.get("/api/runs/31122099_000000/diagnosis").status_code == 404
