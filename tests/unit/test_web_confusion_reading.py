"""Reading of the confusion matrix of a single-label run (src/web/confusion_reading.py)."""
import numpy as np
import pandas as pd

from src.web.confusion_reading import (cell_counts, cell_text, is_single_label, matrix_in_order,
                                       read_matrix, top_mistake, within_one_grade)

GRADES = ["ISUP 0", "ISUP 1", "ISUP 2", "ISUP 3"]
SUPPORT = np.array([100.0, 100.0, 100.0, 100.0])
# Rows are the true class and add up to 1; ISUP 2 is read as ISUP 1 in 18 % of the cases.
ORDERED = np.array([[0.80, 0.15, 0.03, 0.02],
                    [0.10, 0.70, 0.15, 0.05],
                    [0.01, 0.18, 0.69, 0.12],
                    [0.02, 0.03, 0.05, 0.90]])
_MULTICLASS = "multiclass"


def _frame(matrix: np.ndarray, names: list[str], epoch: int = 3) -> pd.DataFrame:
    rows = [{"epoch": epoch, "true_class": names[i], "pred_class": names[j],
             "value": float(matrix[i, j])}
            for i in range(len(names)) for j in range(len(names))]
    return pd.DataFrame(rows)


def test_a_task_decides_between_confusion_and_co_activation():
    assert is_single_label(_MULTICLASS, ORDERED)
    assert is_single_label("binary", ORDERED)
    assert not is_single_label("multilabel", ORDERED)


def test_an_old_run_without_task_is_told_apart_by_its_rows():
    co_activation = np.array([[0.9, 0.6, 0.4], [0.5, 0.8, 0.7], [0.3, 0.4, 0.95]])
    assert is_single_label(None, ORDERED)
    assert not is_single_label(None, co_activation)
    assert not is_single_label(_MULTICLASS, ORDERED[:1, :1])        # one class: nothing to confuse


def test_matrix_follows_the_given_class_order():
    names = ["b", "a"]
    df = _frame(np.array([[0.9, 0.1], [0.2, 0.8]]), names)
    got = matrix_in_order(df, 3, ["a", "b"])
    assert got.tolist() == [[0.8, 0.2], [0.1, 0.9]]


def test_cell_counts_scale_each_row_by_its_class_size():
    counts = cell_counts(ORDERED, np.array([100, 200, 50, 10]))
    assert counts[1].tolist() == [20, 140, 30, 10]
    assert cell_counts(ORDERED, None) is None


def test_top_mistake_is_the_one_with_most_samples():
    support = np.array([1000.0, 100.0, 100.0, 100.0])
    counts = cell_counts(ORDERED, support)
    top = top_mistake(GRADES, ORDERED, counts)
    assert (top.true, top.pred, top.n) == ("ISUP 0", "ISUP 1", 150)    # big class: 15 % is 150
    assert top_mistake(GRADES, ORDERED, None).true == "ISUP 2"         # by share: 18 %


def test_multiclass_sentence_names_the_most_frequent_mistake():
    names = ["melanoma", "nevus"]
    matrix = np.array([[0.64, 0.36], [0.05, 0.95]])
    reading = read_matrix(names, matrix, np.array([110.0, 600.0]))
    assert reading.sentence == "The most frequent mistake is melanoma predicted as nevus (36 % of melanoma)."
    assert reading.detail is None


def test_ordinal_sentence_and_one_grade_line():
    reading = read_matrix(GRADES, ORDERED, SUPPORT, ordinal=True)
    assert reading.sentence == ("Most errors are between adjacent grades: "
                                "ISUP 2 predicted as ISUP 1 (18 % of ISUP 2).")
    assert reading.detail == "82 % of the errors are within one grade."


def test_ordinal_far_mistakes_do_not_claim_adjacency():
    far = np.array([[0.5, 0.0, 0.0, 0.5],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.2, 0.0, 0.0, 0.8]])
    reading = read_matrix(GRADES, far, SUPPORT, ordinal=True)
    assert reading.sentence.startswith("The most frequent mistake is ISUP 0 predicted as ISUP 3")
    assert reading.detail == "0 % of the errors are within one grade."


def test_one_grade_share_without_class_sizes_weighs_classes_equally():
    assert within_one_grade(ORDERED, None) is not None
    assert abs(within_one_grade(ORDERED, cell_counts(ORDERED, SUPPORT)) - 75 / 91) < 1e-9


def test_perfect_matrix_says_there_are_no_mistakes():
    reading = read_matrix(GRADES, np.eye(4), SUPPORT, ordinal=True)
    assert "No class is mistaken" in reading.sentence
    assert reading.detail is None


def test_cell_text_has_percentage_and_samples_and_bolds_the_diagonal():
    assert cell_text(0.184, 37, False) == "18 %<br>n=37"
    assert cell_text(0.9, None, True) == "<b>90 %</b>"
