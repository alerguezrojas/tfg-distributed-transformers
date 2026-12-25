"""En qué bloque se decide la respuesta (docs/diseno_bloques.md): el cálculo y la vista de la API."""
import numpy as np
import pytest

from src.analysis.depth import read_blocks, settled_at


def _answers(*blocks):
    """``blocks``: the class each image gets at each block → one-hot ``(L, M, C)``."""
    return np.stack([np.eye(3)[list(b)] for b in blocks])


def test_an_answer_is_settled_where_it_stops_changing():
    # Image 0 is right from the start; 1 changes at the last block; 2 agrees early, is contradicted and comes back.
    answers = _answers((0, 1, 2), (0, 1, 1), (0, 1, 2), (0, 2, 2)) > 0
    assert settled_at(answers).tolist() == [1, 4, 3]


def test_the_curves_of_a_multiclass_run():
    r = read_blocks(_answers((0, 1, 2), (0, 1, 1), (0, 1, 2), (0, 2, 2)), np.eye(3)[[0, 1, 2]], "multiclass")
    assert r.settled == pytest.approx([1 / 3, 1 / 3, 2 / 3, 1])
    assert r.right == pytest.approx([1, 2 / 3, 1, 2 / 3])       # the last block spoils image 1


def test_with_several_labels_every_one_has_to_be_settled():
    probs = np.array([[[0.9, 0.2]], [[0.9, 0.35]], [[0.1, 0.35]], [[0.9, 0.35]]])
    r = read_blocks(probs, np.array([[1, 1]]), "multilabel", threshold=0.3)
    assert r.block.tolist() == [4]
    assert r.right.tolist() == [0, 1, 0, 1]


def test_with_one_column_the_threshold_decides():
    r = read_blocks(np.array([[[0.1], [0.6]], [[0.45], [0.7]], [[0.45], [0.2]]]), np.array([[1], [0]]), "binary", 0.4)
    assert r.block.tolist() == [2, 3]
