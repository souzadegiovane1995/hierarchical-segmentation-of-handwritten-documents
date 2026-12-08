"""Testes da avaliação no conjunto de teste."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")
from segdoc.evaluate import confusion_matrix, global_metrics, normalize_rows  # noqa: E402


def one_hot(labels, n):
    return np.eye(n, dtype="float32")[labels]


def test_confusion_matrix_hand_computed():
    Y = np.array([[0, 0, 1, 1]])
    pred = np.array([[0, 1, 1, 1]])
    assert confusion_matrix(Y, pred, 2).tolist() == [[1, 1], [0, 2]]


def test_normalize_rows():
    m = normalize_rows(np.array([[1, 1], [0, 2]]))
    assert np.allclose(m, [[0.5, 0.5], [0.0, 1.0]], atol=1e-6)


def test_perfect_prediction():
    Y = np.random.default_rng(0).integers(0, 4, size=(3, 8, 8))
    metrics = global_metrics(Y, one_hot(Y, 4), [0.5, 2.5, 3.0, 6.0])
    assert metrics["loss"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["iou"] == pytest.approx(1.0, abs=1e-5)
    assert set(metrics) == {"loss", "dice", "iou", "iou_BG", "iou_NM", "iou_RG", "iou_DC"}


def test_iou_agrees_with_confusion_matrix():
    rng = np.random.default_rng(1)
    Y = rng.integers(0, 4, size=(2, 16, 16))
    pred = rng.integers(0, 4, size=(2, 16, 16))
    metrics = global_metrics(Y, one_hot(pred, 4), [1.0, 1.0, 1.0, 1.0])
    m = confusion_matrix(Y, pred, 4)
    for c, name in enumerate(["BG", "NM", "RG", "DC"]):
        iou_from_matrix = m[c, c] / (m[c, :].sum() + m[:, c].sum() - m[c, c])
        assert metrics[f"iou_{name}"] == pytest.approx(iou_from_matrix, abs=1e-5)