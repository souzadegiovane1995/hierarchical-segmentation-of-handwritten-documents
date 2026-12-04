"""Testes da loss e das métricas."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
from segdoc.losses import build_metrics, weighted_dice_loss  # noqa: E402


def one_hot(labels, n):
    return np.eye(n, dtype="float32")[labels]


def test_loss_is_zero_for_perfect_prediction():
    y_true = np.array([[[0, 1], [2, 3]]])
    loss = weighted_dice_loss([0.5, 2.5, 3.0, 6.0])
    assert float(loss(y_true, one_hot(y_true, 4))) == pytest.approx(0.0, abs=1e-5)


def test_loss_is_one_for_completely_wrong_prediction():
    y_true = np.zeros((1, 2, 2), dtype=int)                     # tudo classe 0
    y_pred = one_hot(np.ones((1, 2, 2), dtype=int), 2)          # tudo classe 1
    assert float(weighted_dice_loss([1.0, 1.0])(y_true, y_pred)) == pytest.approx(1.0, abs=1e-5)


def test_weights_select_classes():
    # classe 0 perfeita, classe 1 toda errada: com peso só na classe 0, a loss vai a 0
    y_true = np.array([[[0, 0, 1, 1]]])
    y_pred = one_hot(np.array([[[0, 0, 0, 0]]]), 2)
    only_class0 = float(weighted_dice_loss([1.0, 0.0])(y_true, y_pred))
    only_class1 = float(weighted_dice_loss([0.0, 1.0])(y_true, y_pred))
    assert only_class0 == pytest.approx(1 - 2 * 2 / (2 + 4), abs=1e-5)   # dice classe 0 = 4/6
    assert only_class1 == pytest.approx(1.0, abs=1e-5)


def test_metric_names_match_original():
    assert [m.name for m in build_metrics(4)] == ["dice_coef", "iou", "iou_BG", "iou_NM", "iou_RG", "iou_DC"]
    assert build_metrics(5)[-1].name == "iou_AN"


def test_metric_values_hand_computed():
    # rótulo [0, 0, 1, 1], predição [0, 1, 1, 1]
    y_true = np.array([[[0, 0, 1, 1]]])
    y_pred = one_hot(np.array([[[0, 1, 1, 1]]]), 2)
    dice, iou = build_metrics(5)[:2]   # num_classes=5: classes 2..4 ausentes valem 1
    for m in (dice, iou):
        m.update_state(y_true, np.pad(y_pred, ((0, 0), (0, 0), (0, 0), (0, 3))))
    # classe 0: IoU 1/2, Dice 2/3; classe 1: IoU 2/3, Dice 4/5; classes 2-4: 1
    assert float(iou.result()) == pytest.approx((1 / 2 + 2 / 3 + 3) / 5, abs=1e-5)
    assert float(dice.result()) == pytest.approx((2 / 3 + 4 / 5 + 3) / 5, abs=1e-5)