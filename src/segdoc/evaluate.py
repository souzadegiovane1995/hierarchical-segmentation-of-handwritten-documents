"""Avaliação no conjunto de teste (porte da célula 11 do notebook original).

Como no original, as métricas de teste são calculadas sobre o conjunto inteiro de
uma vez (globais), e não por lote como as de validação no histórico do Keras.
"""

import numpy as np

from segdoc.classes import CLASS_NAMES
from segdoc.losses import iou_per_class, mean_dice, mean_iou, weighted_dice_loss


def global_metrics(Y: np.ndarray, probs: np.ndarray, class_weights) -> dict:
    """Loss, Dice, IoU e IoU por classe sobre todos os pixels de Y de uma vez."""
    n = len(class_weights)
    per_class = np.asarray(iou_per_class(Y, probs, n))
    metrics = {
        "loss": float(weighted_dice_loss(class_weights)(Y, probs)),
        "dice": float(mean_dice(Y, probs, n)),
        "iou": float(mean_iou(Y, probs, n)),
    }
    for name, value in zip(CLASS_NAMES[n], per_class):
        metrics[f"iou_{name.upper()}"] = float(value)
    return metrics


def confusion_matrix(Y: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Contagem de pixels: linha = classe real, coluna = classe prevista."""
    codes = Y.astype(np.int64).ravel() * num_classes + pred.astype(np.int64).ravel()
    return np.bincount(codes, minlength=num_classes**2).reshape(num_classes, num_classes)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Fração de cada classe real prevista como cada classe (como no original)."""
    return matrix / (matrix.sum(axis=1, keepdims=True) + 1e-6)