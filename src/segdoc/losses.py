"""Loss e métricas (porte da célula 07 do notebook original).

Mesmas fórmulas do original. As métricas usam a classe escolhida (argmax) e,
dentro do Keras, são calculadas por lote e promediadas, como no original.
"""

import keras
import tensorflow as tf

from segdoc.classes import CLASS_NAMES

SMOOTH = 1e-6


def weighted_dice_loss(class_weights):
    """Weighted Dice Loss (soft): média ponderada de (1 - Dice) por classe."""
    weights = tf.constant(class_weights, dtype=tf.float32)
    n = len(class_weights)

    def loss(y_true, y_pred):
        y_true_oh = tf.reshape(tf.one_hot(tf.cast(y_true, tf.int32), depth=n), [-1, n])
        y_pred_f = tf.reshape(y_pred, [-1, n])

        tp = tf.reduce_sum(y_true_oh * y_pred_f, axis=0)
        fp = tf.reduce_sum(y_pred_f, axis=0) - tp
        fn = tf.reduce_sum(y_true_oh, axis=0) - tp

        dice = (2 * tp + SMOOTH) / (2 * tp + fp + fn + SMOOTH)
        return tf.reduce_sum(weights * (1 - dice)) / tf.reduce_sum(weights)

    loss.__name__ = "weighted_dice_loss"
    return loss


def _hard_one_hot(y_true, y_pred, num_classes):
    """Rótulo e predição (argmax) em one-hot achatado: (pixels, classes)."""
    t = tf.one_hot(tf.cast(y_true, tf.int32), depth=num_classes)
    p = tf.one_hot(tf.argmax(y_pred, axis=-1), depth=num_classes)
    return tf.reshape(t, [-1, num_classes]), tf.reshape(p, [-1, num_classes])


def iou_per_class(y_true, y_pred, num_classes):
    t, p = _hard_one_hot(y_true, y_pred, num_classes)
    intersection = tf.reduce_sum(t * p, axis=0)
    union = tf.reduce_sum(t + p, axis=0) - intersection
    return (intersection + SMOOTH) / (union + SMOOTH)


def dice_per_class(y_true, y_pred, num_classes):
    t, p = _hard_one_hot(y_true, y_pred, num_classes)
    intersection = tf.reduce_sum(t * p, axis=0)
    total = tf.reduce_sum(t, axis=0) + tf.reduce_sum(p, axis=0)
    return (2 * intersection + SMOOTH) / (total + SMOOTH)


def mean_iou(y_true, y_pred, num_classes):
    return tf.reduce_mean(iou_per_class(y_true, y_pred, num_classes))


def mean_dice(y_true, y_pred, num_classes):
    return tf.reduce_mean(dice_per_class(y_true, y_pred, num_classes))


def class_iou(y_true, y_pred, num_classes, class_id):
    return iou_per_class(y_true, y_pred, num_classes)[class_id]


def build_metrics(num_classes: int) -> list:
    """Métricas do original, com os mesmos nomes (dice_coef, iou, iou_BG, iou_NM, ...)."""
    wrap = keras.metrics.MeanMetricWrapper
    metrics = [
        wrap(fn=mean_dice, name="dice_coef", num_classes=num_classes),
        wrap(fn=mean_iou, name="iou", num_classes=num_classes),
    ]
    for class_id, name in enumerate(CLASS_NAMES[num_classes]):
        metrics.append(
            wrap(fn=class_iou, name=f"iou_{name.upper()}", num_classes=num_classes, class_id=class_id)
        )
    return metrics