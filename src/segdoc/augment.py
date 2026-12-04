"""Data augmentation (porte da célula 05 do notebook original)."""

import albumentations as A
import numpy as np


def build_transform(seed: int | None = None) -> A.Compose:
    """Mesmas transformações e probabilidades do original.

    seed=None reproduz o comportamento original (resultado muda a cada execução).
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.8),
            A.OneOf(
                [
                    A.Affine(rotate=(-5, -2), scale=(0.9, 1.1), translate_percent=(0.02, 0.02)),
                    A.Affine(rotate=(2, 5), scale=(0.9, 1.1), translate_percent=(0.02, 0.02)),
                ],
                p=0.7,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 7)),
                    A.MotionBlur(blur_limit=5),
                ],
                p=0.5,
            ),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.01, 0.05)),
                    A.MultiplicativeNoise(multiplier=(0.9, 1.1)),
                ],
                p=0.5,
            ),
            A.GridDistortion(p=0.3),
        ],
        seed=seed,
    )


def augment_interleaved(X: np.ndarray, Y: np.ndarray, transform: A.Compose):
    """Para cada par (imagem, máscara), devolve a original seguida da aumentada.

    Mesma ordem do notebook original (e de segdoc.splits.v0_items):
    original 1, aumentada 1, original 2, aumentada 2, ...
    """
    X_out, Y_out = [], []
    for image, mask in zip(X, Y):
        augmented = transform(image=image, mask=mask)
        X_out += [image, augmented["image"]]
        Y_out += [mask, augmented["mask"].astype(np.uint8)]
    return np.stack(X_out), np.stack(Y_out)