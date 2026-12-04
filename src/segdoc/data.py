"""Carregamento de imagens e máscaras (porte das células 03 e 04 do notebook original).

Mesmas operações do original (OpenCV, cinza, 512x512, INTER_LINEAR na imagem e
INTER_NEAREST na máscara), mas falhando alto em arquivo ausente ou cor fora do mapa.
"""

from pathlib import Path

import cv2
import numpy as np

from segdoc.classes import CLASS_COLORS, CLASS_NAMES, color_to_index
from segdoc.dataset_check import mask_name_for

IMG_SIZE = 512


def mask_to_class(mask_rgb: np.ndarray, num_classes: int) -> np.ndarray:
    """Converte máscara RGB (H, W, 3) em índices de classe (H, W).

    Levanta ValueError se algum pixel tiver cor fora do mapa de classes.
    """
    index = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)
    matched = np.zeros(mask_rgb.shape[:2], dtype=bool)
    for color, class_id in color_to_index(num_classes).items():
        hit = np.all(mask_rgb == color, axis=-1)
        index[hit] = class_id
        matched |= hit
    if not matched.all():
        n = int((~matched).sum())
        raise ValueError(f"{n} pixels com cor fora do mapa de {num_classes} classes")
    return index


def class_to_mask(index: np.ndarray, num_classes: int) -> np.ndarray:
    """Inverso de mask_to_class: índices (H, W) -> máscara RGB (H, W, 3)."""
    rgb = np.zeros((*index.shape, 3), dtype=np.uint8)
    for class_id, name in enumerate(CLASS_NAMES[num_classes]):
        rgb[index == class_id] = CLASS_COLORS[name]
    return rgb


def _read(path: Path, flags: int) -> np.ndarray:
    """cv2.imread que falha alto (o original devolve None sem avisar)."""
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Não foi possível ler {path}")
    return image


def load_image(path, size: int = IMG_SIZE) -> np.ndarray:
    """Imagem em cinza redimensionada: (size, size, 1), uint8."""
    image = _read(Path(path), cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    return image[..., np.newaxis]


def load_mask(path, num_classes: int, size: int = IMG_SIZE) -> np.ndarray:
    """Máscara em índices de classe redimensionada: (size, size), uint8."""
    bgr = _read(Path(path), cv2.IMREAD_COLOR)
    bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_NEAREST)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mask_to_class(rgb, num_classes)


def load_set(images_dir, masks_dir, names, num_classes: int, size: int = IMG_SIZE):
    """Carrega as imagens listadas em names e suas máscaras.

    Retorna (X, Y): X (N, size, size, 1) uint8 e Y (N, size, size) uint8,
    na ordem de names.
    """
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)
    X = np.stack([load_image(images_dir / name, size) for name in names])
    Y = np.stack([load_mask(masks_dir / mask_name_for(name), num_classes, size) for name in names])
    return X, Y