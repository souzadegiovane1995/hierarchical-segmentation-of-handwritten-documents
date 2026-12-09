"""Inferência e extração de regiões (porte da célula 12 do notebook original)."""

from pathlib import Path

import cv2
import numpy as np

TARGET_CLASSES = {1: "nm", 2: "rg", 3: "dc"}


def read_bgra(path) -> np.ndarray:
    """Lê a imagem como no original (IMREAD_UNCHANGED) e garante 4 canais BGRA."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Não foi possível ler {path}")
    if image.ndim == 2:
        image = cv2.merge((image, image, image, np.full_like(image, 255)))
    elif image.shape[2] == 3:
        b, g, r = cv2.split(image)
        image = cv2.merge((b, g, r, np.full_like(b, 255)))
    return image


def predict_classes(model, gray: np.ndarray, size: int = 512) -> np.ndarray:
    """Mapa de classes na resolução original: predição em size×size e ampliação INTER_NEAREST."""
    x = cv2.resize(gray, (size, size))[np.newaxis, ..., np.newaxis].astype(np.uint8)
    pred = np.argmax(model.predict(x, verbose=0)[0], axis=-1).astype(np.uint8)
    h, w = gray.shape
    return cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)


def postprocess_mask(mask: np.ndarray, close_size: int = 45, dilate_size: int = 15) -> np.ndarray:
    """Fechamento -> suavização gaussiana -> limiar 127 -> dilatação. Entrada e saída 0/1 (uint8)."""
    kernel = np.ones((close_size, close_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    sigma = 0.3 * ((close_size - 1) * 0.5 - 1) + 0.8          # mesma fórmula do filtro_gaussiano
    smooth = cv2.GaussianBlur(mask * 255, (close_size, close_size), sigma)
    _, binary = cv2.threshold(smooth, 127, 255, cv2.THRESH_BINARY)
    binary = cv2.dilate(binary, np.ones((dilate_size, dilate_size), np.uint8), iterations=1)
    return (binary // 255).astype(np.uint8)


def extract_regions(rgb: np.ndarray, mask: np.ndarray, min_area: int = 5000) -> list[dict]:
    """Componentes conectados com área >= min_area, recortados como RGBA (alfa = máscara)."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8, cv2.CV_32S)
    regions = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        component = (labels == i).astype(np.uint8)
        x, y, w, h = (int(v) for v in stats[i][:4])
        roi = cv2.bitwise_and(rgb, rgb, mask=component)[y:y + h, x:x + w]
        rgba = cv2.cvtColor(roi, cv2.COLOR_RGB2RGBA)
        rgba[:, :, 3] = component[y:y + h, x:x + w] * 255
        regions.append({"rgba": rgba, "bbox": (x, y, w, h)})
    return regions


def segment_regions(model, image_path, size: int = 512, min_area: int = 5000) -> dict:
    """Mapa de classes da imagem inteira, a imagem em cinza e as regiões de nm, rg e dc."""
    gray = cv2.cvtColor(read_bgra(Path(image_path)), cv2.COLOR_BGRA2GRAY)
    classes = predict_classes(model, gray, size)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    regions = {
        name: extract_regions(rgb, postprocess_mask((classes == c).astype(np.uint8)), min_area)
        for c, name in TARGET_CLASSES.items()
    }
    return {"gray": gray, "classes": classes, "regions": regions}
