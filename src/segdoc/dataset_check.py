"""Verificação do dataset: pareamento imagem/máscara, dimensões, orientação e cores."""

from pathlib import Path

import numpy as np
from PIL import Image

from segdoc.classes import color_to_index

IMAGE_EXT = ".jpg"
MASK_SUFFIX = "M.png"
EXIF_ORIENTATION_TAG = 0x0112


def mask_name_for(image_name: str) -> str:
    """Nome da máscara de uma imagem: 'A (1).jpg' -> 'A (1)M.png'."""
    return Path(image_name).stem + MASK_SUFFIX


def pair_files(images_dir, masks_dir):
    """Pareia imagens e máscaras pelo nome.

    Retorna (pares, imagens_sem_mascara, arquivos_sem_imagem), em que pares é uma
    lista de tuplas (nome_imagem, nome_mascara).
    """
    images = sorted(p.name for p in Path(images_dir).glob(f"*{IMAGE_EXT}"))
    mask_files = {p.name for p in Path(masks_dir).iterdir() if p.is_file()}

    pairs, missing = [], []
    for image in images:
        mask = mask_name_for(image)
        if mask in mask_files:
            pairs.append((image, mask))
        else:
            missing.append(image)

    expected = {mask_name_for(image) for image in images}
    orphans = sorted(mask_files - expected)
    return pairs, missing, orphans


def sizes_match(image_path, mask_path) -> bool:
    """True se imagem e máscara têm a mesma largura e altura."""
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        return image.size == mask.size


def exif_orientation(image_path) -> int:
    """Tag de orientação EXIF da imagem (1 = sem rotação)."""
    with Image.open(image_path) as image:
        return image.getexif().get(EXIF_ORIENTATION_TAG, 1)


def color_counts(mask_path) -> dict[tuple[int, int, int], int]:
    """Conta quantos pixels de cada cor RGB existem na máscara."""
    rgb = np.asarray(Image.open(mask_path).convert("RGB"), dtype=np.uint32)
    codes = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    values, counts = np.unique(codes, return_counts=True)
    return {
        (int(v) >> 16 & 255, int(v) >> 8 & 255, int(v) & 255): int(c)
        for v, c in zip(values, counts)
    }


def unexpected_colors(counts: dict, num_classes: int) -> dict:
    """Filtra as cores que não pertencem ao mapa de classes."""
    known = color_to_index(num_classes)
    return {color: n for color, n in counts.items() if color not in known}