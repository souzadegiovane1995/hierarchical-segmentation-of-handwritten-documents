"""Testes da verificação do dataset, com arquivos sintéticos criados em pasta temporária."""

import numpy as np
from PIL import Image

from segdoc.dataset_check import (
    color_counts,
    exif_orientation,
    mask_name_for,
    pair_files,
    sizes_match,
    unexpected_colors,
)

RED, CYAN, GREEN, BLACK = (255, 0, 0), (0, 255, 255), (0, 255, 0), (0, 0, 0)


def save_rgb(path, array, **kwargs):
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path, **kwargs)
    return path


def blank(height, width):
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_mask_name_for_handles_spaces():
    assert mask_name_for("A (1).jpg") == "A (1)M.png"


def test_pair_files_reports_missing_and_orphans(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    for name in ["A (1).jpg", "A (2).jpg", "B (1).jpg"]:
        save_rgb(images / name, blank(4, 4))
    (images / "notas.txt").write_text("ignorar")          # não é .jpg: ignorado
    save_rgb(masks / "A (1)M.png", blank(4, 4))
    save_rgb(masks / "A (2)m.png", blank(4, 4))            # sufixo com m minúsculo

    pairs, missing, orphans = pair_files(images, masks)

    assert pairs == [("A (1).jpg", "A (1)M.png")]
    assert missing == ["A (2).jpg", "B (1).jpg"]
    assert orphans == ["A (2)m.png"]


def test_sizes_match(tmp_path):
    image = save_rgb(tmp_path / "x.jpg", blank(10, 20))
    same = save_rgb(tmp_path / "same.png", blank(10, 20))
    other = save_rgb(tmp_path / "other.png", blank(20, 10))
    assert sizes_match(image, same)
    assert not sizes_match(image, other)


def test_exif_orientation(tmp_path):
    plain = save_rgb(tmp_path / "plain.jpg", blank(4, 4))
    exif = Image.Exif()
    exif[0x0112] = 6                                       # "girar 90° no sentido horário"
    rotated = save_rgb(tmp_path / "rotated.jpg", blank(4, 4), exif=exif)
    assert exif_orientation(plain) == 1
    assert exif_orientation(rotated) == 6


def test_color_counts_exact(tmp_path):
    mask = blank(2, 3)                                     # 6 pixels pretos
    mask[0, 0] = RED
    mask[0, 1] = RED
    mask[1, 2] = CYAN
    path = save_rgb(tmp_path / "m.png", mask)
    assert color_counts(path) == {BLACK: 3, RED: 2, CYAN: 1}


def test_unexpected_colors_depends_on_num_classes():
    counts = {BLACK: 10, RED: 5, GREEN: 2, (1, 2, 3): 1}
    assert unexpected_colors(counts, 4) == {GREEN: 2, (1, 2, 3): 1}
    assert unexpected_colors(counts, 5) == {(1, 2, 3): 1}