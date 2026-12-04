"""Testes do carregamento de imagens e máscaras."""

import numpy as np
import pytest
from PIL import Image

from segdoc.classes import CLASS_COLORS
from segdoc.data import class_to_mask, load_image, load_mask, load_set, mask_to_class

RED, CYAN, BLUE = CLASS_COLORS["nm"], CLASS_COLORS["rg"], CLASS_COLORS["dc"]


def save_png(path, rgb):
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path)
    return path


@pytest.mark.parametrize("num_classes", [4, 5])
def test_mask_round_trip(num_classes):
    rng = np.random.default_rng(0)
    index = rng.integers(0, num_classes, size=(8, 10), dtype=np.uint8)
    assert np.array_equal(mask_to_class(class_to_mask(index, num_classes), num_classes), index)


def test_unknown_color_raises():
    mask = np.zeros((2, 2, 3), dtype=np.uint8)
    mask[0, 0] = (1, 2, 3)
    with pytest.raises(ValueError):
        mask_to_class(mask, 4)


def test_annotation_color_raises_with_4_classes():
    mask = np.zeros((2, 2, 3), dtype=np.uint8)
    mask[0, 0] = CLASS_COLORS["an"]
    with pytest.raises(ValueError):
        mask_to_class(mask, 4)
    assert mask_to_class(mask, 5)[0, 0] == 4


def test_load_image_shape_and_dtype(tmp_path):
    path = tmp_path / "x.jpg"
    Image.fromarray(np.full((30, 40, 3), 128, dtype=np.uint8)).save(path)
    image = load_image(path, size=16)
    assert image.shape == (16, 16, 1)
    assert image.dtype == np.uint8


def test_load_mask_reads_colors_in_rgb_order(tmp_path):
    # Vermelho (nm) e azul (dc) trocam de lugar se a conversão BGR->RGB estiver errada
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[0, :] = RED
    rgb[1, :] = CYAN
    rgb[2, :] = BLUE
    mask = load_mask(save_png(tmp_path / "m.png", rgb), num_classes=4, size=4)
    assert mask[0].tolist() == [1] * 4
    assert mask[1].tolist() == [2] * 4
    assert mask[2].tolist() == [3] * 4
    assert mask[3].tolist() == [0] * 4


def test_load_mask_resize_keeps_only_valid_classes(tmp_path):
    rgb = np.zeros((5, 7, 3), dtype=np.uint8)
    rgb[:2, :3] = RED
    rgb[3:, 4:] = BLUE
    mask = load_mask(save_png(tmp_path / "m.png", rgb), num_classes=4, size=32)
    assert mask.shape == (32, 32)
    assert set(np.unique(mask)) == {0, 1, 3}


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nao_existe.jpg")
    with pytest.raises(FileNotFoundError):
        load_mask(tmp_path / "nao_existe.png", num_classes=4)


def test_load_set_shapes_and_order(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    for name, color in [("A (1).jpg", RED), ("B (1).jpg", BLUE)]:
        Image.fromarray(np.zeros((6, 6, 3), dtype=np.uint8)).save(images / name)
        save_png(masks / name.replace(".jpg", "M.png"), np.full((6, 6, 3), color))

    X, Y = load_set(images, masks, ["B (1).jpg", "A (1).jpg"], num_classes=4, size=8)

    assert X.shape == (2, 8, 8, 1) and Y.shape == (2, 8, 8)
    assert Y[0, 0, 0] == 3 and Y[1, 0, 0] == 1   # segue a ordem de names