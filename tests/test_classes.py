"""Testes do mapa de classes e cores."""

import pytest

from segdoc.classes import CLASS_COLORS, CLASS_NAMES, color_to_index


@pytest.mark.parametrize("num_classes", [4, 5])
def test_indices_are_sequential(num_classes):
    mapping = color_to_index(num_classes)
    assert sorted(mapping.values()) == list(range(num_classes))


def test_background_is_black_and_zero():
    for n in (4, 5):
        assert color_to_index(n)[(0, 0, 0)] == 0


def test_annotation_class_only_in_5_classes():
    green = CLASS_COLORS["an"]
    assert green not in color_to_index(4)
    assert color_to_index(5)[green] == 4


def test_colors_are_unique():
    colors = list(CLASS_COLORS.values())
    assert len(colors) == len(set(colors))


def test_4_classes_is_prefix_of_5_classes():
    assert CLASS_NAMES[5][:4] == CLASS_NAMES[4]


def test_invalid_num_classes_raises():
    with pytest.raises(ValueError):
        color_to_index(3)