"""Testes da divisão treino/validação da v0."""

import pytest

from segdoc.splits import AUG_SUFFIX, leaked_images, source_image, v0_items, v0_split

NAMES = [f"{letter} ({i}).jpg" for letter in "ACDEFGHIJLMNO" for i in (1, 2)]  # 26, como o dataset


def test_items_without_augmentation_are_sorted():
    assert v0_items(["B.jpg", "A.jpg"], augmentation=False) == ["A.jpg", "B.jpg"]


def test_items_with_augmentation_are_interleaved():
    assert v0_items(["B.jpg", "A.jpg"], augmentation=True) == [
        "A.jpg", "A.jpg" + AUG_SUFFIX, "B.jpg", "B.jpg" + AUG_SUFFIX,
    ]


@pytest.mark.parametrize("augmentation, n_train, n_val", [(False, 20, 6), (True, 41, 11)])
def test_sizes_match_dissertation(augmentation, n_train, n_val):
    train, val = v0_split(NAMES, seed=42, augmentation=augmentation)
    assert (len(train), len(val)) == (n_train, n_val)


@pytest.mark.parametrize("augmentation", [False, True])
def test_split_is_a_partition(augmentation):
    train, val = v0_split(NAMES, seed=7, augmentation=augmentation)
    assert not set(train) & set(val)
    assert sorted(train + val) == sorted(v0_items(NAMES, augmentation))


def test_same_seed_same_split_and_seed_changes_split():
    assert v0_split(NAMES, 42, True) == v0_split(NAMES, 42, True)
    assert v0_split(NAMES, 42, True) != v0_split(NAMES, 7, True)


def test_input_order_does_not_matter():
    assert v0_split(NAMES, 123, False) == v0_split(list(reversed(NAMES)), 123, False)


def test_source_image():
    assert source_image("A (1).jpg" + AUG_SUFFIX) == "A (1).jpg"
    assert source_image("A (1).jpg") == "A (1).jpg"


def test_leaked_images():
    train = ["A.jpg", "B.jpg" + AUG_SUFFIX]
    val = ["A.jpg" + AUG_SUFFIX, "C.jpg"]
    assert leaked_images(train, val) == ["A.jpg"]


def test_no_leakage_without_augmentation():
    train, val = v0_split(NAMES, 42, augmentation=False)
    assert leaked_images(train, val) == []