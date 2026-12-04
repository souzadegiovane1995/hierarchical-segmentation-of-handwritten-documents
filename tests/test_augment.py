"""Testes do data augmentation."""

import numpy as np
import pytest

from segdoc.augment import augment_interleaved, build_transform


@pytest.fixture
def data():
    """3 imagens 64x64 com textura aleatória e máscaras com blocos de classes 0, 1 e 3."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 256, size=(3, 64, 64, 1), dtype=np.uint8)
    Y = np.zeros((3, 64, 64), dtype=np.uint8)
    Y[:, 10:30, 10:50] = 1
    Y[:, 40:60, 5:60] = 3
    return X, Y


def test_output_is_interleaved(data):
    X, Y = data
    X_out, Y_out = augment_interleaved(X, Y, build_transform(seed=0))
    assert len(X_out) == len(Y_out) == 6
    for i in range(3):
        assert np.array_equal(X_out[2 * i], X[i])      # posições pares: originais
        assert np.array_equal(Y_out[2 * i], Y[i])


def test_shapes_and_dtypes(data):
    X, Y = data
    X_out, Y_out = augment_interleaved(X, Y, build_transform(seed=0))
    assert X_out.shape == (6, 64, 64, 1) and X_out.dtype == np.uint8
    assert Y_out.shape == (6, 64, 64) and Y_out.dtype == np.uint8


def test_augmented_masks_keep_only_original_classes(data):
    X, Y = data
    _, Y_out = augment_interleaved(X, Y, build_transform(seed=0))
    assert set(np.unique(Y_out)) <= set(np.unique(Y))


def test_same_seed_is_reproducible(data):
    X, Y = data
    a = augment_interleaved(X, Y, build_transform(seed=42))
    b = augment_interleaved(X, Y, build_transform(seed=42))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_different_seeds_differ(data):
    X, Y = data
    a, _ = augment_interleaved(X, Y, build_transform(seed=42))
    b, _ = augment_interleaved(X, Y, build_transform(seed=7))
    assert not np.array_equal(a, b)