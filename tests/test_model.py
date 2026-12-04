"""Testes da U-Net."""

import numpy as np
import pytest

keras = pytest.importorskip("keras")
from segdoc.model import build_unet  # noqa: E402


@pytest.mark.parametrize("num_classes", [4, 5])
def test_output_shape_and_softmax(num_classes):
    model = build_unet(num_classes, input_shape=(64, 64, 1))
    x = np.random.default_rng(0).uniform(0, 255, size=(2, 64, 64, 1)).astype("float32")
    y = model.predict(x, verbose=0)
    assert y.shape == (2, 64, 64, num_classes)
    assert np.allclose(y.sum(axis=-1), 1.0, atol=1e-5)


@pytest.mark.parametrize("num_classes, total", [(5, 1_946_773), (4, 1_946_756)])
def test_parameter_count_matches_original(num_classes, total):
    model = build_unet(num_classes)
    assert model.count_params() == total
    non_trainable = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
    assert non_trainable == 2_944


def test_initialization_is_fixed_like_original():
    a = build_unet(4, input_shape=(32, 32, 1))
    b = build_unet(4, input_shape=(32, 32, 1))
    assert np.array_equal(a.layers[1].get_weights()[0], b.layers[1].get_weights()[0])