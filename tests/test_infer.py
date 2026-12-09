"""Testes da inferência e extração de regiões (sem TensorFlow: modelo falso)."""

import cv2
import numpy as np

from segdoc.infer import extract_regions, postprocess_mask, predict_classes, read_bgra, segment_regions


class FakeModel:
    """Prevê a classe 3 (dc) na metade de baixo e 0 no resto, em 512×512."""
    def predict(self, x, verbose=0):
        probs = np.zeros((1, 512, 512, 4), dtype=np.float32)
        probs[0, :256, :, 0] = 1
        probs[0, 256:, :, 3] = 1
        return probs


def test_predict_classes_returns_original_resolution():
    classes = predict_classes(FakeModel(), np.zeros((300, 400), dtype=np.uint8))
    assert classes.shape == (300, 400)
    assert classes[0, 0] == 0 and classes[-1, -1] == 3


def test_postprocess_closes_small_gaps():
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[50:150, 50:95] = 1
    mask[50:150, 105:150] = 1                     # fenda de 10 px no meio
    out = postprocess_mask(mask)
    assert out[100, 100] == 1                     # a fenda foi fechada
    assert set(np.unique(out)) <= {0, 1}


def test_extract_regions_filters_small_components():
    rgb = np.full((200, 200, 3), 128, dtype=np.uint8)
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[10:110, 10:110] = 1                      # área 10000: fica
    mask[150:160, 150:160] = 1                    # área 100: sai
    regions = extract_regions(rgb, mask, min_area=5000)
    assert len(regions) == 1
    assert regions[0]["bbox"] == (10, 10, 100, 100)
    assert regions[0]["rgba"].shape == (100, 100, 4)
    assert regions[0]["rgba"][..., 3].min() == 255


def test_read_bgra_always_has_four_channels(tmp_path):
    cv2.imwrite(str(tmp_path / "g.png"), np.zeros((5, 5), dtype=np.uint8))
    cv2.imwrite(str(tmp_path / "c.png"), np.zeros((5, 5, 3), dtype=np.uint8))
    assert read_bgra(tmp_path / "g.png").shape == (5, 5, 4)
    assert read_bgra(tmp_path / "c.png").shape == (5, 5, 4)


def test_segment_regions_end_to_end(tmp_path):
    path = tmp_path / "doc.jpg"
    cv2.imwrite(str(path), np.full((600, 800, 3), 200, dtype=np.uint8))
    result = segment_regions(FakeModel(), path)
    assert result["classes"].shape == result["gray"].shape == (600, 800)
    assert len(result["regions"]["dc"]) == 1
    assert result["regions"]["nm"] == [] and result["regions"]["rg"] == []
