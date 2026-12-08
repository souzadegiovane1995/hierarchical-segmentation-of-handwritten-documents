"""Teste de integração do treino com um dataset sintético minúsculo."""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("tensorflow")
from segdoc.config import load_config  # noqa: E402
from segdoc.data import class_to_mask  # noqa: E402
from segdoc.train import run_experiment  # noqa: E402

from test_config import CONFIGS  # noqa: E402


def make_dataset(root, n_train=6, n_test=2, size=40):
    rng = np.random.default_rng(0)
    for subset, n in [("Training", n_train), ("Test", n_test)]:
        images = root / "4classes" / subset / "images"
        masks = root / "4classes" / subset / "masks"
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        for i in range(n):
            Image.fromarray(rng.integers(0, 256, (size, size), dtype=np.uint8)).save(images / f"X ({i}).jpg")
            index = np.zeros((size, size), dtype=np.uint8)
            index[5:15, :] = 1
            index[18:22, :] = 2
            index[25:, :] = 3
            Image.fromarray(class_to_mask(index, 4)).save(masks / f"X ({i})M.png")


def test_run_experiment_end_to_end(tmp_path):
    make_dataset(tmp_path / "dataset")
    cfg = load_config(CONFIGS[1])                      # t2: 4 classes, com augmentation
    cfg.update(image_size=32, epochs=2)

    results = run_experiment(cfg, tmp_path / "dataset", seed=42, run_dir=tmp_path / "run", verbose=0)

    assert results["epochs_run"] == 2
    assert results["best_epoch"] in (1, 2)
    assert {"loss", "dice", "iou", "iou_NM"} <= set(results["val"])
    for key in ("test_final_model", "test_best_checkpoint"):
        cm = np.array(results[key]["confusion_matrix"])
        assert cm.shape == (4, 4) and cm.sum() == 2 * 32 * 32
    assert (tmp_path / "run" / "best.weights.h5").exists()
    assert (tmp_path / "run" / "history.csv").exists()