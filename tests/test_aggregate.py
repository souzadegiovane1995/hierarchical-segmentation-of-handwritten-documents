"""Testes da agregação de resultados."""

import json

import numpy as np
import pytest

from segdoc.aggregate import load_runs, mean_confusion, median_run, table9


def write_run(root, folder, config, seed, iou_test, cm=((9, 1), (0, 10))):
    run = {
        "config": config, "seed": seed,
        "val": {"dice": 0.8, "iou": 0.7},
        "test_final_model": {"dice": 0.9, "iou": iou_test, "confusion_matrix": [list(r) for r in cm]},
    }
    (root / folder).mkdir()
    (root / folder / "results.json").write_text(json.dumps(run), encoding="utf-8")


def test_latest_run_wins(tmp_path):
    write_run(tmp_path, "t1_seed42_20261201_100000", "t1", 42, iou_test=0.1)
    write_run(tmp_path, "t1_seed42_20261208_100000", "t1", 42, iou_test=0.9)
    runs = load_runs(tmp_path)
    assert len(runs) == 1 and runs[0]["test_final_model"]["iou"] == 0.9


def test_table9_mean_and_std(tmp_path):
    for seed, iou in [(42, 0.80), (7, 0.82), (123, 0.84)]:
        write_run(tmp_path, f"t2_seed{seed}_20261208_100000", "t2", seed, iou)
    [row] = table9(load_runs(tmp_path))
    assert row["seeds"] == [7, 42, 123]
    mean, std = row["iou_test"]
    assert mean == pytest.approx(0.82)
    assert std == pytest.approx(0.02)          # desvio amostral de 0.80, 0.82, 0.84


def test_mean_confusion_in_percent(tmp_path):
    write_run(tmp_path, "t1_seed42_20261208_100000", "t1", 42, 0.8, cm=((9, 1), (0, 10)))
    write_run(tmp_path, "t1_seed7_20261208_100000", "t1", 7, 0.8, cm=((7, 3), (0, 10)))
    mean, std = mean_confusion(load_runs(tmp_path), "t1")
    assert np.allclose(mean, [[80, 20], [0, 100]], atol=1e-3)
    assert std[0, 0] == pytest.approx(np.std([90, 70], ddof=1), abs=1e-3)


def test_median_run(tmp_path):
    for seed, iou in [(42, 0.82), (7, 0.80), (123, 0.84)]:
        write_run(tmp_path, f"t2_seed{seed}_20261208_100000", "t2", seed, iou)
    assert median_run(load_runs(tmp_path), "t2")["seed"] == 42
    with pytest.raises(ValueError):
        median_run(load_runs(tmp_path), "t9")
