"""Testes das configurações de experimento."""

from pathlib import Path

import pytest

from segdoc.config import load_config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


def write(tmp_path, text):
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_repository_configs_are_valid(path):
    cfg = load_config(path)
    assert cfg["name"] == path.stem


def test_there_are_four_experiments():
    assert [p.stem for p in CONFIGS] == ["t1_4cls_noaug", "t2_4cls_aug", "t3_5cls_noaug", "t4_5cls_aug"]


def test_values_match_original_notebook():
    cfg = load_config(CONFIGS[1])   # t2
    assert cfg["class_weights"] == [0.5, 2.5, 3.0, 6.0]
    assert (cfg["batch_size"], cfg["epochs"], cfg["learning_rate"]) == (2, 250, 1e-4)
    assert cfg["early_stopping_patience"] == 24
    assert cfg["lr_plateau"] == {"factor": 0.5, "patience": 10, "min_lr": 1e-7}


def test_scientific_notation_without_dot_is_rejected(tmp_path):
    text = CONFIGS[0].read_text(encoding="utf-8").replace("1.0e-4", "1e-4")
    with pytest.raises(TypeError, match="learning_rate"):
        load_config(write(tmp_path, text))


def test_typo_in_key_is_rejected(tmp_path):
    text = CONFIGS[0].read_text(encoding="utf-8").replace("augmentation:", "augmentaton:")
    with pytest.raises(ValueError, match="desconhecidas"):
        load_config(write(tmp_path, text))


def test_weights_must_match_num_classes(tmp_path):
    text = CONFIGS[0].read_text(encoding="utf-8").replace("num_classes: 4", "num_classes: 5")
    with pytest.raises(ValueError, match="class_weights"):
        load_config(write(tmp_path, text))