"""Leitura e validação das configurações de experimento (arquivos YAML em configs/)."""

from pathlib import Path

import yaml

from segdoc.classes import CLASS_NAMES

REQUIRED = {
    "name": str,
    "num_classes": int,
    "augmentation": bool,
    "class_weights": list,
    "image_size": int,
    "batch_size": int,
    "epochs": int,
    "learning_rate": float,
    "val_fraction": float,
    "init_seed": int,
    "early_stopping_patience": int,
    "lr_plateau": dict,
}
LR_PLATEAU_KEYS = {"factor", "patience", "min_lr"}


def validate(cfg: dict) -> None:
    """Levanta erro se faltar chave, sobrar chave, tipo estiver errado ou valores forem incoerentes."""
    missing = REQUIRED.keys() - cfg.keys()
    unknown = cfg.keys() - REQUIRED.keys()
    problems = []
    if missing:
        problems.append(f"Chaves faltando: {sorted(missing)}")
    if unknown:
        problems.append(f"Chaves desconhecidas (erro de digitação?): {sorted(unknown)}")
    if problems:
        raise ValueError("; ".join(problems))

    for key, expected in REQUIRED.items():
        if not isinstance(cfg[key], expected):
            raise TypeError(f"'{key}' deve ser {expected.__name__}, recebido {cfg[key]!r}")

    if cfg["num_classes"] not in CLASS_NAMES:
        raise ValueError(f"num_classes deve ser 4 ou 5, recebido {cfg['num_classes']}")
    if len(cfg["class_weights"]) != cfg["num_classes"]:
        raise ValueError(
            f"class_weights tem {len(cfg['class_weights'])} valores para {cfg['num_classes']} classes"
        )
    if set(cfg["lr_plateau"]) != LR_PLATEAU_KEYS:
        raise ValueError(f"lr_plateau deve ter exatamente {sorted(LR_PLATEAU_KEYS)}")


def load_config(path) -> dict:
    """Lê um YAML de experimento e valida antes de devolver."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate(cfg)
    return cfg