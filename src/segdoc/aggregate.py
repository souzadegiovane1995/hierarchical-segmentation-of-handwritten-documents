"""Agrega os results.json das execuções: Tabela 9 e matrizes de confusão médias."""

import json
from pathlib import Path

import numpy as np

from segdoc.evaluate import normalize_rows


def load_runs(runs_dir) -> list[dict]:
    """Lê todos os results.json. Se (config, seed) se repetir, fica a execução mais recente."""
    latest = {}
    # o nome da pasta termina com data e hora, então a ordem alfabética é a cronológica
    for path in sorted(Path(runs_dir).glob("*/results.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        run["run_dir"] = str(path.parent)
        latest[(run["config"], run["seed"])] = run
    return list(latest.values())


def _mean_std(values) -> tuple[float, float]:
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return float(np.mean(values)), std


def table9(runs: list[dict], test_key: str = "test_final_model") -> list[dict]:
    """Uma linha por configuração: média e desvio padrão de Dice e IoU (validação e teste)."""
    rows = []
    for config in sorted({r["config"] for r in runs}):
        group = [r for r in runs if r["config"] == config]
        rows.append({
            "config": config,
            "seeds": sorted(r["seed"] for r in group),
            "dice_val": _mean_std([r["val"]["dice"] for r in group]),
            "iou_val": _mean_std([r["val"]["iou"] for r in group]),
            "dice_test": _mean_std([r[test_key]["dice"] for r in group]),
            "iou_test": _mean_std([r[test_key]["iou"] for r in group]),
        })
    return rows


def mean_confusion(runs: list[dict], config: str, test_key: str = "test_final_model"):
    """Média e desvio, em %, das matrizes normalizadas por linha das execuções de uma configuração."""
    matrices = [normalize_rows(np.array(r[test_key]["confusion_matrix"])) * 100
                for r in runs if r["config"] == config]
    stack = np.stack(matrices)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1) if len(matrices) > 1 else np.zeros_like(stack[0])


def median_run(runs: list[dict], config: str, test_key: str = "test_final_model") -> dict:
    """Execução com o IoU de teste mediano da configuração (critério usado na dissertação
    para escolher o modelo das etapas de linhas e palavras)."""
    group = sorted((r for r in runs if r["config"] == config), key=lambda r: r[test_key]["iou"])
    if not group:
        raise ValueError(f"Nenhuma execução da configuração {config}")
    return group[(len(group) - 1) // 2]
