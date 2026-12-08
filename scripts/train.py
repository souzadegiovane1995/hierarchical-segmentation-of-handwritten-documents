"""Executa um experimento da v0 e salva tudo numa pasta própria.

Uso (no Colab):
    python scripts/train.py --config configs/t2_4cls_aug.yaml --seed 42 \
        --dataset-dir /content/drive/MyDrive/Arquivos_Colab/dataset \
        --output-dir /content/drive/MyDrive/segdoc_runs
"""

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import yaml

from segdoc.config import load_config
from segdoc.train import run_experiment

ROOT = Path(__file__).resolve().parents[1]


def git_info() -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def environment() -> dict:
    import albumentations
    import cv2
    import keras
    import numpy
    import tensorflow as tf

    gpus = [
        tf.config.experimental.get_device_details(d).get("device_name", d.name)
        for d in tf.config.list_physical_devices("GPU")
    ]
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": numpy.__version__,
        "albumentations": albumentations.__version__,
        "opencv": cv2.__version__,
        "gpus": gpus,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina uma execução da v0.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / f"{cfg['name']}_seed{args.seed}_{stamp}"
    run_dir.mkdir(parents=True)

    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    meta = {"started": stamp, "git": git_info(), "environment": environment()}
    print(f"Execução: {run_dir}\nCommit: {meta['git']['commit'][:7]}{' (com alterações locais!)' if meta['git']['dirty'] else ''}")

    start = time.time()
    results = run_experiment(cfg, args.dataset_dir, args.seed, run_dir)
    meta["duration_min"] = round((time.time() - start) / 60, 2)
    results["meta"] = meta

    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nÉpocas: {results['epochs_run']} | melhor: {results['best_epoch']} | {meta['duration_min']} min")
    print(f"Validação (melhor época):  Dice {results['val']['dice']:.4f}  IoU {results['val']['iou']:.4f}")
    for key in ("test_final_model", "test_best_checkpoint"):
        t = results[key]
        print(f"Teste ({key[5:]}): Dice {t['dice']:.4f}  IoU {t['iou']:.4f}")


if __name__ == "__main__":
    main()