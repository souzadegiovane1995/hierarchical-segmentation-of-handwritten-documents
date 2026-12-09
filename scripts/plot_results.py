"""Gera os gráficos de todas as execuções em <runs-dir>/plots/.

Uso (no Colab):
    python scripts/plot_results.py --runs-dir /content/drive/MyDrive/segdoc_runs
"""

import argparse
from pathlib import Path

from segdoc.aggregate import load_runs, mean_confusion
from segdoc.classes import CLASS_NAMES
from segdoc.plots import plot_confusion, plot_curves, read_history


def main() -> None:
    parser = argparse.ArgumentParser(description="Gráficos das execuções.")
    parser.add_argument("--runs-dir", type=Path, required=True)
    args = parser.parse_args()

    out_dir = args.runs_dir / "plots"
    out_dir.mkdir(exist_ok=True)
    runs = load_runs(args.runs_dir)

    for config in sorted({r["config"] for r in runs}):
        group = [r for r in runs if r["config"] == config]
        histories = {r["seed"]: read_history(Path(r["run_dir"]) / "history.csv") for r in group}
        plot_curves(histories, f"Curvas de aprendizado — {config}", out_dir / f"curvas_{config}.png")

        mean, std = mean_confusion(runs, config)
        names = [n.upper() for n in CLASS_NAMES[len(mean)]]
        plot_confusion(mean, std, names, f"Matriz de confusão média — {config} (n={len(group)})",
                       out_dir / f"confusao_{config}.png")
        print(f"{config}: gráficos salvos")

    print(f"\nArquivos em {out_dir}")


if __name__ == "__main__":
    main()