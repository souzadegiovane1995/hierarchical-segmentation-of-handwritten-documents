"""Monta a Tabela 9 a partir das execuções e compara com a dissertação.

Uso (no Colab):
    python scripts/aggregate_results.py --runs-dir /content/drive/MyDrive/segdoc_runs
"""

import argparse
from pathlib import Path

from segdoc.aggregate import load_runs, mean_confusion, table9
from segdoc.classes import CLASS_NAMES

METRICS = ["dice_val", "iou_val", "dice_test", "iou_test"]

# Tabela 9 da dissertação: (média, desvio) na ordem de METRICS
DISSERTATION = {
    "t1_4cls_noaug": [(0.8930, 0.007), (0.8186, 0.010), (0.8904, 0.008), (0.8148, 0.012)],
    "t2_4cls_aug":   [(0.8714, 0.028), (0.7955, 0.037), (0.8952, 0.003), (0.8217, 0.004)],
    "t3_5cls_noaug": [(0.7635, 0.160), (0.6873, 0.151), (0.7533, 0.148), (0.6743, 0.133)],
    "t4_5cls_aug":   [(0.8312, 0.019), (0.7394, 0.023), (0.8635, 0.007), (0.7733, 0.010)],
}


def fmt(mean_std) -> str:
    return f"{mean_std[0]:.4f} ± {mean_std[1]:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Agrega as execuções e compara com a Tabela 9.")
    parser.add_argument("--runs-dir", type=Path, required=True)
    args = parser.parse_args()

    runs = load_runs(args.runs_dir)
    lines = [
        f"# Resultados da v0 ({len(runs)} execuções)",
        "",
        "| Config | Execuções | Métrica | Dissertação | Reimplementação | Diferença |",
        "|---|---|---|---|---|---|",
    ]
    for row in table9(runs):
        ref = DISSERTATION.get(row["config"])
        for i, metric in enumerate(METRICS):
            ours = row[metric]
            ref_cell = fmt(ref[i]) if ref else "—"
            diff = f"{ours[0] - ref[i][0]:+.4f}" if ref else "—"
            lines.append(f"| {row['config']} | {len(row['seeds'])} | {metric} | {ref_cell} | {fmt(ours)} | {diff} |")

    differ = [
        f"{r['config']} seed {r['seed']}" for r in runs
        if abs(r["test_final_model"]["iou"] - r["test_best_checkpoint"]["iou"]) > 1e-6
    ]
    lines += ["", f"Execuções em que o teste com o modelo final difere do melhor checkpoint: {differ or 'nenhuma'}"]

    for config in sorted({r["config"] for r in runs}):
        mean, std = mean_confusion(runs, config)
        names = [n.upper() for n in CLASS_NAMES[len(mean)]]
        lines += [
            "",
            f"## Matriz de confusão média (%) — {config} (linha = real, coluna = prevista)",
            "",
            "| | " + " | ".join(names) + " |",
            "|---" * (len(names) + 1) + "|",
        ]
        for i, name in enumerate(names):
            cells = " | ".join(f"{mean[i, j]:.1f} ± {std[i, j]:.1f}" for j in range(len(names)))
            lines.append(f"| {name} | {cells} |")

    text = "\n".join(lines)
    print(text)
    (args.runs_dir / "summary.md").write_text(text, encoding="utf-8")
    print(f"\nSalvo em {args.runs_dir / 'summary.md'}")


if __name__ == "__main__":
    main()