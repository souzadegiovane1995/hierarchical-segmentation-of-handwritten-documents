"""Teste de fumaça dos gráficos."""

import numpy as np

from segdoc.plots import plot_confusion, plot_curves, read_history


def test_plots_are_written(tmp_path):
    csv_path = tmp_path / "history.csv"
    lines = ["epoch,dice_coef,iou,loss,val_dice_coef,val_iou,val_loss"]
    lines += [f"{e},{0.5 + e/20},{0.4 + e/20},{1 - e/10},{0.5},{0.4},{1 - e/20}" for e in range(5)]
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    history = read_history(csv_path)
    assert history["val_loss"].shape == (5,)

    plot_curves({42: history, 7: history}, "teste", tmp_path / "curvas.png")
    plot_confusion(np.eye(4) * 100, np.zeros((4, 4)), ["BG", "NM", "RG", "DC"], "teste", tmp_path / "cm.png")
    assert (tmp_path / "curvas.png").stat().st_size > 0
    assert (tmp_path / "cm.png").stat().st_size > 0