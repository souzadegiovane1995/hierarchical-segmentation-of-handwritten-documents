"""Executa o pipeline completo (regiões -> linhas -> palavras) nas imagens de teste.

Porte da execução das células 12 e 27-28 do notebook original. Por padrão usa o
modelo da execução com IoU de teste mediano da configuração (critério da dissertação).

Uso (no Colab, numa linha só):
    python scripts/run_pipeline.py --runs-dir /content/drive/MyDrive/segdoc_runs --config t2_4cls_aug --dataset-dir /content/drive/MyDrive/Arquivos_Colab/dataset --output-dir /content/drive/MyDrive/segdoc_pipeline

Para escolher o modelo manualmente, use --run-dir <pasta de uma execução> no lugar de --runs-dir/--config.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from skimage.transform import resize

from segdoc.aggregate import load_runs, median_run
from segdoc.classes import CLASS_COLORS, CLASS_NAMES
from segdoc.config import load_config
from segdoc.infer import segment_regions
from segdoc.lines import segment_lines
from segdoc.model import build_unet
from segdoc.words import segment_words

# Visualização das palavras (célula 22 do original)
WORD_HEIGHT = 60
BORDER = 1
BORDER_RGB = (255, 0, 0)
PADDING = 220


def overlay(gray: np.ndarray, classes: np.ndarray, regions: dict, num_classes: int) -> np.ndarray:
    """Imagem com a máscara prevista (50%) e as regiões numeradas. Retorna BGR."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255
    colors = np.zeros_like(rgb)
    for class_id, name in enumerate(CLASS_NAMES[num_classes]):
        colors[classes == class_id] = np.array(CLASS_COLORS[name]) / 255
    out = cv2.cvtColor(((0.5 * rgb + 0.5 * colors) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    for name, items in regions.items():
        for k, region in enumerate(items):
            x, y, w, h = region["bbox"]
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 0), 6)
            cv2.putText(out, f"{name} {k}", (x + 10, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)
    return out


def word_tile(word: np.ndarray) -> np.ndarray:
    """Palavra com altura fixa e borda vermelha (redimensionar_com_borda do original). RGB."""
    h, w = word.shape[:2]
    resized = resize(word, (WORD_HEIGHT, max(1, int(w * (WORD_HEIGHT / h)))), preserve_range=True).astype(np.uint8)
    rgb = np.stack([resized] * 3, axis=-1) if resized.ndim == 2 else resized
    tile = np.zeros((rgb.shape[0] + 2 * BORDER, rgb.shape[1] + 2 * BORDER, 3), dtype=np.uint8)
    tile[:, :] = BORDER_RGB
    tile[BORDER:-BORDER, BORDER:-BORDER] = rgb
    return tile


def words_sheet(words_per_line: list[list[np.ndarray]]) -> np.ndarray | None:
    """Uma faixa por linha com as palavras lado a lado (salvar_doc do original). BGR."""
    strips = [np.hstack([word_tile(w) for w in words]) for words in words_per_line if words]
    if not strips:
        return None
    width = max(s.shape[1] for s in strips)
    padded = [np.hstack([s, np.full((s.shape[0], width - s.shape[1], 3), PADDING, np.uint8)])
              if s.shape[1] < width else s for s in strips]
    return cv2.cvtColor(np.vstack(padded), cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline completo nas imagens de teste.")
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--config", default="t2_4cls_aug")
    parser.add_argument("--run-dir", type=Path, help="pasta de uma execução específica")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.run_dir:
        run_dir = args.run_dir
    elif args.runs_dir:
        run_dir = Path(median_run(load_runs(args.runs_dir), args.config)["run_dir"])
    else:
        parser.error("informe --run-dir ou --runs-dir")

    cfg = load_config(run_dir / "config.yaml")
    size = cfg["image_size"]
    model = build_unet(cfg["num_classes"], (size, size, 1), init_seed=cfg["init_seed"])
    model.load_weights(run_dir / "best.weights.h5")   # só inferência: sem compilar
    print(f"Modelo: {run_dir.name}")

    out = args.output_dir / f"{run_dir.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    images_dir = args.dataset_dir / f"{cfg['num_classes']}classes" / "Test" / "images"
    summary = {"model_run": str(run_dir), "images": []}

    for idx, path in enumerate(sorted(images_dir.glob("*.jpg"))):
        img_dir = out / f"{idx:02d}_{path.stem}"
        img_dir.mkdir(parents=True)
        result = segment_regions(model, path, cfg["image_size"])
        regions = result["regions"]
        cv2.imwrite(str(img_dir / "overlay.png"),
                    overlay(result["gray"], result["classes"], regions, cfg["num_classes"]))
        for name, items in regions.items():
            for k, region in enumerate(items):
                cv2.imwrite(str(img_dir / f"{name}_{k}.png"), cv2.cvtColor(region["rgba"], cv2.COLOR_RGBA2BGRA))

        entry = {"index": idx, "image": path.name,
                 "regions": {name: len(items) for name, items in regions.items()}, "dc": []}

        for k, region in enumerate(regions["dc"]):
            try:
                lines, viz = segment_lines(region["rgba"])
            except Exception as error:                     # como no original: segue para a próxima
                print(f"  ✗ linhas [{idx}][{k}]: {error}")
                continue
            cv2.imwrite(str(img_dir / f"seams_dc_{k}.png"), viz)

            words_per_line = []
            for line in lines:
                try:
                    words_per_line.append(segment_words(line))
                except Exception:
                    words_per_line.append([])
            sheet = words_sheet(words_per_line)
            if sheet is not None:
                cv2.imwrite(str(img_dir / f"palavras_dc_{k}.png"), sheet)

            counts = [len(w) for w in words_per_line]
            entry["dc"].append({"region": k, "bbox": region["bbox"], "lines": len(lines), "words_per_line": counts})
            print(f"✓ [{idx}] {path.name} dc {k}: {len(lines)} linhas, {sum(counts)} palavras")

        summary["images"].append(entry)

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nResultados em {out}")


if __name__ == "__main__":
    main()
