"""Verifica o dataset de segmentação e imprime um relatório.

Uso:
    python scripts/check_dataset.py --dataset-dir /content/drive/MyDrive/Arquivos_Colab/dataset
"""

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

from segdoc.classes import CLASS_COLORS, CLASS_NAMES
from segdoc.dataset_check import (
    IMAGE_EXT,
    color_counts,
    exif_orientation,
    pair_files,
    sizes_match,
    unexpected_colors,
)

CONFIGS = {"4classes": 4, "5classes": 5}
SUBSETS = ["Training", "Test"]


def check_subset(subset_dir: Path, num_classes: int):
    """Verifica um subconjunto. Retorna (problemas, pixels_por_classe)."""
    images_dir, masks_dir = subset_dir / "images", subset_dir / "masks"
    pairs, missing, orphans = pair_files(images_dir, masks_dir)

    problems = [f"imagem sem máscara: {name}" for name in missing]
    problems += [f"arquivo sem imagem em masks/: {name}" for name in orphans]

    names = CLASS_NAMES[num_classes]
    class_pixels = dict.fromkeys(names, 0)

    desc = f"{subset_dir.parent.name}/{subset_dir.name}"
    for image_name, mask_name in tqdm(pairs, desc=desc, leave=False):
        image_path, mask_path = images_dir / image_name, masks_dir / mask_name

        if not sizes_match(image_path, mask_path):
            problems.append(f"tamanho da máscara difere da imagem: {image_name}")

        orientation = exif_orientation(image_path)
        if orientation != 1:
            problems.append(f"orientação EXIF = {orientation}: {image_name}")

        counts = color_counts(mask_path)
        for name in names:
            class_pixels[name] += counts.get(CLASS_COLORS[name], 0)

        extra = unexpected_colors(counts, num_classes)
        if extra:
            total = sum(counts.values())
            extra_px = sum(extra.values())
            top = sorted(extra.items(), key=lambda item: item[1], reverse=True)[:3]
            problems.append(
                f"{len(extra)} cor(es) fora do mapa em {mask_name}: "
                f"{extra_px} px ({100 * extra_px / total:.3f}%); principais: {top}"
            )

    return problems, class_pixels


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifica imagens e máscaras do dataset.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    args = parser.parse_args()

    n_problems = 0

    for config, num_classes in CONFIGS.items():
        for subset in SUBSETS:
            problems, class_pixels = check_subset(args.dataset_dir / config / subset, num_classes)
            n_problems += len(problems)

            total = max(sum(class_pixels.values()), 1)
            distribution = "  ".join(f"{n}={100 * c / total:.1f}%" for n, c in class_pixels.items())
            print(f"\n== {config}/{subset} ==")
            print(f"  distribuição de classes: {distribution}")
            for problem in problems:
                print(f"  PROBLEMA  {problem}")
            if not problems:
                print("  OK")

    print("\n== consistência de nomes 4classes x 5classes ==")
    for subset in SUBSETS:
        names = [
            sorted(p.name for p in (args.dataset_dir / config / subset / "images").glob(f"*{IMAGE_EXT}"))
            for config in CONFIGS
        ]
        if names[0] == names[1]:
            print(f"  {subset}: OK ({len(names[0])} imagens)")
        else:
            n_problems += 1
            print(f"  PROBLEMA  {subset}: diferem em {sorted(set(names[0]) ^ set(names[1]))}")

    print(f"\nTotal de problemas: {n_problems}")
    return 1 if n_problems else 0


if __name__ == "__main__":
    sys.exit(main())