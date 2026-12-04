"""Gera splits_v0.json (divisões do notebook original) e mede o vazamento.

Uso:
    python scripts/make_splits.py
"""

import json
from pathlib import Path

from segdoc.splits import leaked_images, v0_split

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data_manifest" / "train_images.txt"
OUTPUT = ROOT / "data_manifest" / "splits_v0.json"
SEEDS = [42, 7, 123]


def main() -> None:
    names = [line.strip() for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"{len(names)} imagens de treino no manifesto\n")

    splits = {}
    for augmentation in (False, True):
        key = "aug" if augmentation else "noaug"
        splits[key] = {}
        for seed in SEEDS:
            train, val = v0_split(names, seed, augmentation)
            leaked = leaked_images(train, val)
            splits[key][str(seed)] = {"train": sorted(train), "val": sorted(val)}
            print(
                f"{key:5s} seed={seed:<3d}  treino={len(train)}  val={len(val)}  "
                f"imagens com versão na validação e no treino: {len(leaked)}"
            )
            for name in leaked:
                print(f"        {name}")

    OUTPUT.write_text(json.dumps(splits, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSalvo em {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()