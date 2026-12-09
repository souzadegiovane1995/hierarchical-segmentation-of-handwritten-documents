"""Imagens sintéticas de texto para os testes de linhas e palavras (sem dados reais)."""

import cv2
import numpy as np

SENTENCES = [
    "Aos vinte dias do mes de marco",
    "de mil novecentos e quarenta e cinco",
    "nesta Paroquia foi batizada",
    "filha legitima de Antonio e Maria",
]


def text_region(n_lines: int = 4, width: int = 1200, line_height: int = 70,
                seed: int = 0, irregular_mask: bool = False) -> np.ndarray:
    """Região RGBA parecida com a saída de segdoc.infer: texto escuro em fundo claro e ruidoso."""
    rng = np.random.default_rng(seed)
    height = line_height * n_lines + 40
    gray = np.full((height, width), 225, dtype=np.uint8)
    gray += rng.integers(0, 20, size=gray.shape, dtype=np.uint8)          # papel com textura
    gray = (gray * np.linspace(0.9, 1.0, width)[None, :]).astype(np.uint8)  # iluminação irregular
    for k in range(n_lines):
        y = 50 + k * line_height + int(rng.integers(-5, 6))
        cv2.putText(gray, SENTENCES[k % len(SENTENCES)], (20, y),
                    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, 40, 3, cv2.LINE_AA)

    mask = np.full((height, width), 255, dtype=np.uint8)
    if irregular_mask:
        cv2.rectangle(mask, (width - 200, 0), (width, height // 3), 0, -1)  # canto recortado
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    rgb[mask == 0] = 0
    rgba = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
    rgba[:, :, 3] = mask
    return rgba
