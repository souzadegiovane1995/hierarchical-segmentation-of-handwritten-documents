"""Segmentação de palavras (porte das células 22 e 26 do notebook original).

Linha (cinza, texto preto, fundo branco) -> binarização -> energia por transformada
de distância -> colunas vazias bloqueadas -> seams verticais com penalidade
acumulada -> consolidação dos seams -> recorte e filtros de qualidade.

Mesmo comportamento do original (verificado contra tests/reference_original.py).
Diferenças: os parâmetros viram argumentos com os valores originais como padrão,
e a etapa de contornos (etapa1_contornos), que só servia para visualização e não
alimentava as etapas seguintes, ficou de fora.
"""

import cv2
import numpy as np

# Valores da célula 22 do notebook original
DEFAULTS = {
    "sigma": 7.0,               # escala da energia de borda (transformada de distância)
    "intensity": 1.5,           # mistura borda/distância (>= 1.0 = só borda)
    "num_seams": 60,            # seams verticais por linha
    "seam_threshold": 3,        # distância média (px) para agrupar seams parecidos
    "seam_penalty": 10.0,       # penalidade somada aos pixels de um seam já usado
    "text_penalty": 1.5,        # energia atribuída aos pixels de texto
    "min_empty_cols": 30,       # largura mínima de uma região vazia bloqueada
    "area_threshold": 0.005,    # área mínima de uma palavra (fração da linha)
    "min_rows_with_text": 0.1,  # fração mínima de linhas com algum pixel preto
    "min_text_density": 0.05,   # fração mínima de pixels pretos na palavra
    "min_seams_per_cluster": 3, # descarta grupos com menos seams que isso
}


def prepare(image: np.ndarray) -> dict:
    """Cinza, binária (limiar 127) e máscara de texto (pixels pretos)."""
    img = image.copy().astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return {"original": img, "binary": binary, "text_mask": binary == 0}


def energy_map(binary: np.ndarray, sigma: float, intensity: float, text_penalty: float) -> np.ndarray:
    """Energia baixa longe do texto, alta perto dele; pixels de texto = text_penalty."""
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5).astype(np.float32)
    max_dist = dist.max()
    dist_norm = dist / max_dist if max_dist > 0 else dist.copy()
    edge = np.exp(-dist / sigma)

    if intensity >= 1.0:
        energy = edge
    elif intensity <= 0.0:
        energy = 1.0 - dist_norm
    else:
        energy = intensity * edge + (1.0 - intensity) * (1.0 - dist_norm)

    energy[binary == 0] = text_penalty
    return energy


def blocked_columns(binary: np.ndarray, min_empty_cols: int) -> np.ndarray:
    """Colunas dentro de faixas sem texto com largura >= min_empty_cols."""
    is_empty = np.sum((binary == 0).astype(np.uint8), axis=0) == 0
    cols = len(is_empty)
    blocked = np.zeros(cols, dtype=bool)
    start = None
    for i, empty in enumerate(is_empty):
        if empty and start is None:
            start = i
        elif not empty and start is not None:
            if i - start >= min_empty_cols:
                blocked[start:i] = True
            start = None
    if start is not None and cols - start >= min_empty_cols:
        blocked[start:cols] = True
    return blocked


def vertical_seam(energy: np.ndarray, blocked: np.ndarray) -> list[tuple[int, int]]:
    """Seam vertical de menor energia que não passa por colunas bloqueadas."""
    rows, cols = energy.shape
    M = np.zeros_like(energy, dtype=np.float32)
    M[0] = energy[0]
    backtrack = np.zeros_like(energy, dtype=np.int32)
    valid = ~blocked

    for i in range(1, rows):
        left = np.roll(M[i - 1], 1)
        left[0] = np.inf
        up = M[i - 1]
        right = np.roll(M[i - 1], -1)
        right[-1] = np.inf

        candidates = np.stack([left, up, right])
        min_vals = np.min(candidates, axis=0)
        min_idx = np.argmin(candidates, axis=0)

        min_vals[~valid] = np.inf
        M[i] = energy[i] + min_vals
        backtrack[i] = min_idx - 1
        M[i, ~valid] = np.inf

    j = np.argmin(M[-1])
    seam = []
    for i in range(rows - 1, -1, -1):
        seam.append((i, j))
        new_j = j + backtrack[i, j]
        j = new_j if 0 <= new_j < cols else j
    return seam[::-1]


def find_seams(energy: np.ndarray, blocked: np.ndarray, num_seams: int, seam_penalty: float) -> list:
    """num_seams seams verticais; cada pixel usado recebe seam_penalty para o próximo."""
    energy = energy.copy()
    seams = []
    for _ in range(num_seams):
        seam = vertical_seam(energy, blocked)
        seams.append(seam)
        for i, j in seam:
            energy[i, j] += seam_penalty
    return seams


def consolidate_seams(seams: list, text_mask: np.ndarray, seam_threshold: float,
                      min_seams_per_cluster: int) -> list:
    """Remove seams que cruzam texto, agrupa os parecidos e descarta redundantes."""
    # 1. Seams que não cruzam nenhum pixel de texto
    valid = [s for s in seams
             if not np.any(text_mask[np.arange(len(s)), np.array([j for _, j in s])])]

    # 2. Agrupamento por distância média
    clusters = []
    for vec in (np.array([j for _, j in s]) for s in valid):
        for cluster in clusters:
            if np.mean(np.abs(vec - cluster[0])) < seam_threshold:
                cluster.append(vec)
                break
        else:
            clusters.append([vec])

    merged = []
    for cluster in clusters:
        if len(cluster) < min_seams_per_cluster:
            continue
        avg = np.mean(cluster, axis=0).astype(int)
        merged.append([(i, avg[i]) for i in range(len(avg))])

    # 3. Entre dois seams vizinhos sem texto no meio, fica só o segundo
    merged.sort(key=lambda s: s[0][1])
    h = len(text_mask)
    final = []
    i = 0
    while i < len(merged):
        if i + 1 < len(merged):
            s1, s2 = merged[i], merged[i + 1]
            col1 = np.array([s1[r][1] if r < len(s1) else s1[-1][1] for r in range(h)])
            col2 = np.array([s2[r][1] if r < len(s2) else s2[-1][1] for r in range(h)])
            col1, col2 = np.minimum(col1, col2), np.maximum(col1, col2)
            if not any(np.any(text_mask[r, col1[r] + 1:col2[r]]) for r in range(h)):
                i += 1
                continue
        final.append(merged[i])
        i += 1
    return final


def extract_words(img: np.ndarray, seams: list, area_threshold: float,
                  min_rows_with_text: float, min_text_density: float) -> list[np.ndarray]:
    """Recorta as palavras entre seams consecutivos e aplica os filtros de qualidade."""
    h, w = img.shape[:2]
    ordered = sorted(seams, key=lambda s: np.mean([j for _, j in s]))
    left_edge = [(i, 0) for i in range(h)]
    right_edge = [(i, w - 1) for i in range(h)]
    bounds = [left_edge] + ordered + [right_edge]

    words = []
    for seam_left, seam_right in zip(bounds[:-1], bounds[1:]):
        left_map, right_map = {}, {}
        for i, j in seam_left:
            left_map[i] = max(left_map.get(i, 0), j)
        for i, j in seam_right:
            right_map[i] = min(right_map.get(i, w - 1), j)

        mask = np.zeros((h, w), dtype=np.uint8)
        xs_min, xs_max = w, 0
        for i in range(h):
            if i in left_map and i in right_map:
                x1, x2 = left_map[i], right_map[i]
                if x2 > x1:
                    mask[i, x1:x2] = 1
                    xs_min, xs_max = min(xs_min, x1), max(xs_max, x2)
        if xs_max <= xs_min:
            continue

        word = np.ones_like(img) * 255
        for i in range(h):
            cols = np.where(mask[i] == 1)[0]
            if len(cols) > 0:
                word[i, cols.min():cols.max()] = img[i, cols.min():cols.max()]
        crop = word[:, xs_min:xs_max]

        if (xs_max - xs_min) * h < area_threshold * (h * w):
            continue
        if np.sum(np.any(crop == 0, axis=1)) / h < min_rows_with_text:
            continue
        if np.sum(crop == 0) / crop.size < min_text_density:
            continue
        words.append(crop)
    return words


def segment_words(line: np.ndarray, **params) -> list[np.ndarray]:
    """Pipeline completo de palavras de uma linha. Parâmetros opcionais: ver DEFAULTS."""
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Parâmetros desconhecidos: {sorted(unknown)}")
    p = {**DEFAULTS, **params}

    data = prepare(line)
    energy = energy_map(data["binary"], p["sigma"], p["intensity"], p["text_penalty"])
    blocked = blocked_columns(data["binary"], p["min_empty_cols"])
    seams = find_seams(energy, blocked, p["num_seams"], p["seam_penalty"])
    final = consolidate_seams(seams, data["text_mask"], p["seam_threshold"], p["min_seams_per_cluster"])
    return extract_words(data["original"], final, p["area_threshold"],
                         p["min_rows_with_text"], p["min_text_density"])
