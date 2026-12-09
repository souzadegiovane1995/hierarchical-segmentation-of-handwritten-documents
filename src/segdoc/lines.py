"""Segmentação de linhas de texto (porte das células 22, 24 e 25 do notebook original).

Região RGBA (saída de segdoc.infer) -> redimensionamento para 850 px de largura ->
binarização adaptativa (parâmetros estimados por região) -> perfil de projeção
horizontal (HPP) e picos -> seam horizontal de menor energia entre picos
consecutivos -> recorte das linhas entre seams.

Mesmo comportamento do original (verificado contra tests/reference_original.py).
Diferenças: os parâmetros viram argumentos com os valores originais como padrão,
os prints de diagnóstico saíram, e o seam horizontal foi vetorizado.
"""

import cv2
import numpy as np
from scipy.signal import find_peaks
from skimage.filters import sobel

# Valores da célula 22 do notebook original
TARGET_WIDTH = 850          # largura de trabalho (px)
HPP_SIGMA = 7               # suavização gaussiana do HPP
MIN_LINE_DISTANCE = 30      # distância mínima entre picos (px)
HPP_THRESHOLD = 0.5         # altura mínima dos picos, como fração da média do HPP
BORDER_THICKNESS = 6        # espessura da borda da máscara apagada da binarização
CENTER_PENALTY = 0.3        # peso da penalidade que puxa o seam para o meio do intervalo


def gaussian_1d(data: np.ndarray, sigma: float = 5) -> np.ndarray:
    """Suavização gaussiana 1D com OpenCV (kernel de 6·sigma, ímpar)."""
    ksize = int(6 * sigma)
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(data.reshape(-1, 1), (1, ksize), sigma).flatten()


def estimate_binarization_params(gray: np.ndarray) -> tuple[int, int, int]:
    """(kernel do medianBlur, block_size e C do adaptiveThreshold) estimados pela região."""
    noise = cv2.Laplacian(gray, cv2.CV_64F).var()
    kernel_blur = 5 if noise >= 3000 else 3

    strong = cv2.GaussianBlur(gray, (51, 51), 0).astype(np.float32)
    weak = cv2.GaussianBlur(gray, (11, 11), 0).astype(np.float32)
    variation = np.std(strong - weak)
    block_size = 21 if variation < 5 else 31 if variation < 12 else 41

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_smooth = cv2.GaussianBlur(hist.reshape(-1, 1), (1, 15), 0).flatten()
    background_peak = np.argmax(hist_smooth[128:]) + 128
    text_mean = np.average(np.arange(128), weights=hist_smooth[:128] + 1e-5)
    contrast = background_peak - text_mean
    C = 5 if contrast < 50 else 8 if contrast < 100 else 10

    return kernel_blur, block_size, C


def horizontal_seam(energy: np.ndarray) -> np.ndarray:
    """Seam horizontal de menor energia: uma linha (y) por coluna (x).

    Programação dinâmica da esquerda para a direita. O original percorria cada
    pixel com dois laços Python; aqui cada coluna é processada de uma vez, com
    as mesmas somas na mesma ordem (resultado idêntico).
    """
    rows, cols = energy.shape
    cost = energy.copy()
    for j in range(1, cols):
        prev = cost[:, j - 1]
        up = np.concatenate(([np.inf], prev[:-1]))     # vizinho i-1
        down = np.concatenate((prev[1:], [np.inf]))    # vizinho i+1
        cost[:, j] += np.minimum(np.minimum(up, prev), down)

    seam = np.zeros(cols, dtype=np.int32)
    seam[cols - 1] = np.argmin(cost[:, cols - 1])
    for j in range(cols - 2, -1, -1):
        prev_y = seam[j + 1]
        start = max(prev_y - 1, 0)
        seam[j] = start + np.argmin(cost[start:min(prev_y + 2, rows), j])
    return seam


def binarize_region(region_rgba: np.ndarray, target_width: int = TARGET_WIDTH,
                    border_thickness: int = BORDER_THICKNESS):
    """Redimensiona e binariza a região. Retorna (binária invertida: texto=255, máscara)."""
    rgb = region_rgba[:, :, :3]
    mask = (region_rgba[:, :, 3] > 0).astype(np.uint8)

    h, w = rgb.shape[:2]
    height = int(h * (target_width / float(w)))
    rgb = cv2.resize(rgb, (target_width, height), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (target_width, height), interpolation=cv2.INTER_NEAREST)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel_blur, block_size, C = estimate_binarization_params(gray)
    binary_inv = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, kernel_blur), 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, C,
    )

    # Apaga a faixa junto ao contorno da máscara (artefatos de borda) e o que está fora dela
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    border = np.zeros_like(mask)
    cv2.drawContours(border, contours, -1, 1, thickness=border_thickness)
    binary_inv[border == 1] = 0
    return binary_inv * mask, mask


def find_line_peaks(binary_inv: np.ndarray, sigma: float = HPP_SIGMA,
                    min_distance: int = MIN_LINE_DISTANCE, threshold: float = HPP_THRESHOLD):
    """HPP suavizado e picos (centros prováveis das linhas), em ordem crescente."""
    hpp = gaussian_1d(np.sum(binary_inv.astype(np.float32), axis=1), sigma=sigma)
    peaks, _ = find_peaks(hpp, height=np.mean(hpp) * threshold, distance=min_distance)
    return hpp, np.sort(peaks)


def seams_between_peaks(binary_inv: np.ndarray, peaks: np.ndarray,
                        center_penalty: float = CENTER_PENALTY) -> list[np.ndarray]:
    """Um seam horizontal entre cada par de picos consecutivos (coordenadas absolutas)."""
    seams = []
    for top, bottom in zip(peaks[:-1], peaks[1:]):
        block = binary_inv[int(top):int(bottom), :]
        if block.shape[0] < 2:
            continue
        energy = sobel(block)
        rows, cols = energy.shape
        distance = np.abs(np.linspace(0, rows - 1, rows) - rows / 2)
        penalty = (distance / (distance.max() + 1e-5)) * (energy.max() * center_penalty)
        energy += np.tile(penalty.reshape(-1, 1), (1, cols))
        seams.append(int(top) + horizontal_seam(energy))
    return seams


def cut_lines(base: np.ndarray, seams: list[np.ndarray]) -> list[np.ndarray]:
    """Recorta as linhas entre seams consecutivos (com as bordas da imagem como 1º e último)."""
    h, w = base.shape
    borders = [np.zeros(w, dtype=np.int32)] + seams + [np.full(w, h - 1, dtype=np.int32)]
    lines = []
    for upper, lower in zip(borders[:-1], borders[1:]):
        y_min, y_max = int(np.min(upper)), int(np.max(lower))
        line = np.full((y_max - y_min, w), 255, dtype=np.uint8)
        for x in range(w):
            y1, y2 = upper[x], lower[x]
            if y2 > y1:
                pixels = base[y1:y2, x]
                line[y1 - y_min:y1 - y_min + len(pixels), x] = pixels
        lines.append(line)
    return lines


def segment_lines(region_rgba: np.ndarray, target_width: int = TARGET_WIDTH,
                  hpp_sigma: float = HPP_SIGMA, min_line_distance: int = MIN_LINE_DISTANCE,
                  hpp_threshold: float = HPP_THRESHOLD):
    """Pipeline completo de linhas de uma região.

    Retorna (linhas, visualização): linhas em tons de cinza (texto preto, fundo
    branco) e uma imagem BGR com os seams desenhados em vermelho.
    """
    binary_inv, _ = binarize_region(region_rgba, target_width)
    base = cv2.bitwise_not(binary_inv)
    _, peaks = find_line_peaks(binary_inv, hpp_sigma, min_line_distance, hpp_threshold)
    seams = seams_between_peaks(binary_inv, peaks)

    viz = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    for seam in seams:
        valid = (seam >= 0) & (seam < viz.shape[0])
        viz[seam[valid], np.arange(len(seam))[valid]] = (0, 0, 255)

    return cut_lines(base, seams), viz
