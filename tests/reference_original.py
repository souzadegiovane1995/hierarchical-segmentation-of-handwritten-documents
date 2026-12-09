"""Funções ORIGINAIS do notebook da dissertação, copiadas literalmente.

Servem só de referência nos testes: as funções portadas para segdoc.lines e
segdoc.words precisam produzir exatamente as mesmas saídas. NÃO EDITAR o código
abaixo (exceto este cabeçalho e os imports), para que a referência continue fiel.

Origem: Cópia_de_Pipeline_Segmenta_2026_05_25.ipynb, células 03 (estimar_parametros_binarizacao),
22 (configuração), 24 (utilitárias), 25 (linhas) e 26 (palavras).
"""
# flake8: noqa
# fmt: off

import matplotlib
matplotlib.use("Agg")

# ================================================================
# CÉLULA 1 — CONFIGURAÇÃO GERAL
# ================================================================
# Todos os parâmetros de controle do pipeline em um único lugar.
# Altere aqui para ajustar o comportamento de todo o pipeline.

# --- Paths ---

# --- Inferência / extração de regiões ---
TAMANHO_MINIMO_REGIAO = 5000        # área mínima de componente conectado (px²)

# --- Pipeline de linhas (seam carving horizontal) ---
LARGURA_ALVO          = 850         # largura para redimensionar antes de processar
SIGMA_SUAVIZACAO_HPP  = 7           # suavização gaussiana do HPP
MIN_DIST_LINHAS       = 30          # distância mínima entre picos de linha (px)
THRESHOLD_HPP         = 0.5         # fração da média do HPP para altura mínima dos picos

# Binarização — usados como fallback se BINARIZACAO_AUTO = False
BINARIZACAO_AUTO      = True        # estima parâmetros automaticamente por região
KERNEL_MEDIAN_BLUR    = 3           # kernel do medianBlur
ADAPTIVE_BLOCK_SIZE   = 71          # tamanho do bloco do adaptiveThreshold
ADAPTIVE_C            = 3           # constante C do adaptiveThreshold

# --- Pipeline de palavras (seam carving vertical) ---
SIGMA_ENERGIA         = 7.0         # controle da matriz de energia (distance transform)
INTENSIDADE_ENERGIA   = 1.5    # mistura de energias: 1.0 = borda pura, 0.0 = distância pura
NUM_SEAMS             = 60          # número de seams verticais a detectar
THRESHOLD_SEAMS       = 3           # limiar de consolidação de seams similares (px)
PENALIDADE_SEAM       = 10.0        # penalidade aplicada a seams já utilizados
PENALIDADE_TEXTO      = 1.5         # penalidade aplicada sobre pixels de texto na energia
MIN_COLUNAS_VAZIO     = 30         # mínimo de colunas para considerar região vazia
AREA_THRESHOLD        = 0.005        # fração mínima de área para aceitar uma palavra
MIN_LINHAS_COM_TEXTO = 0.1  # fração mínima de linhas com pelo menos 1 pixel preto
MIN_DENSIDADE_TEXTO  = 0.05         # fração mínima de pixels pretos sobre a área total da palavra

MIN_SEAMS_POR_CLUSTER = 3 # ignorar seams que aparecem menos de N vezes agrupados

# --- Visualização / salvamento ---
ALTURA_PALAVRA_PX     = 60          # altura fixa ao redimensionar palavras para visualização
BORDA_PX              = 1           # espessura da borda vermelha entre palavras
COR_BORDA             = [255, 0, 0] # cor da borda (RGB)
COR_PADDING           = 220         # valor do padding lateral (cinza claro)
DPI_SALVAMENTO        = 300         # resolução ao salvar imagens finais


# ================================================================
# CÉLULA 2 — IMPORTS
# ================================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from skimage.filters import sobel
from skimage.transform import resize

def estimar_parametros_binarizacao(imagem_gray):

    # --- KERNEL_MEDIAN_BLUR ---
    laplaciano  = cv2.Laplacian(imagem_gray, cv2.CV_64F)
    nivel_ruido = laplaciano.var()

    if nivel_ruido < 1000:
        kernel_blur = 3
    elif nivel_ruido < 3000:
        kernel_blur = 3   # manuscritos históricos — manter 3 mesmo com ruído alto
    else:
        kernel_blur = 5   # só sobe para 5 em casos extremos

    # --- ADAPTIVE_BLOCK_SIZE ---
    blur_forte = cv2.GaussianBlur(imagem_gray, (51, 51), 0).astype(np.float32)
    blur_fraco = cv2.GaussianBlur(imagem_gray, (11, 11), 0).astype(np.float32)
    variacao   = np.std(blur_forte - blur_fraco)

    print(f"  variacao_iluminacao = {variacao:.1f}")

    if variacao < 5:
        block_size = 21
    elif variacao < 12:
        block_size = 31
    else:
        block_size = 41

    if block_size % 2 == 0:
        block_size += 1

    # --- ADAPTIVE_C ---
    hist       = cv2.calcHist([imagem_gray], [0], None, [256], [0, 256]).flatten()
    hist_suave = cv2.GaussianBlur(hist.reshape(-1, 1), (1, 15), 0).flatten()

    pico_fundo  = np.argmax(hist_suave[128:]) + 128
    media_texto = np.average(np.arange(128), weights=hist_suave[:128] + 1e-5)
    contraste   = pico_fundo - media_texto

    print(f"  contraste           = {contraste:.1f}")

    if contraste < 50:
        C = 5
    elif contraste < 100:
        C = 8
    else:
        C = 10

    return kernel_blur, block_size, C


# ================================================================
# CÉLULA 3 — FUNÇÕES UTILITÁRIAS
# ================================================================

def aplicar_filtro_gaussiano_1d(data, sigma=5):
    """Suavização gaussiana 1D usando OpenCV."""
    ksize = int(6 * sigma)
    if ksize % 2 == 0:
        ksize += 1
    data_2d = data.reshape(-1, 1)
    suave = cv2.GaussianBlur(data_2d, (1, ksize), sigma)
    return suave.flatten()


def redimensionar_com_borda(img, altura=ALTURA_PALAVRA_PX, borda=BORDA_PX, cor_borda=COR_BORDA):
    """
    Redimensiona imagem para altura fixa e adiciona borda colorida.
    Retorna imagem RGB com borda.
    """
    h, w = img.shape[:2]
    new_w = max(1, int(w * (altura / h)))
    img_resized = resize(img, (altura, new_w), preserve_range=True).astype(np.uint8)

    if img_resized.ndim == 2:
        img_rgb = np.stack([img_resized] * 3, axis=-1)
    else:
        img_rgb = img_resized.copy()

    h2, w2 = img_rgb.shape[:2]
    img_bordered = np.zeros((h2 + 2 * borda, w2 + 2 * borda, 3), dtype=np.uint8)
    img_bordered[:, :] = cor_borda
    img_bordered[borda:borda + h2, borda:borda + w2] = img_rgb

    return img_bordered

# ================================================================
# CÉLULA 4 — PIPELINE DE LINHAS
# ================================================================

def encontrar_seam_horizontal(energy):
    """Encontra o seam horizontal de menor energia."""
    rows, cols = energy.shape
    cost = energy.copy()

    for j in range(1, cols):
        for i in range(rows):
            prev_costs = cost[max(i - 1, 0):min(i + 2, rows), j - 1]
            cost[i, j] += np.min(prev_costs)

    seam = np.zeros(cols, dtype=np.int32)
    seam[cols - 1] = np.argmin(cost[:, cols - 1])

    for j in range(cols - 2, -1, -1):
        prev_y = seam[j + 1]
        min_area = cost[max(prev_y - 1, 0):min(prev_y + 2, rows), j]
        offset = np.argmin(min_area)
        seam[j] = max(prev_y - 1, 0) + offset

    return seam


def pipeline_linhas(imagem_rgba, plotar=False):
    """
    Segmenta uma região RGBA em linhas de texto usando HPP + Seam Carving.
    """
    # --- Redimensionamento ---
    imagem_rgb   = imagem_rgba[:, :, :3]
    mascara_orig = (imagem_rgba[:, :, 3] > 0).astype(np.uint8)

    h_orig, w_orig = imagem_rgb.shape[:2]
    proporcao    = LARGURA_ALVO / float(w_orig)
    altura_alvo  = int(h_orig * proporcao)

    img_res  = cv2.resize(imagem_rgb,   (LARGURA_ALVO, altura_alvo), interpolation=cv2.INTER_AREA)
    mascara  = cv2.resize(mascara_orig, (LARGURA_ALVO, altura_alvo), interpolation=cv2.INTER_NEAREST)

    # --- Binarização ---
    imagem_gray = cv2.cvtColor(img_res, cv2.COLOR_RGB2GRAY)

    kernel_blur, block_size, C = estimar_parametros_binarizacao(imagem_gray)

    img_blur    = cv2.medianBlur(imagem_gray, kernel_blur)
    binaria_inv = cv2.adaptiveThreshold(
        img_blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size, C
    )

    # --- Remover artefatos de borda usando contorno da máscara ---
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mascara_borda = np.zeros_like(mascara)
    cv2.drawContours(mascara_borda, contornos, -1, 1, thickness=6)
    binaria_inv[mascara_borda == 1] = 0

    # Aplicar máscara original
    binaria_inv  = binaria_inv * mascara
    imagem_base  = cv2.bitwise_not(binaria_inv)

    # --- HPP e detecção de picos ---
    hpp       = np.sum(binaria_inv.astype(np.float32), axis=1)
    hpp_suave = aplicar_filtro_gaussiano_1d(hpp, sigma=SIGMA_SUAVIZACAO_HPP)

    picos, _ = find_peaks(
        hpp_suave,
        height=np.mean(hpp_suave) * THRESHOLD_HPP,
        distance=MIN_DIST_LINHAS
    )
    picos_ordenados = np.sort(picos)

    # --- Seam Carving entre picos ---
    seams_finais = []
    imagem_viz   = cv2.cvtColor(imagem_base, cv2.COLOR_GRAY2BGR)

    for i in range(len(picos_ordenados) - 1):
        y_inicio = int(picos_ordenados[i])
        y_fim    = int(picos_ordenados[i + 1])
        bloco    = binaria_inv[y_inicio:y_fim, :]

        if bloco.shape[0] < 2:
            continue

        energia = sobel(bloco)

        rows, cols  = energia.shape
        centro      = rows / 2
        eixo_y      = np.linspace(0, rows - 1, rows)
        penalidade  = np.abs(eixo_y - centro)
        penalidade  = (penalidade / (penalidade.max() + 1e-5)) * (energia.max() * 0.3)
        energia    += np.tile(penalidade.reshape(-1, 1), (1, cols))

        seam_rel = encontrar_seam_horizontal(energia)
        seam_abs = y_inicio + seam_rel
        seams_finais.append(seam_abs)

        for x, y_abs in enumerate(seam_abs):
            if 0 <= y_abs < imagem_viz.shape[0]:
                imagem_viz[y_abs, x] = [0, 0, 255]

    # --- Extração das linhas ---
    h, w   = imagem_base.shape
    bordas = (
        [np.zeros(w, dtype=np.int32)]
        + seams_finais
        + [np.full(w, h - 1, dtype=np.int32)]
    )

    linhas_extraidas = []
    for i in range(len(bordas) - 1):
        s_sup, s_inf = bordas[i], bordas[i + 1]
        y_min, y_max = int(np.min(s_sup)), int(np.max(s_inf))
        fatia = np.full((y_max - y_min, w), 255, dtype=np.uint8)

        for x in range(w):
            y1, y2 = s_sup[x], s_inf[x]
            if y2 > y1:
                pixels = imagem_base[y1:y2, x]
                y_col  = y1 - y_min
                fatia[y_col:y_col + len(pixels), x] = pixels

        linhas_extraidas.append(fatia)

    # --- Plotagem opcional ---
    if plotar:
        plt.figure(figsize=(8, 10), facecolor='white')
        plt.plot(hpp_suave, range(len(hpp_suave)), color='blue')
        plt.scatter(hpp_suave[picos], picos, color='red')
        plt.gca().invert_yaxis()
        plt.title("Picos Detectados (HPP)")
        plt.show()

        plt.figure(figsize=(27, 18), facecolor='white')
        plt.imshow(cv2.cvtColor(imagem_viz, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

    return linhas_extraidas, imagem_viz

# ================================================================
# CÉLULA 5 — PIPELINE DE PALAVRAS
# ================================================================

def configurar_entrada(imagem, sigma=SIGMA_ENERGIA, intensidade=INTENSIDADE_ENERGIA):
    """
    Prepara a imagem de linha para o pipeline de palavras.

    Args:
        imagem: np.ndarray grayscale ou BGR
        sigma: parâmetro da matrix de energia
        intensidade: mistura de energias [0.0, 1.0]

    Returns:
        dict com imagem original, binária, máscara de texto e parâmetros
    """
    img = imagem.copy().astype(np.uint8)

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, img_bin   = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    texto_mask   = (img_bin == 0)

    return {
        'original':   img,
        'binaria':    img_bin,
        'texto_mask': texto_mask,
        'sigma':      sigma,
        'intensidade_energia': intensidade,
    }


def etapa1_contornos(entrada):
    """Detecção de contornos externos."""
    img_bin   = entrada['binaria']
    contours, hierarchy = cv2.findContours(
        255 - img_bin,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )
    img_contornos = cv2.cvtColor(img_bin, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(img_contornos, contours, -1, (0, 255, 0), 1)

    return {'contornos': contours, 'hierarchy': hierarchy, 'visualizacao': img_contornos}


def etapa2_energia(entrada):
    """
    Matriz de energia via distance transform.
    Mistura energia de borda (exp) com energia de distância conforme intensidade.
    """
    img_bin    = entrada['binaria']
    sigma      = entrada['sigma']
    intensidade = entrada['intensidade_energia']

    dist_map   = cv2.distanceTransform(img_bin, cv2.DIST_L2, 5).astype(np.float32)
    max_dist   = dist_map.max()
    dist_norm  = dist_map / max_dist if max_dist > 0 else dist_map.copy()

    borda_energy = np.exp(-dist_map / sigma)

    if intensidade >= 1.0:
        energy = borda_energy
    elif intensidade <= 0.0:
        energy = 1.0 - dist_norm
    else:
        energy = intensidade * borda_energy + (1.0 - intensidade) * (1.0 - dist_norm)

    energy[img_bin == 0] = PENALIDADE_TEXTO

    return {
        'dist_map':     dist_map,
        'dist_norm':    dist_norm,
        'energy':       energy,
        'borda_energy': borda_energy,
    }


def etapa3_projecao(entrada, energia):
    """Projeção vertical e detecção de regiões vazias (sem texto)."""
    img_bin = entrada['binaria']

    text_mask = (img_bin == 0).astype(np.uint8)
    col_sum   = np.sum(text_mask, axis=0)
    is_empty  = col_sum == 0
    cols      = len(is_empty)

    empty_regions = []
    start = None
    for i, val in enumerate(is_empty):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= MIN_COLUNAS_VAZIO:
                empty_regions.append((start, i))
            start = None
    if start is not None and (cols - start) >= MIN_COLUNAS_VAZIO:
        empty_regions.append((start, cols))

    blocked_cols = np.zeros(cols, dtype=bool)
    for s, e in empty_regions:
        blocked_cols[s:e] = True

    return {
        'col_sum':       col_sum,
        'empty_regions': empty_regions,
        'blocked_cols':  blocked_cols,
    }


def find_seam_vertical(Em, blocked_cols):
    """Seam vertical de menor energia (versão vetorizada)."""
    rows, cols  = Em.shape
    M           = np.zeros_like(Em, dtype=np.float32)
    M[0]        = Em[0]
    backtrack   = np.zeros_like(Em, dtype=np.int32)
    valid_cols  = ~blocked_cols

    for i in range(1, rows):
        left  = np.roll(M[i - 1], 1);  left[0]   = np.inf
        up    = M[i - 1]
        right = np.roll(M[i - 1], -1); right[-1]  = np.inf

        candidates = np.stack([left, up, right])
        min_vals   = np.min(candidates, axis=0)
        min_idx    = np.argmin(candidates, axis=0)

        min_vals[~valid_cols] = np.inf
        M[i]         = Em[i] + min_vals
        backtrack[i] = min_idx - 1
        M[i, ~valid_cols] = np.inf

    j    = np.argmin(M[-1])
    seam = []
    for i in range(rows - 1, -1, -1):
        seam.append((i, j))
        novo_j = j + backtrack[i, j]
        j = novo_j if 0 <= novo_j < cols else j

    return seam[::-1]


def etapa4_seams(entrada, energia, projecao):
    """Executa num_seams seams verticais com penalização acumulada."""
    Em           = energia['energy'].copy()
    blocked_cols = projecao['blocked_cols']
    seams        = []

    for _ in range(NUM_SEAMS):
        seam = find_seam_vertical(Em, blocked_cols)
        seams.append(seam)
        for i, j in seam:
            Em[i, j] += PENALIDADE_SEAM

    return {'seams': seams}


def etapa5_consolidacao(entrada, resultado_seams):
    """Consolida seams similares e remove redundâncias sem texto entre eles."""
    seams      = resultado_seams['seams']
    img_bin    = entrada['binaria']
    texto_mask = entrada['texto_mask']

    # 1. Remover seams que cruzam texto
    seams_validos = []
    for seam in seams:
        indices = np.array([j for i, j in seam])
        if not np.any(texto_mask[np.arange(len(seam)), indices]):
            seams_validos.append(seam)

    # 2. Agrupar por similaridade
    seam_vecs = [np.array([j for i, j in s]) for s in seams_validos]
    clusters  = []
    for vec in seam_vecs:
        placed = False
        for cluster in clusters:
            if np.mean(np.abs(vec - cluster[0])) < THRESHOLD_SEAMS:
                cluster.append(vec)
                placed = True
                break
        if not placed:
            clusters.append([vec])

    merged_seams = []
    for cluster in clusters:
        if len(cluster) < MIN_SEAMS_POR_CLUSTER:   # <-- filtro novo
            continue
        avg = np.mean(cluster, axis=0).astype(int)
        merged_seams.append([(i, avg[i]) for i in range(len(avg))])


    # 3. Remover redundâncias (sem texto entre seams adjacentes)
    merged_seams.sort(key=lambda s: s[0][1])
    h = len(img_bin)

    seams_finais = []
    i = 0
    while i < len(merged_seams):
        if i + 1 < len(merged_seams):
            s1   = merged_seams[i]
            s2   = merged_seams[i + 1]
            col1 = np.array([s1[l][1] if l < len(s1) else s1[-1][1] for l in range(h)])
            col2 = np.array([s2[l][1] if l < len(s2) else s2[-1][1] for l in range(h)])
            col1, col2 = np.minimum(col1, col2), np.maximum(col1, col2)

            tem_texto = any(
                np.any(texto_mask[l, col1[l] + 1:col2[l]])
                for l in range(h)
            )
            if not tem_texto:
                i += 1
                continue

        seams_finais.append(merged_seams[i])
        i += 1

    return {
        'seams_originais':   seams,
        'seams_consolidados': seams_finais,
        'clusters':          clusters,
    }


def extrair_palavras(resultado):
    img   = resultado['entrada']['original']
    h, w  = img.shape[:2]
    seams = resultado['consolidacao']['seams_consolidados']

    def seam_x(seam):
        return np.mean([j for i, j in seam])

    seams_sorted = sorted(seams, key=seam_x)

    # Adicionar seams de borda (coluna 0 e coluna w-1)
    seam_esquerda = [(i, 0)     for i in range(h)]
    seam_direita  = [(i, w - 1) for i in range(h)]
    seams_com_bordas = [seam_esquerda] + seams_sorted + [seam_direita]

    word_images = []

    for k in range(len(seams_com_bordas) - 1):
        seam_left  = seams_com_bordas[k]
        seam_right = seams_com_bordas[k + 1]

        left_map  = {}
        right_map = {}
        for i, j in seam_left:
            left_map[i]  = max(left_map.get(i, 0), j)
        for i, j in seam_right:
            right_map[i] = min(right_map.get(i, w - 1), j)

        mask   = np.zeros((h, w), dtype=np.uint8)
        xs_min = w
        xs_max = 0

        for i in range(h):
            if i in left_map and i in right_map:
                x1, x2 = left_map[i], right_map[i]
                if x2 > x1:
                    mask[i, x1:x2] = 1
                    xs_min = min(xs_min, x1)
                    xs_max = max(xs_max, x2)

        if xs_max <= xs_min:
            continue

        word = np.ones_like(img) * 255
        for i in range(h):
            cols = np.where(mask[i] == 1)[0]
            if len(cols) > 0:
                word[i, cols.min():cols.max()] = img[i, cols.min():cols.max()]

        word_crop = word[:, xs_min:xs_max]

        # Filtro de área total
        area = (xs_max - xs_min) * h
        if area < AREA_THRESHOLD * (h * w):
            continue

        # Filtro de cobertura vertical
        linhas_com_texto = np.sum(np.any(word_crop == 0, axis=1))
        if linhas_com_texto / h < MIN_LINHAS_COM_TEXTO:
            continue

        # Filtro de densidade de pixels pretos
        pixels_pretos = np.sum(word_crop == 0)
        if pixels_pretos / word_crop.size < MIN_DENSIDADE_TEXTO:
            continue

        word_images.append(word_crop)

    return word_images


def processar_linha(imagem):
    """
    Pipeline completo de segmentação de palavras em uma linha.

    Args:
        imagem: np.ndarray da linha (grayscale, fundo branco)

    Returns:
        dict com todas as etapas + lista de imagens de palavras
    """
    entrada     = configurar_entrada(imagem)
    contornos   = etapa1_contornos(entrada)
    energia     = etapa2_energia(entrada)
    projecao    = etapa3_projecao(entrada, energia)
    seams       = etapa4_seams(entrada, energia, projecao)
    consolidacao = etapa5_consolidacao(entrada, seams)

    return {
        'entrada':      entrada,
        'contornos':    contornos,
        'energia':      energia,
        'projecao':     projecao,
        'seams':        seams,
        'consolidacao': consolidacao,
    }
