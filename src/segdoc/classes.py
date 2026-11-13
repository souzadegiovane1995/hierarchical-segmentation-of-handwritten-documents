"""Definição das classes de segmentação e do mapa de cores das máscaras."""

# Nomes das classes, na ordem dos índices usados pelo modelo.
# bg = background, nm = nome, rg = nº de registro, dc = declaração, an = anotações
CLASS_NAMES = {
    4: ["bg", "nm", "rg", "dc"],
    5: ["bg", "nm", "rg", "dc", "an"],
}

# Cor RGB de cada classe nas máscaras anotadas.
# O background (índice 0) é preto e, na conversão, também absorve qualquer cor não listada.
CLASS_COLORS = {
    "bg": (0, 0, 0),
    "nm": (255, 0, 0),
    "rg": (0, 255, 255),
    "dc": (0, 0, 255),
    "an": (0, 255, 0),
}


def color_to_index(num_classes: int) -> dict[tuple[int, int, int], int]:
    """Retorna o mapa cor RGB -> índice de classe para 4 ou 5 classes."""
    if num_classes not in CLASS_NAMES:
        raise ValueError(f"num_classes deve ser 4 ou 5, recebido {num_classes}")
    return {CLASS_COLORS[name]: i for i, name in enumerate(CLASS_NAMES[num_classes])}