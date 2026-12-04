"""Divisão treino/validação.

v0: recria exatamente a divisão do notebook original, que aplica
train_test_split(test_size=0.2, random_state=seed) sobre a lista ordenada de
imagens; com augmentation, sobre a lista intercalada original/aumentada.
"""

from sklearn.model_selection import train_test_split

AUG_SUFFIX = "#aug"
V0_VAL_FRACTION = 0.2


def v0_items(image_names, augmentation: bool) -> list[str]:
    """Lista de itens na ordem em que o notebook original os empilhava."""
    names = sorted(image_names)
    if not augmentation:
        return names
    items = []
    for name in names:
        items += [name, name + AUG_SUFFIX]
    return items


def v0_split(image_names, seed: int, augmentation: bool):
    """Retorna (treino, validação) idênticos aos do notebook original."""
    items = v0_items(image_names, augmentation)
    train, val = train_test_split(items, test_size=V0_VAL_FRACTION, random_state=seed)
    return train, val


def source_image(item: str) -> str:
    """Imagem de origem de um item: 'A (1).jpg#aug' -> 'A (1).jpg'."""
    return item.removesuffix(AUG_SUFFIX)


def leaked_images(train, val) -> list[str]:
    """Imagens que aparecem na validação e também no treino (em qualquer versão)."""
    train_sources = {source_image(item) for item in train}
    val_sources = {source_image(item) for item in val}
    return sorted(val_sources & train_sources)