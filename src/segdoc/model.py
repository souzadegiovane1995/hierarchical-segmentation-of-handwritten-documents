"""U-Net multiclasse (porte da célula 06 do notebook original)."""

import keras
from keras import layers, regularizers


def conv_block(x, filters: int, dropout: float = 0.0, l2_rate: float = 1e-4, init_seed: int = 42):
    """Duas convoluções 3x3 com BatchNorm e ReLU, seguidas de SpatialDropout opcional."""
    for _ in range(2):
        x = layers.Conv2D(
            filters, (3, 3), padding="same",
            kernel_initializer=keras.initializers.HeNormal(seed=init_seed),
            kernel_regularizer=regularizers.l2(l2_rate),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    if dropout > 0:
        x = layers.SpatialDropout2D(dropout)(x)
    return x


def encoder_block(x, filters: int, dropout: float, init_seed: int):
    """Bloco convolucional + MaxPool. Retorna (skip, saída reduzida)."""
    skip = conv_block(x, filters, dropout, init_seed=init_seed)
    return skip, layers.MaxPool2D((2, 2))(skip)


def decoder_block(x, skip, filters: int, dropout: float, init_seed: int):
    """Upsampling (Conv2DTranspose) + concatenação com o skip + bloco convolucional."""
    x = layers.Conv2DTranspose(filters, (2, 2), strides=2, padding="same")(x)
    x = layers.Concatenate()([x, skip])
    return conv_block(x, filters, dropout, init_seed=init_seed)


def build_unet(num_classes: int, input_shape=(512, 512, 1), base_filters: int = 16, init_seed: int = 42):
    """U-Net com 4 níveis (16 -> 256 filtros no bottleneck) e saída softmax.

    init_seed=42 reproduz o original: o mesmo HeNormal(seed=42) em todas as
    convoluções 3x3, independente da seed do experimento.
    """
    f, s = base_filters, init_seed
    inputs = keras.Input(input_shape)

    s1, p1 = encoder_block(inputs, f * 1, 0.1, s)
    s2, p2 = encoder_block(p1, f * 2, 0.1, s)
    s3, p3 = encoder_block(p2, f * 4, 0.2, s)
    s4, p4 = encoder_block(p3, f * 8, 0.2, s)

    bottleneck = conv_block(p4, f * 16, 0.4, init_seed=s)

    d1 = decoder_block(bottleneck, s4, f * 8, 0.2, s)
    d2 = decoder_block(d1, s3, f * 4, 0.2, s)
    d3 = decoder_block(d2, s2, f * 2, 0.1, s)
    d4 = decoder_block(d3, s1, f * 1, 0.1, s)

    outputs = layers.Conv2D(num_classes, (1, 1), padding="same", activation="softmax")(d4)
    return keras.Model(inputs, outputs, name="UNet")