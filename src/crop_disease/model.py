from __future__ import annotations

from typing import Literal

PreprocessMode = Literal["resnet50", "rescale01"]


def build_resnet50_classifier(
    num_classes: int,
    image_size: tuple[int, int] = (224, 224),
    dropout: float = 0.30,
    learning_rate: float = 1e-3,
    train_base: bool = False,
    preprocess_mode: PreprocessMode = "resnet50",
    weights: str | None = "imagenet",
):
    """Build a ResNet50 transfer-learning classifier.

    The exported model accepts RGB float tensors in [0, 255]. Preprocessing is inside
    the graph so API, mobile, and edge inference paths all feed the same input format.
    """
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(*image_size, 3), name="image")
    x = inputs

    if preprocess_mode == "resnet50":
        x = tf.keras.layers.Lambda(
            tf.keras.applications.resnet50.preprocess_input,
            name="resnet50_preprocess",
        )(x)
    elif preprocess_mode == "rescale01":
        x = tf.keras.layers.Rescaling(1.0 / 255.0, name="rescale_01")(x)
    else:
        raise ValueError(f"Unsupported preprocess mode: {preprocess_mode}")

    base = tf.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_shape=(*image_size, 3),
        pooling="avg",
    )
    base.trainable = train_base
    x = base(x, training=False)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name="crop_disease_resnet50")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def find_base_model(model):
    """Return the nested backbone model, by type rather than by hardcoded layer name."""
    import tensorflow as tf

    nested = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
    if len(nested) != 1:
        names = [layer.name for layer in nested]
        raise ValueError(
            f"Expected exactly one nested backbone model, found {len(nested)}: {names}"
        )
    return nested[0]


def unfreeze_top_layers(model, trainable_layers: int, learning_rate: float = 1e-5):
    """Unfreeze the top N layers of the ResNet base for fine-tuning."""
    import tensorflow as tf

    base = find_base_model(model)
    if trainable_layers > len(base.layers):
        raise ValueError(
            f"trainable_layers={trainable_layers} exceeds the {len(base.layers)} layers in "
            f"{base.name}"
        )
    base.trainable = True
    for layer in base.layers[:-trainable_layers]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
