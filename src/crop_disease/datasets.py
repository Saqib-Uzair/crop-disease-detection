from __future__ import annotations

from pathlib import Path

from crop_disease.labels import CropLabel, label_to_index
from crop_disease.manifest import ManifestRow, read_manifest


def records_for_split(
    manifest_path: str | Path,
    labels: list[CropLabel],
    split: str,
    project_root: str | Path = ".",
) -> tuple[list[str], list[int]]:
    rows = [row for row in read_manifest(manifest_path) if row.split == split]
    if not rows:
        raise ValueError(f"No rows found for split={split!r} in {manifest_path}")
    label_index = label_to_index(labels)
    root = Path(project_root).resolve()
    paths = [str((root / row.path).resolve()) for row in rows]
    y = [label_index[row.label_id] for row in rows]
    return paths, y


def make_tf_dataset(
    manifest_path: str | Path,
    labels: list[CropLabel],
    split: str,
    project_root: str | Path = ".",
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = 42,
):
    """Build a tf.data dataset from the source-image manifest."""
    import tensorflow as tf

    paths, y = records_for_split(
        manifest_path=manifest_path,
        labels=labels,
        split=split,
        project_root=project_root,
    )

    ds = tf.data.Dataset.from_tensor_slices((paths, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    def load_image(path, label):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        # antialias=True matches the filtering PIL and the Flutter client use at inference
        # time; without it a downscaled training image aliases differently than a
        # downscaled camera photo. tf.image.resize already returns float32.
        image = tf.image.resize(image, image_size, method="bilinear", antialias=True)
        return image, label

    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)

    if augment:
        augmenter = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.08, fill_mode="nearest"),
                tf.keras.layers.RandomZoom(0.10, fill_mode="nearest"),
                tf.keras.layers.RandomTranslation(0.08, 0.08, fill_mode="nearest"),
            ],
            name="train_augmentation",
        )

        def augment_batch(images, labels):
            return augmenter(images, training=True), labels

        ds = ds.map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.prefetch(tf.data.AUTOTUNE)


def split_counts(rows: list[ManifestRow]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.split] = counts.get(row.split, 0) + 1
    return counts
