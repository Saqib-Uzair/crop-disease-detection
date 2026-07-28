from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_disease.datasets import make_tf_dataset, records_for_split
from crop_disease.labels import LABELS_JSON_TARGETS, load_schema, write_labels_json
from crop_disease.model import build_resnet50_classifier, unfreeze_top_layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ResNet50 crop disease classifier.")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--schema", default="data/class_schema.csv")
    parser.add_argument(
        "--output",
        default="models/best.keras",
        help="Best-val-accuracy checkpoint. Downstream scripts read this file.",
    )
    parser.add_argument(
        "--final-output",
        default="models/last.keras",
        help="Weights from the final epoch, saved separately so --output stays the best.",
    )
    parser.add_argument("--history", default="docs/results/training_history.csv")
    parser.add_argument("--labels-output", nargs="+", default=list(LABELS_JSON_TARGETS))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-layers", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--preprocess-mode",
        choices=["resnet50", "rescale01"],
        default="resnet50",
        help=(
            "Use resnet50 for correct ImageNet transfer learning; rescale01 reproduces "
            "the thesis text."
        ),
    )
    parser.add_argument(
        "--weights",
        default="imagenet",
        help="Keras ResNet50 weights: imagenet, none, or a local weights path.",
    )
    parser.add_argument("--no-class-weights", action="store_true")
    return parser.parse_args()


def class_weights(manifest: str, labels, batch_root: Path) -> dict[int, float]:
    _, y_train = records_for_split(manifest, labels, "train", project_root=batch_root)
    counts = Counter(y_train)
    total = sum(counts.values())
    num_classes = len(labels)
    return {index: total / (num_classes * count) for index, count in counts.items()}


def history_rows(phase: str, history) -> list[dict]:
    """Flatten a Keras History into one dict per epoch, tagged with the training phase."""
    keys = list(history.history)
    columns = [history.history[key] for key in keys]
    rows = []
    for epoch, values in enumerate(zip(*columns, strict=True), start=1):
        rows.append({"phase": phase, "epoch": epoch, **dict(zip(keys, values, strict=True))})
    return rows


def save_history(history_items: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for item in history_items:
        for key in item:
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in history_items:
            writer.writerow(item)


def main() -> None:
    args = parse_args()

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)

    labels = load_schema(ROOT / args.schema)
    image_size = (args.image_size, args.image_size)
    train_ds = make_tf_dataset(
        ROOT / args.manifest,
        labels,
        split="train",
        project_root=ROOT,
        image_size=image_size,
        batch_size=args.batch_size,
        shuffle=True,
        augment=True,
        seed=args.seed,
    )
    val_ds = make_tf_dataset(
        ROOT / args.manifest,
        labels,
        split="val",
        project_root=ROOT,
        image_size=image_size,
        batch_size=args.batch_size,
        shuffle=False,
    )

    weights = None if args.weights == "none" else args.weights
    model = build_resnet50_classifier(
        num_classes=len(labels),
        image_size=image_size,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        train_base=False,
        preprocess_mode=args.preprocess_mode,
        weights=weights,
    )

    best_path = ROOT / args.output
    final_path = ROOT / args.final_output
    best_path.parent.mkdir(parents=True, exist_ok=True)

    # One ModelCheckpoint instance is shared across both fit() calls so its best-so-far
    # val_accuracy carries over and fine-tuning cannot overwrite a better head-only score.
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        best_path,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    )
    callbacks = [
        checkpoint,
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=args.patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
        ),
    ]

    weights_arg = (
        None if args.no_class_weights else class_weights(ROOT / args.manifest, labels, ROOT)
    )
    initial_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=weights_arg,
        callbacks=callbacks,
    )

    histories = history_rows("head", initial_history)

    if args.fine_tune_epochs > 0 and args.fine_tune_layers > 0:
        model = unfreeze_top_layers(
            model,
            trainable_layers=args.fine_tune_layers,
            learning_rate=args.fine_tune_learning_rate,
        )
        fine_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            class_weight=weights_arg,
            callbacks=callbacks,
        )
        histories.extend(history_rows("fine_tune", fine_history))

    # EarlyStopping only restores best weights when it actually fires, so the in-memory
    # model after a full-length run holds the final epoch. Writing it to --output would
    # destroy the checkpoint; keep the two artifacts separate.
    model.save(final_path)
    if not best_path.exists():
        raise SystemExit(
            f"No checkpoint was written to {best_path}; cannot continue. Check that the val "
            "split is non-empty."
        )

    best_val_accuracy = None
    val_accuracies = [item["val_accuracy"] for item in histories if "val_accuracy" in item]
    if val_accuracies:
        best_val_accuracy = max(val_accuracies)

    write_labels_json(
        ROOT / args.schema,
        [ROOT / target for target in args.labels_output],
        image_size=image_size,
        preprocess_mode=args.preprocess_mode,
    )
    save_history(histories, ROOT / args.history)
    metadata = {
        "model": "ResNet50",
        "num_classes": len(labels),
        "image_size": list(image_size),
        "preprocess_mode": args.preprocess_mode,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "epochs_head": args.epochs,
        "epochs_fine_tune": args.fine_tune_epochs,
        "fine_tune_layers": args.fine_tune_layers,
        "best_checkpoint": str(best_path.relative_to(ROOT).as_posix()),
        "final_checkpoint": str(final_path.relative_to(ROOT).as_posix()),
        "best_val_accuracy": best_val_accuracy,
    }
    (best_path.parent / "training_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
