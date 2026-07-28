from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_disease.datasets import make_tf_dataset, records_for_split
from crop_disease.labels import load_schema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained Keras model.")
    parser.add_argument("--model", default="models/best.keras")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--schema", default="data/class_schema.csv")
    parser.add_argument(
        "--split",
        nargs="+",
        default=["test"],
        choices=["train", "val", "test", "field_test"],
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="docs/results")
    return parser.parse_args()


def save_confusion_matrix(matrix, label_names: list[str], split: str, output_dir: Path) -> None:
    """Write both raw counts and a row-normalized view.

    With 44 imbalanced classes a raw-count heatmap is dominated by the largest classes, so
    the normalized version is the one that shows per-class behaviour.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros(matrix.shape, dtype=float),
        where=row_totals != 0,
    )

    fig_width = max(12, len(label_names) * 0.35)
    views = (
        ("confusion_matrix", matrix, "Confusion Matrix", {"cbar": False}),
        (
            "confusion_matrix_normalized",
            normalized,
            "Confusion Matrix (row-normalized)",
            {"cbar": True, "vmin": 0.0, "vmax": 1.0},
        ),
    )
    for name, data, title, kwargs in views:
        fig, ax = plt.subplots(figsize=(fig_width, fig_width))
        sns.heatmap(
            data,
            cmap="Blues",
            xticklabels=label_names,
            yticklabels=label_names,
            ax=ax,
            **kwargs,
        )
        ax.set_title(f"{title}: {split}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.tight_layout()
        fig.savefig(output_dir / f"{split}_{name}.png", dpi=160)
        plt.close(fig)

    np.savetxt(
        output_dir / f"{split}_confusion_matrix.csv",
        matrix,
        fmt="%d",
        delimiter=",",
        header=",".join(label_names),
        comments="",
    )


def evaluate_split(model, labels, args: argparse.Namespace, split: str) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    ds = make_tf_dataset(
        ROOT / args.manifest,
        labels,
        split=split,
        project_root=ROOT,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
    )
    _, y_true = records_for_split(ROOT / args.manifest, labels, split, project_root=ROOT)
    probabilities = model.predict(ds, verbose=1)
    if len(probabilities) != len(y_true):
        raise SystemExit(
            f"Predicted {len(probabilities)} rows for {len(y_true)} manifest rows in split "
            f"{split!r}; ordering cannot be trusted."
        )
    if probabilities.shape[-1] != len(labels):
        raise SystemExit(
            f"Model outputs {probabilities.shape[-1]} classes but the schema lists {len(labels)}."
        )
    y_pred = probabilities.argmax(axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    label_names = [label.id for label in labels]
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "split": split,
        "samples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "classes_present": len(set(y_true)),
        "classification_report": report,
    }
    (output_dir / f"{split}_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    save_confusion_matrix(matrix, label_names, split, output_dir)
    return metrics


def main() -> None:
    args = parse_args()

    import tensorflow as tf

    labels = load_schema(ROOT / args.schema)
    model = tf.keras.models.load_model(ROOT / args.model, safe_mode=False)
    summaries = []
    for split in args.split:
        try:
            summaries.append(evaluate_split(model, labels, args, split))
        except ValueError as exc:
            # A missing field_test split is expected until field images are collected.
            print(f"Skipping split {split!r}: {exc}")
    headline = [
        {key: value for key, value in item.items() if key != "classification_report"}
        for item in summaries
    ]
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()
