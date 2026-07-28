from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_disease.datasets import make_tf_dataset
from crop_disease.labels import (
    LABELS_JSON_TARGETS,
    load_labels_metadata,
    load_schema,
    write_labels_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Keras model to TensorFlow Lite.")
    parser.add_argument("--model", default="models/best.keras")
    parser.add_argument("--output", default="models/model.tflite")
    parser.add_argument("--schema", default="data/class_schema.csv")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument("--image-size", type=int, default=None, help="Defaults to labels.json.")
    parser.add_argument("--quantize", choices=["none", "dynamic", "int8"], default="dynamic")
    parser.add_argument("--representative-batches", type=int, default=100)
    parser.add_argument(
        "--mobile-assets",
        default="mobile/assets",
        help="Copy the .tflite and labels.json into this folder as well.",
    )
    parser.add_argument("--no-verify", action="store_true")
    return parser.parse_args()


def verify(tflite_bytes: bytes, image_size: int, num_labels: int) -> None:
    """Check the interpreter's own tensor shapes against the label schema."""
    import numpy as np
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]

    expected_in = [1, image_size, image_size, 3]
    if list(in_detail["shape"]) != expected_in:
        raise SystemExit(f"Expected input shape {expected_in}, got {list(in_detail['shape'])}")
    if int(out_detail["shape"][-1]) != num_labels:
        raise SystemExit(
            f"Model outputs {out_detail['shape'][-1]} classes but labels.json lists {num_labels}."
        )

    rng = np.random.default_rng(0)
    interpreter.set_tensor(
        in_detail["index"],
        rng.uniform(0, 255, size=expected_in).astype(in_detail["dtype"]),
    )
    interpreter.invoke()
    scores = interpreter.get_tensor(out_detail["index"])
    print(
        f"Verified interpreter: input {list(in_detail['shape'])} {in_detail['dtype'].__name__}, "
        f"{num_labels} classes, output sum {float(scores.sum()):.4f}"
    )


def main() -> None:
    args = parse_args()

    import tensorflow as tf

    metadata = load_labels_metadata(ROOT / args.labels)
    image_size = args.image_size or metadata.image_size[0]

    model = tf.keras.models.load_model(ROOT / args.model, safe_mode=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        # TFLiteConverter.from_keras_model does not accept Keras 3 models. The supported
        # route is to export a SavedModel first and convert that.
        saved_model_dir = Path(tmpdir) / "saved_model"
        model.export(str(saved_model_dir))
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))

        if args.quantize in {"dynamic", "int8"}:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

        if args.quantize == "int8":
            labels = load_schema(ROOT / args.schema)
            rep_ds = make_tf_dataset(
                ROOT / args.manifest,
                labels,
                split="train",
                project_root=ROOT,
                image_size=(image_size, image_size),
                batch_size=1,
                shuffle=True,
            )

            def representative_dataset():
                for images, _ in rep_ds.take(args.representative_batches):
                    yield [images]

            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            # Keep the float32 [0, 255] contract at the boundary so the Flutter client
            # feeds the same tensor regardless of quantization.
            converter.inference_input_type = tf.float32
            converter.inference_output_type = tf.float32

        tflite_bytes = converter.convert()

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(tflite_bytes)
    print(f"Wrote {output} ({len(tflite_bytes) / 1e6:.2f} MB)")

    if not args.no_verify:
        verify(tflite_bytes, image_size, len(metadata.labels))

    if args.mobile_assets:
        assets = ROOT / args.mobile_assets
        assets.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, assets / "model.tflite")
        # Regenerate rather than copy, so the mobile labels can never be a stale hand-copy.
        write_labels_json(
            ROOT / args.schema,
            [ROOT / target for target in LABELS_JSON_TARGETS],
            image_size=(image_size, image_size),
            preprocess_mode=metadata.preprocess_mode,
        )
        print(f"Synced model.tflite and labels.json into {assets}")


if __name__ == "__main__":
    main()
