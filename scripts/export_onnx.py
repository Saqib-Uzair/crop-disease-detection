from __future__ import annotations
import tensorflow as tf
import tf2onnx
import argparse
import sys
from pathlib import Path
from tensorflow.keras.applications.resnet50 import preprocess_input

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_disease.labels import load_labels_metadata

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Keras model to ONNX.")
    parser.add_argument("--model", default="models/best.keras")
    parser.add_argument("--output", default="models/model.onnx")
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument("--image-size", type=int, default=None, help="Defaults to labels.json.")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip comparing ONNX output against the Keras model.",
    )
    parser.add_argument("--tolerance", type=float, default=1e-4)
    return parser.parse_args()


def verify(
    onnx_path: Path, keras_model, image_size: int, num_labels: int, tolerance: float
) -> None:
    """Confirm the exported graph agrees with Keras and matches the label schema."""
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    rng = np.random.default_rng(0)
    batch = rng.uniform(0, 255, size=(2, image_size, image_size, 3)).astype("float32")
    onnx_out = session.run(None, {input_name: batch})[0]
    keras_out = keras_model.predict(batch, verbose=0)

    if onnx_out.shape[-1] != num_labels:
        raise SystemExit(
            f"Export produced {onnx_out.shape[-1]} classes but labels.json lists {num_labels}."
        )
    max_diff = float(np.abs(onnx_out - keras_out).max())
    if max_diff > tolerance:
        raise SystemExit(
            f"ONNX and Keras outputs differ by {max_diff:.3e} (tolerance {tolerance:.1e}). "
            "The exported graph does not match the trained model."
        )
    print(f"Verified against Keras: {onnx_out.shape[-1]} classes, max diff {max_diff:.3e}")


def main() -> None:
    args = parse_args()

    import tensorflow as tf
    import tf2onnx

    metadata = load_labels_metadata(ROOT / args.labels)
    image_size = args.image_size or metadata.image_size[0]

    model = tf.keras.models.load_model(
    ROOT / args.model,
    safe_mode=False,
    custom_objects={
        "preprocess_input": preprocess_input,
    },
)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    # tf2onnx.convert.from_keras is unusable here: it reads model.output_names and imports
    # tensorflow.python.keras.saving, neither of which exists under Keras 3 / TF 2.16.
    # from_function only needs a traced tf.function, so it is Keras-version agnostic.
    @tf.function
    def serving(image):
        return model(image, training=False)

    spec = (
        tf.TensorSpec((None, image_size, image_size, 3), tf.float32, name="image"),
    )
    tf2onnx.convert.from_function(
        serving,
        input_signature=spec,
        opset=args.opset,
        output_path=str(output),
    )
    print(f"Wrote {output}")

    if not args.no_verify:
        verify(output, model, image_size, len(metadata.labels), args.tolerance)


if __name__ == "__main__":
    main()
