from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from crop_disease.inference import RESAMPLE, image_to_batch, softmax_if_needed
from crop_disease.labels import write_labels_json

ROOT = Path(__file__).resolve().parents[1]
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from crop_disease.inference import OnnxLeafClassifier  # noqa: E402  (after importorskip)


def build_stub_onnx(
    path: Path, num_classes: int, image_size: int = 224, dynamic: bool = False
) -> None:
    from onnx import TensorProto, helper, numpy_helper

    weights = numpy_helper.from_array(
        np.linspace(-1, 1, 3 * num_classes, dtype=np.float32).reshape(3, num_classes), name="W"
    )
    axes = numpy_helper.from_array(np.array([1, 2], dtype=np.int64), name="axes")
    out_dim = "C" if dynamic else num_classes
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["image", "axes"], ["pooled"], keepdims=0),
            helper.make_node("MatMul", ["pooled", "W"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["predictions"], axis=-1),
        ],
        "stub",
        [
            helper.make_tensor_value_info(
                "image", TensorProto.FLOAT, ["N", image_size, image_size, 3]
            )
        ],
        [helper.make_tensor_value_info("predictions", TensorProto.FLOAT, ["N", out_dim])],
        [weights, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


@pytest.fixture
def labels_44(tmp_path: Path) -> Path:
    target = tmp_path / "labels.json"
    write_labels_json(ROOT / "data/class_schema.csv", target)
    return target


def test_image_to_batch_shape_and_range():
    batch = image_to_batch(Image.new("RGB", (500, 300), (10, 200, 30)))
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert batch.min() >= 0.0 and batch.max() <= 255.0


def test_image_to_batch_uses_the_training_resample_filter():
    """Nearest-neighbour downscaling does not match tf.image.resize(antialias=True)."""
    assert RESAMPLE == Image.Resampling.BILINEAR
    # A 1px checkerboard averages toward mid-grey under a bilinear filter and stays
    # black-or-white under nearest.
    source = Image.fromarray(
        (np.indices((448, 448)).sum(axis=0) % 2 * 255).astype(np.uint8)
    ).convert("RGB")
    batch = image_to_batch(source)
    assert 60.0 < float(batch.mean()) < 195.0
    assert float(batch.std()) < 100.0


def test_image_to_batch_honours_a_non_default_size():
    batch = image_to_batch(Image.new("RGB", (64, 64)), image_size=(320, 320))
    assert batch.shape == (1, 320, 320, 3)


def test_softmax_passes_through_a_distribution():
    probabilities = np.array([0.7, 0.2, 0.1], dtype=np.float32)
    assert np.allclose(softmax_if_needed(probabilities), probabilities)


def test_softmax_normalizes_logits():
    result = softmax_if_needed(np.array([2.0, 1.0, -50.0], dtype=np.float32))
    assert pytest.approx(1.0, abs=1e-5) == float(result.sum())
    assert result.argmax() == 0


def test_classifier_reads_image_size_from_labels_json(tmp_path: Path):
    labels_path = tmp_path / "labels.json"
    write_labels_json(ROOT / "data/class_schema.csv", labels_path, image_size=(160, 160))
    model_path = tmp_path / "model.onnx"
    build_stub_onnx(model_path, num_classes=44, image_size=160)

    classifier = OnnxLeafClassifier(model_path, labels_path)
    assert classifier.image_size == (160, 160)
    # A 224-sized batch would be rejected by the graph; this proves the size is honoured.
    predictions, _ = classifier.predict(Image.new("RGB", (900, 700), (12, 90, 40)), top_k=3)
    assert len(predictions) == 3


def test_classifier_rejects_a_class_count_mismatch(tmp_path: Path, labels_44: Path):
    model_path = tmp_path / "model.onnx"
    build_stub_onnx(model_path, num_classes=40)
    with pytest.raises(ValueError, match="40 classes"):
        OnnxLeafClassifier(model_path, labels_44)


def test_dynamic_output_shape_resolves_to_a_static_class_count(tmp_path: Path, labels_44: Path):
    """Even with a symbolic output dim declared, ORT infers the real width and we catch it."""
    model_path = tmp_path / "model.onnx"
    build_stub_onnx(model_path, num_classes=40, dynamic=True)
    with pytest.raises(ValueError, match="40 classes"):
        OnnxLeafClassifier(model_path, labels_44)


def test_predict_guards_a_mismatch_the_init_check_misses(tmp_path: Path, labels_44: Path):
    """Backstop for graphs whose output width is genuinely unknown until run time."""
    model_path = tmp_path / "model.onnx"
    build_stub_onnx(model_path, num_classes=44)
    classifier = OnnxLeafClassifier(model_path, labels_44)
    classifier.labels = classifier.labels[:40]
    with pytest.raises(ValueError, match="44 scores for 40 labels"):
        classifier.predict(Image.new("RGB", (300, 300)))


def test_classifier_missing_model_raises_file_not_found(tmp_path: Path, labels_44: Path):
    with pytest.raises(FileNotFoundError):
        OnnxLeafClassifier(tmp_path / "absent.onnx", labels_44)


def test_predictions_are_ranked_and_named_from_the_schema(tmp_path: Path, labels_44: Path):
    model_path = tmp_path / "model.onnx"
    build_stub_onnx(model_path, num_classes=44)
    classifier = OnnxLeafClassifier(model_path, labels_44)

    predictions, elapsed = classifier.predict(Image.new("RGB", (300, 300), (40, 130, 60)), top_k=5)
    assert elapsed > 0
    confidences = [item.confidence for item in predictions]
    assert confidences == sorted(confidences, reverse=True)

    schema_ids = {item["id"] for item in json.loads(labels_44.read_text())["labels"]}
    assert all(item.label_id in schema_ids for item in predictions)


def test_timed_predict_splits_preprocess_from_model_time(tmp_path: Path, labels_44: Path):
    model_path = tmp_path / "model.onnx"
    build_stub_onnx(model_path, num_classes=44)
    classifier = OnnxLeafClassifier(model_path, labels_44)

    _, timings = classifier.timed_predict(Image.new("RGB", (2000, 1500), (40, 130, 60)))
    assert timings["preprocess_ms"] > 0
    assert timings["model_ms"] > 0
    assert timings["total_ms"] == pytest.approx(
        timings["preprocess_ms"] + timings["model_ms"], rel=1e-6
    )
