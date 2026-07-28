"""API contract tests.

TestClient is always used as a context manager: without it the lifespan handler never
runs, the model is never loaded, and every assertion below would pass vacuously.
"""

from __future__ import annotations

import importlib
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
NUM_CLASSES = 44


def build_stub_onnx(path: Path, num_classes: int = NUM_CLASSES, image_size: int = 224) -> None:
    """A tiny stand-in for the exported graph: pool, project, softmax."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    weights = numpy_helper.from_array(
        np.linspace(-1, 1, 3 * num_classes, dtype=np.float32).reshape(3, num_classes), name="W"
    )
    axes = numpy_helper.from_array(np.array([1, 2], dtype=np.int64), name="axes")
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
        [helper.make_tensor_value_info("predictions", TensorProto.FLOAT, ["N", num_classes])],
        [weights, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def load_app(monkeypatch, model_path: Path, labels_path: Path | None = None):
    """Import backend.main fresh so module-level env reads pick up the patched paths."""
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("LABELS_PATH", str(labels_path or ROOT / "models/labels.json"))
    import backend.main as main

    return importlib.reload(main)


def jpeg_bytes(size=(640, 480), colour=(34, 120, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def stub_model(tmp_path: Path) -> Path:
    path = tmp_path / "model.onnx"
    build_stub_onnx(path)
    return path


@pytest.fixture
def client(monkeypatch, stub_model):
    pytest.importorskip("onnxruntime")
    main = load_app(monkeypatch, stub_model)
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_reports_a_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["model_loaded"] is True
    assert payload["num_classes"] == NUM_CLASSES
    assert payload["image_size"] == [224, 224]
    assert payload["error"] is None


def test_health_returns_503_when_the_model_is_missing(monkeypatch, tmp_path):
    main = load_app(monkeypatch, tmp_path / "absent.onnx")
    with TestClient(main.app) as client:
        response = client.get("/health")
        assert response.status_code == 503
        payload = response.json()
        assert payload["ok"] is False
        assert payload["model_loaded"] is False
        assert payload["error"]
        # Liveness stays green so a probe can tell "process up" from "model unusable".
        assert client.get("/live").status_code == 200


def test_labels_contract(client):
    response = client.get("/labels")
    assert response.status_code == 200
    payload = response.json()
    assert payload["labels"][0]["id"] == "banana_cordana"
    assert len(payload["labels"]) == NUM_CLASSES
    assert payload["image_size"] == [224, 224]
    assert payload["input_mode"] == "rgb_float_0_255"


def test_labels_returns_503_when_the_file_is_missing(monkeypatch, tmp_path, stub_model):
    main = load_app(monkeypatch, stub_model, labels_path=tmp_path / "absent.json")
    with TestClient(main.app) as client:
        assert client.get("/labels").status_code == 503


def test_predict_returns_ranked_predictions(client):
    response = client.post("/predict", files={"file": ("leaf.jpg", jpeg_bytes(), "image/jpeg")})
    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "leaf.jpg"
    assert len(payload["predictions"]) == 5
    confidences = [item["confidence"] for item in payload["predictions"]]
    assert confidences == sorted(confidences, reverse=True)
    assert {"inference_ms", "preprocess_ms", "total_ms"} <= payload.keys()
    for item in payload["predictions"]:
        assert {"label_id", "crop", "disease", "confidence"} == item.keys()


@pytest.mark.parametrize("top_k", [0, -1, 11, 100])
def test_predict_rejects_out_of_range_top_k(client, top_k):
    response = client.post(
        "/predict", params={"top_k": top_k}, files={"file": ("l.jpg", jpeg_bytes(), "image/jpeg")}
    )
    assert response.status_code == 400


def test_predict_rejects_a_non_image(client):
    response = client.post("/predict", files={"file": ("notes.txt", b"hello world", "text/plain")})
    assert response.status_code == 400
    assert "not a readable image" in response.json()["detail"]


def test_predict_rejects_a_truncated_image(client):
    """PIL defers decoding, so a half-written upload used to surface as a 500."""
    payload = jpeg_bytes()
    response = client.post(
        "/predict", files={"file": ("cut.jpg", payload[: len(payload) // 2], "image/jpeg")}
    )
    assert response.status_code == 400


def test_predict_rejects_an_empty_upload(client):
    response = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert response.status_code == 400


def test_predict_rejects_an_oversized_pixel_count(monkeypatch, stub_model):
    main = load_app(monkeypatch, stub_model)
    monkeypatch.setattr(main, "MAX_PIXELS", 10_000)
    with TestClient(main.app) as client:
        response = client.post(
            "/predict", files={"file": ("big.jpg", jpeg_bytes((400, 400)), "image/jpeg")}
        )
        assert response.status_code == 413


def test_predict_rejects_an_oversized_upload(monkeypatch, stub_model):
    main = load_app(monkeypatch, stub_model)
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 128)
    with TestClient(main.app) as client:
        response = client.post(
            "/predict", files={"file": ("big.jpg", jpeg_bytes(), "image/jpeg")}
        )
        assert response.status_code == 413


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_predict_accepts_non_rgb_modes(client, mode):
    buffer = io.BytesIO()
    Image.new(mode, (300, 300)).save(buffer, format="PNG")
    response = client.post(
        "/predict", files={"file": (f"{mode}.png", buffer.getvalue(), "image/png")}
    )
    assert response.status_code == 200


def test_predict_returns_503_without_a_model(monkeypatch, tmp_path):
    main = load_app(monkeypatch, tmp_path / "absent.onnx")
    with TestClient(main.app) as client:
        response = client.post("/predict", files={"file": ("l.jpg", jpeg_bytes(), "image/jpeg")})
        assert response.status_code == 503


def test_class_count_mismatch_refuses_to_serve(monkeypatch, tmp_path):
    """A 40-class model with 44 labels used to answer with confidently wrong names."""
    model_path = tmp_path / "mismatch.onnx"
    build_stub_onnx(model_path, num_classes=40)
    main = load_app(monkeypatch, model_path)
    with TestClient(main.app) as client:
        response = client.get("/health")
        assert response.status_code == 503
        assert "40 classes" in response.json()["error"]


def test_reload_picks_up_a_model_written_after_startup(monkeypatch, tmp_path):
    model_path = tmp_path / "late.onnx"
    main = load_app(monkeypatch, model_path)
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 503
        build_stub_onnx(model_path)
        assert client.post("/reload").status_code == 200
        assert client.get("/health").json()["model_loaded"] is True
