from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from crop_disease.labels import CropLabel, LabelsMetadata, load_labels_metadata

# tf.image.resize(..., antialias=True) in crop_disease.datasets is the training-time
# filter; BILINEAR is PIL's closest equivalent (it is antialiased on downscale).
RESAMPLE = Image.Resampling.BILINEAR


@dataclass(frozen=True)
class Prediction:
    label_id: str
    crop: str
    disease: str
    confidence: float


def image_to_batch(image: Image.Image, image_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Convert a PIL image to the exported model input: RGB float32 in [0, 255]."""
    rgb = image.convert("RGB").resize(image_size, resample=RESAMPLE)
    array = np.asarray(rgb, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def softmax_if_needed(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if np.all(scores >= 0) and np.isclose(float(scores.sum()), 1.0, atol=1e-3):
        return scores
    shifted = scores - np.max(scores)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _output_classes(session) -> int | None:
    """Static class count of the model's first output, or None if it is dynamic."""
    shape = session.get_outputs()[0].shape
    if not shape:
        return None
    last = shape[-1]
    return last if isinstance(last, int) else None


class OnnxLeafClassifier:
    def __init__(
        self,
        model_path: str | Path,
        labels_path: str | Path,
        image_size: tuple[int, int] | None = None,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.metadata: LabelsMetadata = load_labels_metadata(labels_path)
        self.labels: list[CropLabel] = self.metadata.labels
        # labels.json carries the size the model was exported at; an explicit argument
        # only ever overrides it for tests.
        self.image_size = image_size or self.metadata.image_size
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        num_classes = _output_classes(self.session)
        if num_classes is not None and num_classes != len(self.labels):
            raise ValueError(
                f"{self.model_path.name} outputs {num_classes} classes but "
                f"{Path(labels_path).name} lists {len(self.labels)} labels. Re-export both "
                "from the same schema; otherwise predictions carry the wrong names."
            )

    def predict(self, image: Image.Image, top_k: int = 5) -> tuple[list[Prediction], float]:
        batch = image_to_batch(image, image_size=self.image_size)
        started = time.perf_counter()
        raw_scores = self.session.run(None, {self.input_name: batch})[0][0]
        elapsed_ms = (time.perf_counter() - started) * 1000

        if raw_scores.shape[-1] != len(self.labels):
            raise ValueError(
                f"Model returned {raw_scores.shape[-1]} scores for {len(self.labels)} labels"
            )
        probabilities = softmax_if_needed(raw_scores)
        ranked = probabilities.argsort()[::-1][:top_k]
        predictions = [
            Prediction(
                label_id=self.labels[index].id,
                crop=self.labels[index].crop,
                disease=self.labels[index].disease,
                confidence=float(probabilities[index]),
            )
            for index in ranked
        ]
        return predictions, elapsed_ms

    def timed_predict(self, image: Image.Image, top_k: int = 5) -> tuple[list[Prediction], dict]:
        """Same as predict but reports preprocess and model time separately."""
        started = time.perf_counter()
        batch = image_to_batch(image, image_size=self.image_size)
        preprocess_ms = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        raw_scores = self.session.run(None, {self.input_name: batch})[0][0]
        model_ms = (time.perf_counter() - started) * 1000

        probabilities = softmax_if_needed(raw_scores)
        ranked = probabilities.argsort()[::-1][:top_k]
        predictions = [
            Prediction(
                label_id=self.labels[index].id,
                crop=self.labels[index].crop,
                disease=self.labels[index].disease,
                confidence=float(probabilities[index]),
            )
            for index in ranked
        ]
        timings = {
            "preprocess_ms": preprocess_ms,
            "model_ms": model_ms,
            "total_ms": preprocess_ms + model_ms,
        }
        return predictions, timings
