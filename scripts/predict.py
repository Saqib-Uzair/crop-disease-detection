from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from crop_disease.inference import OnnxLeafClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local ONNX inference on one image.")
    parser.add_argument("image", help="Path to a crop leaf image.")
    parser.add_argument("--model", default="models/model.onnx")
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    classifier = OnnxLeafClassifier(ROOT / args.model, ROOT / args.labels)
    with Image.open(args.image) as image:
        image.load()
        predictions, timings = classifier.timed_predict(image, top_k=args.top_k)
    print(
        json.dumps(
            {
                "preprocess_ms": round(timings["preprocess_ms"], 2),
                "inference_ms": round(timings["model_ms"], 2),
                "total_ms": round(timings["total_ms"], 2),
                "predictions": [prediction.__dict__ for prediction in predictions],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
