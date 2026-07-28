from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from crop_disease.inference import OnnxLeafClassifier

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark ONNX inference latency on local/edge hardware."
    )
    parser.add_argument("--model", default="models/model.onnx")
    parser.add_argument("--labels", default="models/labels.json")
    parser.add_argument("--images", default="data/samples", help="Folder of test images.")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Discarded iterations that absorb graph optimization and arena allocation.",
    )
    parser.add_argument("--output", default="docs/results/edge_benchmark.json")
    return parser.parse_args()


def summarize(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))],
        "min": ordered[0],
        "max": ordered[-1],
        "stdev": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
    }


def main() -> None:
    args = parse_args()
    image_paths = sorted(
        path
        for path in (ROOT / args.images).rglob("*")
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise SystemExit(
            f"No images found under {ROOT / args.images}. "
            "Point --images at a folder of leaf photos."
        )

    classifier = OnnxLeafClassifier(ROOT / args.model, ROOT / args.labels)

    # PIL decodes lazily, so load every file up front. Otherwise the first timed run per
    # image pays the JPEG decode and the reported mean and max are inflated.
    images = []
    for path in image_paths:
        image = Image.open(path)
        image.load()
        images.append(image)

    # The first session.run in a process pays graph optimization and arena allocation.
    for _ in range(args.warmup):
        classifier.timed_predict(images[0], top_k=1)

    preprocess, model_ms, total = [], [], []
    for image in images:
        for _ in range(args.runs):
            _, timings = classifier.timed_predict(image, top_k=1)
            preprocess.append(timings["preprocess_ms"])
            model_ms.append(timings["model_ms"])
            total.append(timings["total_ms"])

    result = {
        "model": args.model,
        "images": len(images),
        "runs_per_image": args.runs,
        "warmup_runs": args.warmup,
        "samples": len(total),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "providers": classifier.session.get_providers(),
        },
        "image_size": list(classifier.image_size),
        "latency_ms": {
            "preprocess": summarize(preprocess),
            "model": summarize(model_ms),
            "total": summarize(total),
        },
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
