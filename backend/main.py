from __future__ import annotations

import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_disease.inference import OnnxLeafClassifier
from crop_disease.labels import load_labels_metadata

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models/model.onnx"))
LABELS_PATH = Path(os.getenv("LABELS_PATH", ROOT / "models/labels.json"))
TOP_K_DEFAULT = int(os.getenv("TOP_K", "5"))

# A leaf photo from a phone is a few MB. Anything much larger is either a mistake or an
# attempt to make the server spend a second decoding pixels it will immediately discard.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))
MAX_PIXELS = int(os.getenv("MAX_PIXELS", str(40_000_000)))

classifier: OnnxLeafClassifier | None = None
startup_error: str | None = None


def load_classifier() -> None:
    global classifier, startup_error
    try:
        classifier = OnnxLeafClassifier(MODEL_PATH, LABELS_PATH)
        startup_error = None
    except Exception as exc:  # Keep the API alive so health explains the missing artifact.
        classifier = None
        startup_error = f"{type(exc).__name__}: {exc}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_classifier()
    yield


app = FastAPI(title="Multi-Crop Disease Detection API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def health_payload() -> dict:
    loaded = classifier is not None
    return {
        "ok": loaded,
        "model_loaded": loaded,
        "model_path": str(MODEL_PATH),
        "labels_path": str(LABELS_PATH),
        "num_classes": len(classifier.labels) if classifier else None,
        "image_size": list(classifier.image_size) if classifier else None,
        "error": None if loaded else (startup_error or "Model has not been loaded yet."),
    }


@app.get("/health")
def health(response: Response) -> dict:
    """503 when the model is not usable, so container and load-balancer probes see it."""
    payload = health_payload()
    if not payload["model_loaded"]:
        response.status_code = 503
    return payload


@app.get("/live")
def live() -> dict:
    """Process liveness only; always 200 while the app is running."""
    return {"ok": True}


@app.get("/labels")
def labels() -> dict:
    try:
        metadata = load_labels_metadata(LABELS_PATH)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Labels file not found: {LABELS_PATH}. Run scripts/build_manifest.py.",
        ) from exc
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(
            status_code=503, detail=f"Labels file {LABELS_PATH} is unreadable: {exc}"
        ) from exc
    return {
        "image_size": list(metadata.image_size),
        "input_mode": metadata.input_mode,
        "preprocess_mode": metadata.preprocess_mode,
        "labels": [label.__dict__ for label in metadata.labels],
    }


@app.post("/reload")
def reload_model(response: Response) -> dict:
    load_classifier()
    return health(response)


def decode_upload(payload: bytes) -> Image.Image:
    """Fully decode an upload, mapping every malformed-image failure onto a 4xx."""
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
        )
    try:
        image = Image.open(io.BytesIO(payload))
        pixels = image.size[0] * image.size[1]
        if pixels > MAX_PIXELS:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Image is {image.size[0]}x{image.size[1]} ({pixels} pixels), above the "
                    f"{MAX_PIXELS} pixel limit. Downscale it before uploading."
                ),
            )
        # Image.open only reads the header; force the decode here so a truncated or
        # corrupt file fails inside this handler instead of surfacing as a 500 later.
        image.load()
    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=400, detail=f"Uploaded file is not a readable image: {exc}"
        ) from exc
    return image


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = TOP_K_DEFAULT) -> dict:
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model is not loaded. Generate {MODEL_PATH} with scripts/export_onnx.py.",
        )
    if top_k < 1 or top_k > 10:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 10")

    image = decode_upload(await file.read())
    predictions, timings = classifier.timed_predict(image, top_k=top_k)
    return {
        "filename": file.filename,
        "inference_ms": round(timings["model_ms"], 2),
        "preprocess_ms": round(timings["preprocess_ms"], 2),
        "total_ms": round(timings["total_ms"], 2),
        "predictions": [
            {
                "label_id": prediction.label_id,
                "crop": prediction.crop,
                "disease": prediction.disease,
                "confidence": prediction.confidence,
            }
            for prediction in predictions
        ],
    }
