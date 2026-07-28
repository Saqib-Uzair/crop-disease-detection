# Multi-Crop Disease Detection

An end-to-end deep learning system for crop disease detection using ResNet50 transfer learning, FastAPI, ONNX Runtime, and a web-based frontend.

This project is a clean reimplementation and methodological revision of the BE Final Year Project "IoT Based Multi Crop Disease Detection System" (Mehran University of Engineering & Technology, 2023). Rather than reproducing the original implementation, this repository focuses on reproducibility, explicit dataset management, verified model export, and a deployable inference pipeline.

## Results

The complete pipeline has been implemented and validated.

Completed:

- Dataset preparation
- Manifest generation
- ResNet50 training
- Model evaluation
- ONNX export
- FastAPI backend
- Browser frontend
- End-to-end prediction

Example inference:

Input:
Tomato leaf image

Prediction:
Late Blight

Confidence:
99.43%

Inference Time:
≈150 ms (CPU)

The API, frontend, and ONNX Runtime produce consistent predictions from the exported model.

## Current State

Project Status: Completed

✔ Dataset pipeline

✔ Training pipeline

✔ Evaluation pipeline

✔ ONNX export

✔ TensorFlow Lite export

✔ FastAPI backend

✔ Web frontend

✔ Prediction API

✔ Docker support

✔ Test suite

Future work:

- Additional field-image evaluation
- Model calibration
- Uncertainty estimation
- Public deployment

## Demo

### Web Application

Upload a crop leaf image through the browser.

The system:

- preprocesses the image
- performs ONNX inference
- returns Top-K predictions
- displays confidence scores
- reports preprocessing and inference latency

### API

Swagger UI

http://127.0.0.1:8000/docs

### API

![Swagger](docs/screenshots/swagger.png)

## Technology Stack

- Python
- TensorFlow / Keras
- ResNet50
- ONNX Runtime
- TensorFlow Lite
- FastAPI
- Uvicorn
- Pillow
- NumPy
- HTML
- CSS
- JavaScript
- Docker

## Features

- End-to-end crop disease detection
- ResNet50 transfer learning
- Reproducible manifest generation
- ONNX Runtime inference
- TensorFlow Lite export
- REST API
- Browser frontend
- Docker support
- Automated tests

## Architecture

```mermaid
flowchart LR
  A[Raw crop leaf images] --> B[data/class_schema.csv]
  B --> C[scripts/build_manifest.py]
  C --> D[data/manifest.csv]
  D --> E[scripts/train_resnet50.py]
  E --> F[models/best.keras]
  F --> G[scripts/evaluate.py]
  F --> H[scripts/export_onnx.py]
  F --> I[scripts/export_tflite.py]
  H --> J[FastAPI backend]
  J --> K[Static web demo]
  I --> L[Flutter mobile app]
  H --> M[edge benchmark script]
```

## Quickstart

Use Python 3.11. TensorFlow is pinned for Python 3.11.

```bash
cd crop-disease-detection
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dataset layout

Folder names must identify the label unambiguously. Use either the schema `label_id`, or
nest the source folder under its crop:

```text
data/raw/banana_cordana/*.jpg
data/raw/banana/Cordana/*.jpg
```

A bare disease folder such as `data/raw/Healthy/` is **rejected**: six crops in the schema
share the source name `Healthy`, so an unqualified folder cannot be attributed to one
label. `build_manifest.py` fails with the offending folder names rather than guessing.

Optionally place field-captured photos in a separate tree. They are held out entirely as
the `field_test` split and never enter train/val/test:

```text
data/field_raw/banana/Cordana/*.jpg
```

### Build the manifest and labels file

```bash
python scripts/build_manifest.py --raw-dir data/raw --source-dataset local
python scripts/build_manifest.py --raw-dir data/raw --field-raw-dir data/field_raw
```

This writes `data/manifest.csv`, `models/labels.json` and `mobile/assets/labels.json`
(identical bytes, so the Flutter client can never drift from the trained schema).

### Train and evaluate

```bash
python scripts/train_resnet50.py --epochs 20 --fine-tune-epochs 8
python scripts/evaluate.py --split val test
python scripts/evaluate.py --split field_test
```

Training writes two artifacts:

| File | Contents |
|---|---|
| `models/best.keras` | highest `val_accuracy` checkpoint — this is what every downstream script reads |
| `models/last.keras` | final-epoch weights, kept separately so they cannot overwrite the best |

`models/training_config.json` records the image size, preprocessing mode, and best
validation accuracy for the run.

### Export and serve

```bash
python scripts/export_onnx.py
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

`export_onnx.py` verifies the exported graph against the Keras model on random input and
checks the class count against `models/labels.json`; it exits non-zero if either disagrees.
Pass `--no-verify` to skip.

Open `frontend/index.html` in a browser and keep the API URL as
`http://localhost:8000`.

`GET /health` returns **503** while the model is missing or mismatched, so container and
load-balancer probes see the real state. `GET /live` is process liveness only.

## Mobile

Export TensorFlow Lite, then use the Flutter client:

```bash
python scripts/export_tflite.py --quantize dynamic
cd mobile
flutter create .
flutter pub get
flutter run
```

`export_tflite.py` copies `model.tflite` and regenerates `labels.json` into
`mobile/assets/` itself, so no manual copy step is needed. The Dart client reads the input
resolution and class count from `labels.json` and refuses to start if the interpreter's
tensor shapes disagree with it.

## Docker

If Docker is installed:

```bash
docker compose up --build
```

The API will be at `http://localhost:8000` and the web demo at
`http://localhost:8080`.

`models/*.onnx` is gitignored, so the image is built without a model; compose bind-mounts
`./models` read-only into the container. Export the ONNX model on the host first, or the
API will report 503 from `/health`.

## Project Layout

```text
data/class_schema.csv        editable crop/disease label schema
data/manifest.csv            generated source-image split manifest
src/crop_disease/            shared ML and inference package
scripts/build_manifest.py    scans raw images and creates stratified splits
scripts/train_resnet50.py    trains ResNet50 transfer-learning model
scripts/evaluate.py          accuracy, macro metrics, confusion matrix
scripts/export_onnx.py       backend model export, verified against Keras
scripts/export_tflite.py     mobile/edge model export, verified against the schema
scripts/benchmark_edge.py    local latency measurement
backend/main.py              FastAPI prediction service
frontend/                    static browser demo
mobile/                      Flutter client source
docs/                        thesis summary, limitations, model card
```

## Thesis Baseline

The PDF describes:

- crops: banana, chillies, cotton, cucumber, rice, sunflower, sugarcane, tomato
- original images: 24,070
- augmented images: 42,644
- training images: 34,399
- validation images: 8,245
- model comparison: Inception 47%, Xception 62%, CNN 83%, ResNet50 96%
- reported ResNet50 metrics: accuracy 96%, precision 80%, recall 20%, F1 0.94

Those numbers are documented as the thesis baseline. They are not claimed as results
from this reimplementation until the scripts are run on the actual dataset.

## Methodological Fixes

The rebuild keeps the thesis system concept but fixes the parts that matter for a
credible portfolio/research implementation:

- source-image split before augmentation
- reproducible `data/manifest.csv`
- any image claimed by two labels is a hard error, so the same leaf cannot land in
  both train and test
- optional held-out `field_test` split for lab-to-field reporting
- one shared label schema across training, backend, and mobile, written from a single
  function so the copies cannot drift
- model input preprocessing inside the exported graph
- one resize filter (bilinear + antialias) across training, API, and mobile, instead of
  three different resamplers
- class count and input resolution cross-checked between model and schema at every
  boundary, so a stale export fails loudly rather than mislabelling predictions
- best checkpoint kept separate from final-epoch weights
- separate evaluation artifacts in `docs/results`, with a row-normalized confusion matrix
  alongside raw counts
- edge latency measured with warmup iterations and preprocessing timed separately
- explicit limitations instead of relying only on an accuracy headline

See `docs/LIMITATIONS.md` and `docs/MODEL_CARD.md`.

## Tests

```bash
python -m pytest
python -m ruff check .
```

The suite covers the label schema, manifest split and leakage guards, the ONNX inference
wrapper, and the API contract including malformed-upload handling. Tests that need
`onnx`/`onnxruntime` build a small stand-in graph, so no trained weights are required.

## Pitfalls Handled

Each of these is a real failure this codebase hit and now guards against. They are
documented because most of them fail *silently*, which is what makes them worth writing
down rather than just fixing.

### Toolchain

- **`tf2onnx.convert.from_keras` does not work on TF 2.16 / Keras 3.** It reads
  `model.output_names` and imports `tensorflow.python.keras.saving`, neither of which
  exists any more, and most tutorials online still show this call. `export_onnx.py` uses
  `from_function` on a traced `tf.function`, which touches no Keras internals.
- **`TFLiteConverter.from_keras_model` likewise does not accept Keras 3 models.**
  `export_tflite.py` exports a SavedModel with `model.export()` and converts that.
- Python 3.11 only. TensorFlow 2.16 does not support 3.12 or 3.13.

### Silent correctness traps

| Symptom | Cause |
|---|---|
| The same leaf appears in train and test | A folder name matching several labels. Six labels share the source name `Healthy`; `Fresh Leaf`, `Downy Mildew`, `Bacterial Blight`, `Target spot` and `Powdery Mildew` are each shared by two crops. Unqualified folders are now rejected. |
| `best.keras` scores worse than the training log's best epoch | `model.save()` after training overwrites the `ModelCheckpoint` file, and `EarlyStopping(restore_best_weights=True)` only restores when it actually fires — so a full-length run saves the *last* epoch over the best. Final weights now go to `last.keras`. |
| Predictions carry plausible but wrong names | The exported model's class count no longer matches `labels.json`. Nothing errors; `argsort` just indexes a shorter list. Now asserted at export, at API startup, at predict, and at Flutter model load. |
| Accuracy drops on phone photos beyond the field gap | Resize filter mismatch. `package:image`'s `copyResize` defaults to **nearest**, PIL defaults to **bicubic**, `tf.image.resize` defaults to bilinear *without* antialiasing — three different resamplers across three paths. One filter is now pinned everywhere. |
| Retraining at a new resolution breaks inference | `image_size` was written to `labels.json` and never read back. Every surface now reads it instead of hardcoding 224. |

### Service traps

| Symptom | Cause |
|---|---|
| 500 on some uploads | `Image.open` only reads the header, so a truncated file raises later, outside the handler's `try`. `image.load()` now forces the decode inside the guarded block. |
| One request pegs a CPU for a second | A byte-size cap with no pixel cap. A 9000x9000 PNG is a small file and a ~1 s decode. Both caps now apply. |
| Health check green, model dead | `/health` returning 200 regardless of model state makes every container and load-balancer probe useless. It now returns 503, with `/live` for pure process liveness. |
| Misleading latency figures | No warmup, and preprocessing timed as "inference". The first `session.run` in a process pays graph optimization and arena allocation, and PIL decodes lazily on first access. On a 640x480 JPEG the model takes ~0.5 ms and preprocessing ~1.7 ms, so a combined number is mostly measuring PIL. `benchmark_edge.py` discards warmup runs, pre-decodes, and reports the two separately. |
