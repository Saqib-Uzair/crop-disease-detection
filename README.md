# Multi-Crop Disease Detection

Reimplementation of the BE final year project **"IoT Based Multi Crop Disease Detection
System"** from the thesis PDF in the parent directory. The implementation follows the
project's main technical spine:

- ResNet50 transfer learning
- RGB leaf image input resized to `224x224`
- 8 crop groups from the thesis dataset table
- source-image manifest before augmentation
- Keras training, ONNX backend inference, TensorFlow Lite mobile/edge export
- browser demo and Flutter mobile client

Solo re-implementation and methodological revision of my BE final year project
(Mehran University of Engineering & Technology, November 2023), originally completed
with Gul Munir Hassan and Hoor ul Ain under the supervision of Dr. Muhammad Ahsan Ansari.
This repository is independent implementation work: new code, explicit dataset schema,
reproducible split manifest, backend, web client, and mobile client scaffold.

## Results

**Nothing has been trained yet. There are no results to report.**

The pipeline is implemented and tested end to end, but it has not been run against a
dataset, so this table is empty on purpose rather than filled with the thesis numbers:

| Metric | Lab test | Field test |
|---|---|---|
| Accuracy | not measured | not measured |
| Macro-F1 | not measured | not measured |
| Per-class F1 | not measured | not measured |

The point of the rebuild is the gap between those two columns, and the honest statement
today is that the gap is unmeasured. The thesis baseline is quoted further down and is
explicitly not claimed as a result of this code.

## Current State

Code-complete and verified; no dataset and no weights. Put images under `data/raw`, build
`data/manifest.csv`, train, export, then run the API.

**Implemented and covered by tests:**

| Area | State |
|---|---|
| Label schema, 44 labels from thesis Table 4-2 | `data/class_schema.csv` is the source of truth |
| Manifest builder, source-level splits before augmentation | done, with a hard leakage guard |
| Held-out `field_test` split | done, excluded from train/val/test |
| ResNet50 two-stage training | done, never run on real data |
| Evaluation: accuracy, macro-F1, per-class, confusion matrices | done |
| ONNX export with Keras parity check | done |
| TFLite export with interpreter shape check | done |
| FastAPI backend | `/health` `/live` `/labels` `/predict` `/reload` |
| Static web demo | done |
| Flutter client | source only, no platform folders |
| Docker compose | healthcheck + `./models` mount |
| Test suite | 49 tests, `ruff` clean |

**Not done — the remaining work, in priority order:**

1. **No dataset, no trained weights.** Everything below is blocked on this.
2. **No field evaluation.** The `field_test` plumbing exists; the field images do not.
   This is the project's whole point and it is currently unearned.
3. **No deployment.** No public URL.
4. **No `/metrics` endpoint, no prediction cache, no uncertainty threshold, no
   calibration.** A 44-way softmax with no "unknown" class will answer confidently on
   nutrient deficiency, herbicide burn, and any unseen disease.
5. **No multi-seed runs.** Single-seed numbers should not be reported as stable.
6. **No technical report.**

The thesis table says 42 disease labels, but the extracted Table 4-2 text lists 44 labels
because the tomato row continues onto the next page. The editable source of truth is
`data/class_schema.csv`.

A note on the backbone: this follows the thesis spine (ResNet50) so the rebuild is a
like-for-like comparison against the original 96% claim. For deployment a smaller
backbone — EfficientNet-Lite0 or MobileNetV3 — is roughly 5x smaller at comparable
accuracy on this task, and switching is a planned improvement rather than a finished
decision.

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

Use Python 3.11. TensorFlow is pinned for Python 3.11 rather than the Python 3.13
interpreter currently available in this workspace.

```powershell
cd crop-disease-detection
py -3.11 -m venv .venv
.\.venv\Scripts\activate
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

```powershell
python scripts/build_manifest.py --raw-dir data/raw --source-dataset local
python scripts/build_manifest.py --raw-dir data/raw --field-raw-dir data/field_raw
```

This writes `data/manifest.csv`, `models/labels.json` and `mobile/assets/labels.json`
(identical bytes, so the Flutter client can never drift from the trained schema).

### Train and evaluate

```powershell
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

```powershell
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

```powershell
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

```powershell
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

```powershell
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
