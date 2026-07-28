# Flutter Mobile Client

This folder contains the Flutter source for the thesis-style mobile flow:

1. Select or capture a crop leaf image.
2. Run local TensorFlow Lite inference on device.
3. Show the top predictions with confidence.

The platform folders are intentionally not checked in because Flutter is not installed in this
workspace. Generate them once on a machine with Flutter:

```powershell
cd mobile
flutter create .
flutter pub get
```

## Assets

`assets/model.tflite` and `assets/labels.json` are both produced by the export script, run
from the repository root:

```powershell
python scripts/export_tflite.py --quantize dynamic
```

It writes `models/model.tflite`, copies it to `assets/model.tflite`, and regenerates
`assets/labels.json` from `data/class_schema.csv`. There is no manual copy step, and the
mobile labels cannot drift from the schema the model was trained against — a test in
`tests/test_labels.py` asserts the two `labels.json` files are byte-identical.

`labels.json` is the input contract, not just a name list. `LeafClassifier` reads
`image_size` from it instead of hardcoding 224, and cross-checks the interpreter's own
input and output tensor shapes on load. A stale `model.tflite` therefore throws a
`StateError` at startup rather than producing predictions with the wrong names.

`model.tflite` is gitignored; `labels.json` is tracked so the project builds from a fresh
clone once a model is exported.

```powershell
flutter run
```
