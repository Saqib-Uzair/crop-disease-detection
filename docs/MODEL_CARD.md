# Model Card

## Model

ResNet50 transfer-learning image classifier for crop leaf disease labels defined in
`data/class_schema.csv`.

## Intended Use

- Educational and portfolio demonstration of crop disease image classification.
- Offline or API-assisted screening of crop leaf photos.
- Research baseline for comparing source-image split quality, field generalization, and
  edge inference latency.

## Out Of Scope

- Final agronomic diagnosis.
- Disease severity estimation.
- Treatment or pesticide recommendation.
- Non-leaf inputs, mixed crop scenes, fruit images, soil images, or pest-only images unless
  explicitly represented in the training schema.

## Input

- RGB image of one crop leaf.
- Model input tensor: `224x224x3`, float32 RGB values in `[0, 255]`.
- ResNet50 preprocessing is embedded inside the exported model graph.
- Resize filter: bilinear with antialiasing, on every surface.
- `models/labels.json` is the machine-readable form of this contract
  (`image_size`, `input_mode`, `preprocess_mode`, `resize_filter`) and every inference
  surface reads it rather than hardcoding values. Retraining at a different resolution
  therefore propagates to the API and the mobile client automatically.

## Output

Top-K crop disease predictions with confidence values.

The exported class count is checked against `labels.json` at export time, at API startup,
and at Flutter model load. A mismatch fails loudly instead of returning confidently
mislabelled predictions.

## Training Data

Not included. Build `data/manifest.csv` from local raw images using:

```powershell
python scripts/build_manifest.py --raw-dir data/raw
```

## Evaluation

Report at minimum:

- accuracy
- macro precision
- macro recall
- macro F1
- per-class F1
- confusion matrix

Generated evaluation artifacts are written to `docs/results`.

## Known Failure Modes

- Confident predictions on unknown diseases.
- Poor performance on field images if trained only on lab-style leaf images.
- Confusion between visually similar fungal/bacterial symptoms.
- Background bias when datasets use uniform backgrounds.
- Class imbalance that hides weak minority-class performance behind high accuracy.
