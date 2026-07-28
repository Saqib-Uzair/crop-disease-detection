# Limitations

## Dataset Availability

The raw images and trained model are not present in this workspace. This repository provides
the implementation needed to rebuild them, but no accuracy result is valid until the pipeline
is run against a specific dataset snapshot.

## Label Ambiguity

The thesis table reports 42 labels, while the extracted tomato row lists 11 tomato labels,
which makes 44 total labels. The project resolves this by making `data/class_schema.csv`
the source of truth.

## Evaluation Risk In The Original Thesis

The thesis reports train and validation counts after augmentation. If augmented variants of
the same source leaf entered both training and validation sets, validation accuracy would be
inflated. This rebuild splits source images first and applies augmentation only to the
training data pipeline.

## Lab-To-Field Generalization

Leaf disease datasets often contain lab-style images with centered leaves and clean
backgrounds. A deployable system should also report field-image performance, where blur,
occlusion, lighting, soil, mixed leaves, and unseen diseases are common.

`build_manifest.py --field-raw-dir` supports a `field_test` split that is held out from
train/val/test entirely, and `evaluate.py --split field_test` reports on it. The split is
only as meaningful as the field photos supplied; with no field directory there is no
field number, and the lab-only metrics should not be presented as deployment performance.

## Preprocessing Parity

Training resizes with `tf.image.resize(..., antialias=True)`. The API uses PIL
`BILINEAR` and the Flutter client uses `Interpolation.average`, which are the closest
equivalents on each platform but not bit-identical. A residual train/serve gap remains,
largest for very high-resolution camera photos reduced to 224 px. Anyone reporting
accuracy from device photos should measure it on device rather than assume the offline
test number transfers.

## Edge Deployment

The thesis discusses edge computing but also states why it was not fully implemented. This
repo provides ONNX/TFLite export and a latency benchmark, but hardware-specific deployment
on Raspberry Pi, Intel NCS2, or Android devices must be validated on the actual device.

`benchmark_edge.py` discards warmup iterations, pre-decodes all images, and reports
preprocessing and model time separately, because the first `session.run` in a process pays
graph optimization and arena allocation. Numbers produced without those controls
overstate steady-state latency. The recorded `environment` block in
`docs/results/edge_benchmark.json` is what makes a latency figure comparable; a latency
claim without the host and execution provider is not meaningful.

## Medical Or Agronomic Advice

The model classifies visual disease labels. It does not diagnose every crop health problem,
estimate severity, recommend pesticide dosage, or replace an agronomist.
