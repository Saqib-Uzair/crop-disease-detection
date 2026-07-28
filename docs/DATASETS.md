# Dataset Notes

## Raw Folder Layout

The manifest builder can discover either schema IDs:

```text
data/raw/banana_cordana/image_001.jpg
```

or crop/name folders:

```text
data/raw/banana/Cordana/image_001.jpg
```

The label IDs and accepted source names come from `data/class_schema.csv`.

### Folder names must be unambiguous

A bare disease folder is **rejected**, because source names repeat across crops:

```text
data/raw/Healthy/image_001.jpg          # rejected: which crop?
data/raw/banana/Healthy/image_001.jpg   # accepted
```

Six labels in the schema share the source name `Healthy`; `Fresh Leaf`, `Downy Mildew`,
`Bacterial Blight`, `Target spot` and `Powdery Mildew` are each shared by two. Matching an
unqualified folder would hand the same files to several labels, which puts one physical
leaf in `train` for one label and `test` for another and silently inflates validation
accuracy. `build_manifest.py` therefore refuses to guess:

- any image claimed by two labels raises `DuplicateImageError` listing the conflicts
- a folder matching no label produces an error naming the stray folders

## Manifest Contract

`data/manifest.csv` is generated with one row per original image:

```csv
path,label_id,crop,disease,source_dataset,split
data/raw/banana_cordana/image_001.jpg,banana_cordana,banana,cordana,local,train
data/field_raw/banana/Cordana/field_001.jpg,banana_cordana,banana,cordana,local_field,field_test
```

Rules:

- split before augmentation
- deterministic seed `42` by default, offset per label so labels split independently
- stratified per label
- one row per path; duplicates are a hard error, not a warning
- augmentation is applied only at training time
- commit the manifest for reproducibility if the raw images are externally available

Labels with very few images degrade gracefully: 1 image goes to `train`, 2 go to
`train`/`val`, and 3 or more always yield at least one `test` image, even when that means
overriding the requested fractions.

## Adding Field Evaluation

To measure real deployment risk, keep field images in a separate tree and pass it
explicitly:

```powershell
python scripts/build_manifest.py --raw-dir data/raw --field-raw-dir data/field_raw
```

Everything found under `--field-raw-dir` is written with `split=field_test` and is never
assigned to train/val/test. An image present in both trees is rejected, so field-test
images cannot leak into training. Report on them with:

```powershell
python scripts/evaluate.py --split field_test
```
