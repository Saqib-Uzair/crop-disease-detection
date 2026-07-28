from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Every inference surface resizes with a bilinear + antialias filter so that API, mobile,
# and edge paths match the training pipeline in crop_disease.datasets.
RESIZE_FILTER = "bilinear_antialias"
INPUT_MODE = "rgb_float_0_255"
PREPROCESS_LOCATION = "inside_model"


@dataclass(frozen=True)
class CropLabel:
    index: int
    id: str
    crop: str
    disease: str
    source_name: str = ""
    notes: str = ""


@dataclass(frozen=True)
class LabelsMetadata:
    """Everything an inference surface needs to feed the exported graph correctly."""

    labels: list[CropLabel] = field(default_factory=list)
    image_size: tuple[int, int] = (224, 224)
    input_mode: str = INPUT_MODE
    preprocess_location: str = PREPROCESS_LOCATION
    preprocess_mode: str = "resnet50"
    resize_filter: str = RESIZE_FILTER

    def __len__(self) -> int:
        return len(self.labels)


def load_schema(schema_path: str | Path) -> list[CropLabel]:
    """Load the editable CSV label schema."""
    path = Path(schema_path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for index, row in enumerate(reader):
            rows.append(
                CropLabel(
                    index=index,
                    id=row["label_id"].strip(),
                    crop=row["crop"].strip(),
                    disease=row["disease"].strip(),
                    source_name=row.get("source_name", "").strip(),
                    notes=row.get("notes", "").strip(),
                )
            )
    if not rows:
        raise ValueError(f"No labels found in {path}")
    seen = set()
    duplicates = []
    for label in rows:
        if label.id in seen:
            duplicates.append(label.id)
        seen.add(label.id)
    if duplicates:
        raise ValueError(f"Duplicate label IDs in {path}: {duplicates}")
    return rows


def labels_payload(
    labels: Iterable[CropLabel],
    image_size: tuple[int, int] = (224, 224),
    preprocess_mode: str = "resnet50",
) -> dict:
    """Create the runtime labels JSON payload.

    `preprocess_mode` records which preprocessing the exported graph baked in, so an
    inference surface can tell a `resnet50` export from a `rescale01` one.
    """
    return {
        "image_size": list(image_size),
        "input_mode": INPUT_MODE,
        "preprocess_location": PREPROCESS_LOCATION,
        "preprocess_mode": preprocess_mode,
        "resize_filter": RESIZE_FILTER,
        "labels": [
            {
                "index": label.index,
                "id": label.id,
                "crop": label.crop,
                "disease": label.disease,
            }
            for label in labels
        ],
    }


# Kept in sync by write_labels_json so the Flutter client can never drift from the
# schema the model was trained against.
LABELS_JSON_TARGETS = ("models/labels.json", "mobile/assets/labels.json")


def write_labels_json(
    schema_path: str | Path,
    output_path: str | Path | Iterable[str | Path],
    image_size: tuple[int, int] = (224, 224),
    preprocess_mode: str = "resnet50",
) -> list[Path]:
    """Write labels metadata beside exported model artifacts.

    Accepts a single path or an iterable of paths; every target receives identical bytes.
    """
    labels = load_schema(schema_path)
    payload = labels_payload(labels, image_size=image_size, preprocess_mode=preprocess_mode)
    text = json.dumps(payload, indent=2) + "\n"

    if isinstance(output_path, (str, Path)):
        targets = [Path(output_path)]
    else:
        targets = [Path(item) for item in output_path]

    written = []
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written


def load_labels_metadata(labels_path: str | Path) -> LabelsMetadata:
    """Load runtime labels JSON including the input contract, not just the class names."""
    path = Path(labels_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = []
    for item in payload["labels"]:
        labels.append(
            CropLabel(
                index=int(item["index"]),
                id=item["id"],
                crop=item["crop"],
                disease=item["disease"],
            )
        )
    labels.sort(key=lambda item: item.index)
    if not labels:
        raise ValueError(f"No labels found in {path}")

    expected = list(range(len(labels)))
    actual = [label.index for label in labels]
    if actual != expected:
        raise ValueError(
            f"Label indices in {path} must be contiguous starting at 0, got {actual}"
        )

    size = payload.get("image_size", [224, 224])
    if len(size) != 2:
        raise ValueError(f"image_size in {path} must have two entries, got {size}")

    return LabelsMetadata(
        labels=labels,
        image_size=(int(size[0]), int(size[1])),
        input_mode=payload.get("input_mode", INPUT_MODE),
        preprocess_location=payload.get("preprocess_location", PREPROCESS_LOCATION),
        preprocess_mode=payload.get("preprocess_mode", "resnet50"),
        resize_filter=payload.get("resize_filter", RESIZE_FILTER),
    )


def load_labels_json(labels_path: str | Path) -> list[CropLabel]:
    """Load just the class list from runtime labels JSON."""
    return load_labels_metadata(labels_path).labels


def label_to_index(labels: Iterable[CropLabel]) -> dict[str, int]:
    return {label.id: label.index for label in labels}


def labels_as_dicts(labels: Iterable[CropLabel]) -> list[dict]:
    return [asdict(label) for label in labels]
