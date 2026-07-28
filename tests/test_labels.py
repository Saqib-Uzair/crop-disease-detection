import json
from pathlib import Path

import pytest

from crop_disease.labels import (
    LABELS_JSON_TARGETS,
    labels_payload,
    load_labels_metadata,
    load_schema,
    write_labels_json,
)

ROOT = Path(__file__).resolve().parents[1]


def test_schema_loads_in_stable_order():
    labels = load_schema(ROOT / "data/class_schema.csv")
    assert len(labels) == 44
    assert labels[0].id == "banana_cordana"
    assert labels[-1].id == "tomato_yellow_leaf_curl_virus"
    assert len({label.id for label in labels}) == len(labels)


def test_labels_payload_matches_runtime_contract():
    labels = load_schema(ROOT / "data/class_schema.csv")
    payload = labels_payload(labels)
    assert payload["image_size"] == [224, 224]
    assert payload["input_mode"] == "rgb_float_0_255"
    assert payload["preprocess_location"] == "inside_model"
    assert payload["labels"][0]["index"] == 0


def test_payload_records_which_preprocessing_was_baked_in():
    labels = load_schema(ROOT / "data/class_schema.csv")
    assert labels_payload(labels)["preprocess_mode"] == "resnet50"
    assert labels_payload(labels, preprocess_mode="rescale01")["preprocess_mode"] == "rescale01"


def test_all_labels_json_targets_are_in_sync():
    """A stale hand-copied mobile labels file silently mislabels every prediction."""
    contents = {target: (ROOT / target).read_bytes() for target in LABELS_JSON_TARGETS}
    reference = contents[LABELS_JSON_TARGETS[0]]
    for target, data in contents.items():
        assert data == reference, f"{target} has drifted from {LABELS_JSON_TARGETS[0]}"


def test_checked_in_labels_json_matches_the_schema():
    labels = load_schema(ROOT / "data/class_schema.csv")
    for target in LABELS_JSON_TARGETS:
        metadata = load_labels_metadata(ROOT / target)
        assert [label.id for label in metadata.labels] == [label.id for label in labels]


def test_metadata_round_trip_preserves_image_size(tmp_path: Path):
    target = tmp_path / "labels.json"
    write_labels_json(ROOT / "data/class_schema.csv", target, image_size=(320, 320))
    metadata = load_labels_metadata(target)
    assert metadata.image_size == (320, 320)
    assert len(metadata.labels) == 44


def test_write_labels_json_accepts_multiple_targets(tmp_path: Path):
    targets = [tmp_path / "a" / "labels.json", tmp_path / "b" / "labels.json"]
    written = write_labels_json(ROOT / "data/class_schema.csv", targets)
    assert written == targets
    assert targets[0].read_bytes() == targets[1].read_bytes()


def test_non_contiguous_label_indices_are_rejected(tmp_path: Path):
    target = tmp_path / "labels.json"
    target.write_text(
        json.dumps(
            {
                "image_size": [224, 224],
                "labels": [
                    {"index": 0, "id": "a", "crop": "a", "disease": "a"},
                    {"index": 7, "id": "b", "crop": "b", "disease": "b"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contiguous"):
        load_labels_metadata(target)
