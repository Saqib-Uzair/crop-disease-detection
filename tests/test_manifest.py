from pathlib import Path

import pytest

from crop_disease.labels import CropLabel, load_schema
from crop_disease.manifest import (
    DuplicateImageError,
    assert_no_split_leakage,
    build_manifest_rows,
    discover_images,
    find_duplicate_claims,
    split_label_images,
    summarize_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_images(directory: Path, count: int, prefix: str = "leaf") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (directory / f"{prefix}_{index}.jpg").write_text("placeholder", encoding="utf-8")


def test_split_label_images_keeps_all_splits_for_enough_images(tmp_path: Path):
    images = [tmp_path / f"image_{index}.jpg" for index in range(10)]
    assignments = split_label_images(images, train_fraction=0.70, val_fraction=0.15, seed=42)
    counts = {}
    for split in assignments.values():
        counts[split] = counts.get(split, 0) + 1
    assert counts == {"train": 7, "val": 2, "test": 1}


def test_build_manifest_discovers_schema_id_directories(tmp_path: Path):
    project = tmp_path
    _write_images(project / "data" / "raw" / "banana_cordana", 4)

    labels = [
        CropLabel(
            index=0,
            id="banana_cordana",
            crop="banana",
            disease="cordana",
            source_name="Cordana",
        )
    ]
    rows = build_manifest_rows(project, project / "data/raw", labels)
    summary = summarize_manifest(rows)
    assert summary["total"] == 4
    assert summary["by_split"] == {"test": 1, "train": 2, "val": 1}
    assert rows[0].path.startswith("data/raw/banana_cordana/")


def test_build_manifest_discovers_crop_nested_directories(tmp_path: Path):
    """The layout the README documents: data/raw/<crop>/<SourceName>/*.jpg."""
    _write_images(tmp_path / "data" / "raw" / "banana" / "Cordana", 4)
    labels = [
        CropLabel(
            index=0,
            id="banana_cordana",
            crop="banana",
            disease="cordana",
            source_name="Cordana",
        )
    ]
    rows = build_manifest_rows(tmp_path, tmp_path / "data/raw", labels)
    assert len(rows) == 4
    assert all(row.label_id == "banana_cordana" for row in rows)


def test_shared_source_name_folder_no_longer_matches_every_crop(tmp_path: Path):
    """A bare data/raw/Healthy folder used to be claimed by all six *_healthy labels."""
    _write_images(tmp_path / "data" / "raw" / "Healthy", 6)
    labels = load_schema(ROOT / "data/class_schema.csv")
    discovered = discover_images(tmp_path / "data/raw", labels)
    assert not find_duplicate_claims(discovered)
    assert all(not images for images in discovered.values())


def test_duplicate_claims_across_labels_are_rejected(tmp_path: Path):
    """Two labels pointing at one folder must fail loudly, not split the same leaf twice."""
    shared = tmp_path / "data" / "raw" / "banana_cordana"
    _write_images(shared, 6)
    labels = [
        CropLabel(index=0, id="banana_cordana", crop="banana", disease="cordana"),
        # A second label whose crop/disease slugs resolve to the same folder.
        CropLabel(index=1, id="banana_other", crop="banana_cordana", disease="x"),
    ]
    # Make the second label's crop-qualified candidate hit the same files.
    _write_images(tmp_path / "data" / "raw" / "banana_cordana" / "x", 2, prefix="dup")

    with pytest.raises(DuplicateImageError, match="claimed by more than one label"):
        build_manifest_rows(tmp_path, tmp_path / "data/raw", labels)


def test_field_images_are_held_out_as_field_test(tmp_path: Path):
    _write_images(tmp_path / "data" / "raw" / "banana_cordana", 10)
    _write_images(tmp_path / "data" / "field_raw" / "banana_cordana", 3, prefix="field")
    labels = [CropLabel(index=0, id="banana_cordana", crop="banana", disease="cordana")]

    rows = build_manifest_rows(
        tmp_path,
        tmp_path / "data/raw",
        labels,
        field_raw_dir=tmp_path / "data/field_raw",
    )
    summary = summarize_manifest(rows)
    assert summary["by_split"] == {"field_test": 3, "test": 1, "train": 7, "val": 2}
    assert summary["total"] == summary["unique_paths"]

    field_rows = [row for row in rows if row.split == "field_test"]
    assert all(row.source_dataset == "local_field" for row in field_rows)
    assert all("field_raw" in row.path for row in field_rows)


def test_field_dir_overlapping_raw_dir_is_rejected(tmp_path: Path):
    shared = tmp_path / "data" / "raw" / "banana_cordana"
    _write_images(shared, 5)
    labels = [CropLabel(index=0, id="banana_cordana", crop="banana", disease="cordana")]
    with pytest.raises(DuplicateImageError, match="both --raw-dir and --field-raw-dir"):
        build_manifest_rows(
            tmp_path,
            tmp_path / "data/raw",
            labels,
            field_raw_dir=tmp_path / "data/raw",
        )


def test_assert_no_split_leakage_catches_conflicting_rows():
    from crop_disease.manifest import ManifestRow

    rows = [
        ManifestRow("a.jpg", "banana_healthy", "banana", "healthy", "local", "train"),
        ManifestRow("a.jpg", "cotton_healthy", "cotton", "healthy", "local", "test"),
    ]
    with pytest.raises(DuplicateImageError, match="multiple label/split pairs"):
        assert_no_split_leakage(rows)


def test_real_schema_produces_no_duplicate_claims_in_nested_layout(tmp_path: Path):
    """Every label in the shipped schema must resolve to a disjoint set of files."""
    labels = load_schema(ROOT / "data/class_schema.csv")
    raw = tmp_path / "data" / "raw"
    for label in labels:
        _write_images(raw / label.crop / label.source_name, 3)
    discovered = discover_images(raw, labels)
    assert not find_duplicate_claims(discovered)
    assert all(len(images) == 3 for images in discovered.values())

    rows = build_manifest_rows(tmp_path, raw, labels, require_all_labels=True)
    assert_no_split_leakage(rows)
    assert len(rows) == 3 * len(labels)
