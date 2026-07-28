from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from crop_disease.labels import CropLabel

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIELD_TEST_SPLIT = "field_test"


@dataclass(frozen=True)
class ManifestRow:
    path: str
    label_id: str
    crop: str
    disease: str
    source_dataset: str
    split: str


class DuplicateImageError(ValueError):
    """Raised when one source image is claimed by more than one label."""


def slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def _image_files(directory: Path) -> list[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(path for path in directory.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def _candidate_dirs(raw_dir: Path, label: CropLabel) -> list[Path]:
    """Folder names that may hold this label's images.

    Every candidate is either the globally unique label id or qualified by crop. A bare
    `raw_dir / label.source_name` is deliberately absent: source names such as "Healthy",
    "Fresh Leaf", "Downy Mildew", "Bacterial Blight", "Target spot" and "Powdery Mildew"
    are shared across crops, so an unqualified match hands the same images to several
    labels at once and leaks them across splits.
    """
    source_slug = slug(label.source_name or label.disease)
    disease_slug = slug(label.disease)
    crop_slug = slug(label.crop)
    return [
        raw_dir / label.id,
        raw_dir / crop_slug / label.id,
        raw_dir / crop_slug / source_slug,
        raw_dir / crop_slug / disease_slug,
        raw_dir / label.crop / label.source_name,
        raw_dir / label.crop / label.disease,
    ]


def discover_images(raw_dir: str | Path, labels: list[CropLabel]) -> dict[str, list[Path]]:
    """Find image files for each label using schema-derived folder names."""
    root = Path(raw_dir)
    discovered: dict[str, list[Path]] = {}
    for label in labels:
        images: set[Path] = set()
        for directory in _candidate_dirs(root, label):
            images.update(_image_files(directory))
        discovered[label.id] = sorted(images)
    return discovered


def find_duplicate_claims(discovered: dict[str, list[Path]]) -> dict[Path, list[str]]:
    """Return every image claimed by more than one label, with the claiming label ids."""
    claims: dict[Path, list[str]] = defaultdict(list)
    for label_id, images in discovered.items():
        for image in images:
            resolved = image.resolve()
            if label_id not in claims[resolved]:
                claims[resolved].append(label_id)
    return {path: label_ids for path, label_ids in claims.items() if len(label_ids) > 1}


def _raise_on_duplicates(duplicates: dict[Path, list[str]]) -> None:
    if not duplicates:
        return
    sample = sorted(duplicates.items())[:5]
    lines = [f"  {path} -> {', '.join(label_ids)}" for path, label_ids in sample]
    if len(duplicates) > len(sample):
        lines.append(f"  ... and {len(duplicates) - len(sample)} more")
    raise DuplicateImageError(
        f"{len(duplicates)} source image(s) are claimed by more than one label. Each image "
        "must belong to exactly one label, otherwise the same leaf lands in different "
        "splits and inflates validation accuracy. Rename the ambiguous folders so they are "
        "qualified by crop (for example data/raw/banana/Healthy, not data/raw/Healthy):\n"
        + "\n".join(lines)
    )


def split_label_images(
    images: list[Path],
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> dict[Path, str]:
    """Deterministically split one label's source images before augmentation."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    if train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction + val_fraction must be less than 1")

    shuffled = list(images)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    if n == 0:
        return {}
    if n == 1:
        return {shuffled[0]: "train"}
    if n == 2:
        return {shuffled[0]: "train", shuffled[1]: "val"}

    n_train = max(1, round(n * train_fraction))
    n_val = max(1, round(n * val_fraction))
    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    assignments = {}
    for index, path in enumerate(shuffled):
        if index < n_train:
            split = "train"
        elif index < n_train + n_val:
            split = "val"
        else:
            split = "test"
        assignments[path] = split
    return assignments


def _relative_path(image_path: Path, project_root: Path) -> str:
    try:
        return image_path.resolve().relative_to(project_root).as_posix()
    except ValueError:
        return image_path.resolve().as_posix()


def build_manifest_rows(
    project_root: str | Path,
    raw_dir: str | Path,
    labels: list[CropLabel],
    source_dataset: str = "local",
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    seed: int = 42,
    require_all_labels: bool = False,
    field_raw_dir: str | Path | None = None,
    field_source_dataset: str | None = None,
) -> list[ManifestRow]:
    """Build a manifest with one row per original image.

    Images found under `field_raw_dir` are held out entirely as the `field_test` split so
    lab-to-field performance can be reported separately; they never enter train/val/test.
    """
    project_root = Path(project_root).resolve()
    discovered = discover_images(raw_dir, labels)
    missing = [label_id for label_id, images in discovered.items() if not images]
    if require_all_labels and missing:
        raise ValueError(f"No images found for labels: {missing}")

    field_discovered: dict[str, list[Path]] = {label.id: [] for label in labels}
    if field_raw_dir is not None:
        field_discovered = discover_images(field_raw_dir, labels)

    # One image belonging to two labels is a data bug, not something to silently split.
    _raise_on_duplicates(find_duplicate_claims(discovered))
    _raise_on_duplicates(find_duplicate_claims(field_discovered))

    train_paths = {image.resolve() for images in discovered.values() for image in images}
    field_paths = {image.resolve() for images in field_discovered.values() for image in images}
    overlap = train_paths & field_paths
    if overlap:
        sample = sorted(str(path) for path in overlap)[:5]
        raise DuplicateImageError(
            f"{len(overlap)} image(s) appear in both --raw-dir and --field-raw-dir. Field "
            "images must be held out completely:\n  " + "\n  ".join(sample)
        )

    rows = []
    for label in labels:
        images = discovered[label.id]
        assignments = split_label_images(
            images,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            seed=seed + label.index,
        )
        for image_path in images:
            rows.append(
                ManifestRow(
                    path=_relative_path(image_path, project_root),
                    label_id=label.id,
                    crop=label.crop,
                    disease=label.disease,
                    source_dataset=source_dataset,
                    split=assignments[image_path],
                )
            )
        for image_path in field_discovered[label.id]:
            rows.append(
                ManifestRow(
                    path=_relative_path(image_path, project_root),
                    label_id=label.id,
                    crop=label.crop,
                    disease=label.disease,
                    source_dataset=field_source_dataset or f"{source_dataset}_field",
                    split=FIELD_TEST_SPLIT,
                )
            )

    rows.sort(key=lambda row: (row.label_id, row.split, row.path))
    if not rows:
        stray = sorted({path.parent.name for path in _image_files(Path(raw_dir))})[:8]
        hint = ""
        if stray:
            hint = (
                f" Found images in folders {stray} that match no label. Folder names must be "
                "either a label_id from the schema (banana_cordana) or nested under the crop "
                "(banana/Cordana); a bare disease name is ambiguous across crops."
            )
        raise ValueError(f"No images found under {raw_dir}.{hint}")
    return rows


def write_manifest(rows: list[ManifestRow], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ManifestRow.__dataclass_fields__))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def read_manifest(path: str | Path) -> list[ManifestRow]:
    manifest_path = Path(path)
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        return [ManifestRow(**row) for row in csv.DictReader(handle)]


def assert_no_split_leakage(rows: list[ManifestRow]) -> None:
    """Fail if any path appears under more than one label or split."""
    by_path: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        by_path[row.path].add((row.label_id, row.split))
    conflicts = {path: claims for path, claims in by_path.items() if len(claims) > 1}
    if conflicts:
        sample = sorted(conflicts.items())[:5]
        lines = [
            f"  {path} -> " + ", ".join(f"{lid}/{split}" for lid, split in sorted(claims))
            for path, claims in sample
        ]
        raise DuplicateImageError(
            f"{len(conflicts)} path(s) appear under multiple label/split pairs:\n"
            + "\n".join(lines)
        )


def summarize_manifest(rows: list[ManifestRow]) -> dict:
    by_split = Counter(row.split for row in rows)
    by_label_split: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        by_label_split[row.label_id][row.split] += 1
    return {
        "total": len(rows),
        "unique_paths": len({row.path for row in rows}),
        "by_split": dict(sorted(by_split.items())),
        "labels": {
            label_id: dict(sorted(counts.items()))
            for label_id, counts in sorted(by_label_split.items())
        },
    }
