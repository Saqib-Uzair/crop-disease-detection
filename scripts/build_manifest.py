from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crop_disease.labels import LABELS_JSON_TARGETS, load_schema, write_labels_json
from crop_disease.manifest import (
    DuplicateImageError,
    assert_no_split_leakage,
    build_manifest_rows,
    summarize_manifest,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a source-image manifest.")
    parser.add_argument(
        "--raw-dir", default="data/raw", help="Folder containing class image folders."
    )
    parser.add_argument(
        "--field-raw-dir",
        default=None,
        help="Optional folder of field-captured images, held out entirely as the field_test split.",
    )
    parser.add_argument(
        "--schema", default="data/class_schema.csv", help="Editable label schema CSV."
    )
    parser.add_argument("--output", default="data/manifest.csv", help="Output manifest CSV.")
    parser.add_argument(
        "--labels-output",
        nargs="+",
        default=list(LABELS_JSON_TARGETS),
        help="Runtime labels JSON targets; all receive identical bytes.",
    )
    parser.add_argument(
        "--source-dataset", default="local", help="Dataset name written to manifest rows."
    )
    parser.add_argument("--field-source-dataset", default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require-all-labels",
        action="store_true",
        help="Fail if any label has zero discovered images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = load_schema(ROOT / args.schema)
    try:
        rows = build_manifest_rows(
            project_root=ROOT,
            raw_dir=ROOT / args.raw_dir,
            labels=labels,
            source_dataset=args.source_dataset,
            train_fraction=args.train_fraction,
            val_fraction=args.val_fraction,
            seed=args.seed,
            require_all_labels=args.require_all_labels,
            field_raw_dir=(ROOT / args.field_raw_dir) if args.field_raw_dir else None,
            field_source_dataset=args.field_source_dataset,
        )
    except (DuplicateImageError, ValueError) as exc:
        # Layout problems are user error, not a bug; report them without a traceback.
        raise SystemExit(f"error: {exc}") from exc

    assert_no_split_leakage(rows)
    write_manifest(rows, ROOT / args.output)
    write_labels_json(
        ROOT / args.schema,
        [ROOT / target for target in args.labels_output],
        image_size=(args.image_size, args.image_size),
    )
    print(json.dumps(summarize_manifest(rows), indent=2))


if __name__ == "__main__":
    main()
