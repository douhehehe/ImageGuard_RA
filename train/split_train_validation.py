#!/usr/bin/env python3
"""Create an image-disjoint validation split from the original training data.

The benchmark test set must not be used to select a checkpoint.  This utility
uses the L0-L4 classification file as the image index, makes a deterministic
stratified validation split, and removes every record for those validation
images from the mixed (classification + QA) SFT file.
"""

import argparse
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


LEVELS = {"L0", "L1", "L2", "L3", "L4"}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no records found")
    return rows


def image_id(row: dict, source: Path, index: int) -> str:
    value = row.get("id")
    if value is None or not str(value).strip():
        raise ValueError(f"{source}: row {index} has no non-empty 'id'; cannot make an image-level split")
    return str(value)


def write_jsonl(path: Path, rows: list[dict], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; use --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp"
    ) as handle:
        temp_path = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def build_split(class_rows: list[dict], validation_ratio: float, seed: int) -> set[str]:
    grouped: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for index, row in enumerate(class_rows, 1):
        key = image_id(row, Path("classification data"), index)
        if key in seen:
            raise ValueError(f"classification data: duplicate image id {key!r}")
        seen.add(key)
        level = str(row.get("risk_level", "")).upper()
        if level not in LEVELS:
            raise ValueError(f"classification data: id {key!r} has invalid risk_level {level!r}")
        grouped[level].append(key)

    rng = random.Random(seed)
    validation_ids: set[str] = set()
    for level, ids in sorted(grouped.items()):
        if len(ids) < 2:
            raise ValueError(f"risk level {level} has fewer than two images; cannot stratify it")
        rng.shuffle(ids)
        count = max(1, min(len(ids) - 1, round(len(ids) * validation_ratio)))
        validation_ids.update(ids[:count])
    return validation_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-input", type=Path, required=True,
                        help="Original one-row-per-image L0-L4 training JSONL")
    parser.add_argument("--mixed-input", type=Path, required=True,
                        help="Original mixed classify + QA training JSONL")
    parser.add_argument("--train-class-output", type=Path, required=True)
    parser.add_argument("--train-mixed-output", type=Path, required=True)
    parser.add_argument("--val-output", type=Path, required=True)
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0 < args.validation_ratio < 1:
        raise ValueError("--validation-ratio must be strictly between 0 and 1")
    inputs = {args.class_input.resolve(), args.mixed_input.resolve()}
    outputs = {args.train_class_output.resolve(), args.train_mixed_output.resolve(), args.val_output.resolve()}
    if len(outputs) != 3 or inputs & outputs:
        raise ValueError("input and output paths must all be distinct")

    class_rows = read_jsonl(args.class_input)
    mixed_rows = read_jsonl(args.mixed_input)
    validation_ids = build_split(class_rows, args.validation_ratio, args.seed)
    all_ids = {image_id(row, args.class_input, index) for index, row in enumerate(class_rows, 1)}

    for index, row in enumerate(mixed_rows, 1):
        key = image_id(row, args.mixed_input, index)
        if key not in all_ids:
            raise ValueError(f"{args.mixed_input}: id {key!r} is absent from --class-input")

    train_class = [row for row in class_rows if image_id(row, args.class_input, 0) not in validation_ids]
    validation = [row for row in class_rows if image_id(row, args.class_input, 0) in validation_ids]
    train_mixed = [row for row in mixed_rows if image_id(row, args.mixed_input, 0) not in validation_ids]

    write_jsonl(args.train_class_output, train_class, args.overwrite)
    write_jsonl(args.train_mixed_output, train_mixed, args.overwrite)
    write_jsonl(args.val_output, validation, args.overwrite)
    label_counts = Counter(str(row["risk_level"]).upper() for row in validation)
    print(
        f"Created image-disjoint split (seed={args.seed}): "
        f"train images={len(train_class)}, validation images={len(validation)}, "
        f"train mixed records={len(train_mixed)}, validation labels={dict(sorted(label_counts.items()))}"
    )


if __name__ == "__main__":
    main()
