#!/usr/bin/env python3
"""Build paired SFT samples for the exact risk-plus-explanation objective.

Each output row contains one L0-L4 response followed by one explanation
response for the same image.  The two assistant responses use marker values in
``loss_scale`` (1.0 for risk, 2.0 for explanation).  They are markers only:
``joint_loss.py`` recomputes unweighted token CE and applies the paper loss.
"""

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path


LEVELS = {"L0", "L1", "L2", "L3", "L4"}
RISK_MARKER = 1.0
EXPLANATION_MARKER = 2.0


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no records found")
    return rows


def record_id(row: dict, line_number: int) -> str:
    value = row.get("id")
    if value is None or not str(value).strip():
        raise ValueError(f"line {line_number}: missing non-empty image id")
    return str(value)


def last_assistant(messages: list[dict], context: str) -> dict:
    if not isinstance(messages, list) or not messages or messages[-1].get("role") != "assistant":
        raise ValueError(f"{context}: messages must end with an assistant response")
    return messages[-1]


def make_joint(classify_row: dict, qa_row: dict, context: str) -> dict:
    class_messages = copy.deepcopy(classify_row.get("messages"))
    qa_messages = copy.deepcopy(qa_row.get("messages"))
    class_answer = last_assistant(class_messages, f"{context} classify")
    qa_answer = last_assistant(qa_messages, f"{context} QA")

    risk_level = str(classify_row.get("risk_level", "")).upper()
    if risk_level not in LEVELS:
        raise ValueError(f"{context}: invalid risk_level {risk_level!r}")
    if not isinstance(qa_answer.get("content"), str) or not qa_answer["content"].strip():
        raise ValueError(f"{context}: empty QA explanation")

    # Classification output is the short verified L0-L4 label.
    class_answer["content"] = risk_level
    class_answer["loss"] = True
    class_answer["loss_scale"] = RISK_MARKER
    for message in class_messages[:-1]:
        if message.get("role") == "assistant":
            message["loss"] = False
        message.pop("loss_scale", None)

    # The QA record supplies a follow-up user turn and the explanation answer.
    qa_turns = [message for message in qa_messages if message.get("role") != "system"]
    if not qa_turns or qa_turns[-1].get("role") != "assistant":
        raise ValueError(f"{context}: QA messages must contain a non-system assistant turn")
    for message in qa_turns[:-1]:
        if message.get("role") == "assistant":
            message["loss"] = False
        message.pop("loss_scale", None)
        # The image is already present in the first user turn. Repeating the
        # placeholder would require duplicating the image path in Swift data.
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            message["content"] = message["content"].replace("<image>", "").strip()
    qa_turns[-1]["loss"] = True
    qa_turns[-1]["loss_scale"] = EXPLANATION_MARKER

    joint = copy.deepcopy(classify_row)
    joint["type"] = "joint"
    joint["messages"] = class_messages + qa_turns
    joint.pop("difficulty", None)
    return joint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Image-disjoint mixed training JSONL (classify + qa)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qa-per-image", type=int, default=15)
    parser.add_argument(
        "--on-incomplete", choices=("error", "exclude"), default="error",
        help="How to handle images without exactly --qa-per-image QA rows",
    )
    parser.add_argument(
        "--incomplete-report", type=Path,
        help="JSONL manifest for incomplete images; defaults beside --output when --on-incomplete=exclude",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.qa_per_image < 1:
        raise ValueError("--qa-per-image must be positive")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("--input and --output must differ")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} already exists; use --overwrite to replace it")

    classify: dict[str, dict] = {}
    explanations: dict[str, list[dict]] = defaultdict(list)
    source_counts = Counter()
    for line_number, row in enumerate(read_jsonl(args.input), 1):
        task = str(row.get("type", "")).lower()
        key = record_id(row, line_number)
        if task == "classify":
            if key in classify:
                raise ValueError(f"line {line_number}: duplicate classify id {key!r}")
            classify[key] = row
            source_counts["classify"] += 1
        elif task.split("_", 1)[0] in {"qa", "cot", "explanation", "reasoning"}:
            explanations[key].append(row)
            source_counts["explanation"] += 1
        else:
            raise ValueError(f"line {line_number}: unsupported type {task!r}")

    incomplete = []
    complete_ids = []
    for key, class_row in classify.items():
        qa_count = len(explanations.get(key, []))
        if qa_count == args.qa_per_image:
            complete_ids.append(key)
            continue
        incomplete.append({
            "id": key,
            "risk_level": class_row.get("risk_level"),
            "images": class_row.get("images", []),
            "qa_count": qa_count,
            "expected_qa_count": args.qa_per_image,
            "missing_qa_count": max(0, args.qa_per_image - qa_count),
            "reason": "insufficient_qa" if qa_count < args.qa_per_image else "excess_qa",
        })
    for key, qa_rows in explanations.items():
        if key not in classify:
            incomplete.append({
                "id": key,
                "qa_count": len(qa_rows),
                "expected_qa_count": args.qa_per_image,
                "reason": "missing_classify_record",
            })

    if incomplete:
        histogram = Counter(len(rows) for rows in explanations.values())
        message = (
            f"expected exactly {args.qa_per_image} QA records for every classify image; "
            f"found {len(classify)} classify images, {len(explanations)} QA image ids, "
            f"QA-count histogram={dict(histogram)}, incomplete images={len(incomplete)}"
        )
        if args.on_incomplete == "error":
            raise ValueError(message)
        report_path = args.incomplete_report or args.output.with_name(
            f"{args.output.stem}_incomplete.jsonl"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as handle:
            for item in incomplete:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Excluded {len(incomplete)} incomplete image records; repair manifest: {report_path}")
    else:
        complete_ids = list(classify)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for key in complete_ids:
            class_row = classify[key]
            for qa_row in explanations[key]:
                joint = make_joint(class_row, qa_row, f"id {key!r}")
                handle.write(json.dumps(joint, ensure_ascii=False) + "\n")
                written += 1
    print(
        f"Created {written} paired joint samples from {len(complete_ids)} complete training images "
        f"(input: {source_counts['classify']} classify + {source_counts['explanation']} QA records)."
    )


if __name__ == "__main__":
    main()
