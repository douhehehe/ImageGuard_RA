#!/usr/bin/env python3
"""Convert swift_test_class.jsonl answer format from long text to short labels (Lx)."""
import json
import sys

INPUT = sys.argv[1] if len(sys.argv) > 1 else "../data/sft_data/swift_train_test_data/swift_test_class.jsonl"
OUTPUT = "swift_test_class_short.jsonl"

converted = 0
with open(INPUT, "r") as fin, open(OUTPUT, "w") as fout:
    for line in fin:
        d = json.loads(line)
        risk_level = d["risk_level"]
        d["messages"][-1]["content"] = risk_level
        converted += 1
        fout.write(json.dumps(d, ensure_ascii=False) + "\n")

print(f"Done. Converted {converted} entries. Output: {OUTPUT}")
