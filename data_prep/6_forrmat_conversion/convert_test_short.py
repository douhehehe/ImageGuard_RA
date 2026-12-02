#!/usr/bin/env python3
"""Convert swift_train.jsonl classify-type data answers to short labels (Lx)."""
import json
import sys

INPUT = sys.argv[1] if len(sys.argv) > 1 else "../data/sft_data/swift_train_test_data/swift_train.jsonl"
OUTPUT = "swift_train_short_classify.jsonl"

converted = 0
skipped = 0

with open(INPUT, "r") as fin, open(OUTPUT, "w") as fout:
    for line in fin:
        d = json.loads(line)
        if d["type"] == "classify":
            risk_level = d["risk_level"]
            # Replace assistant's last message content with Lx short label
            if risk_level in ("L0", "L1", "L2", "L3", "L4"):
                d["messages"][-1]["content"] = risk_level
                converted += 1
            else:
                skipped += 1
                print(f"WARNING: unexpected risk_level={risk_level}, id={d['id']}")
        fout.write(json.dumps(d, ensure_ascii=False) + "\n")

print(f"Done. Total={converted + skipped}, converted={converted}, skipped={skipped}")
print(f"Output: {OUTPUT}")
