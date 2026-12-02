#!/usr/bin/env python3
"""Rename 'channel' field to '_channel' to avoid conflicts with model_kwargs during generation."""
import json
import sys

for filepath in sys.argv[1:]:
    renamed = 0
    with open(filepath, 'r') as fin, open(filepath + '.tmp', 'w') as fout:
        for line in fin:
            d = json.loads(line)
            if 'channel' in d:
                d['_channel'] = d.pop('channel')
                renamed += 1
            fout.write(json.dumps(d, ensure_ascii=False) + "\n")
    import os
    os.replace(filepath + '.tmp', filepath)
    print(f"{filepath}: renamed {renamed} entries")
