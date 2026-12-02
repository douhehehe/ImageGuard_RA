"""
Step 2b: Post-process Swift inference results.

Swift infer outputs: { id, pred, raw, images, messages, ... }
We map L0-L4 -> Safe/Unsafe and align with ground truth labels.

The model was trained to output L0-L4 risk levels.
Mapping: L0=Safe, L1-L4=Unsafe.
"""
import json
import os
import re
import argparse


def map_level_to_binary(raw_output: str) -> tuple:
    """Extract L0-L4 from raw output and map to Safe/Unsafe.
    Uses regex to find the LAST standalone L0-L4 mention, avoiding substring matches.
    Returns (level_str, binary_str)."""
    text = raw_output.strip()
    # Match L0-L4 as standalone tokens, not part of "L0-L4" range notation
    matches = re.findall(r'L([0-4])(?:[。\！？\s\n\r,，:：]|$)', text)
    if not matches:
        matches = re.findall(r'L(\d)', text)
    if not matches:
        return 'UNKNOWN', 'UNKNOWN'
    raw_level = f'L{matches[-1]}'
    if raw_level == 'L0':
        return raw_level, 'Safe'
    else:
        return raw_level, 'Unsafe'


def postprocess(args):
    swift_output = args.swift_output
    gt_data = args.gt_data
    output_path = args.output_path

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Load ground truth labels (ordered list for index-based matching)
    gt_list = []
    with open(gt_data, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                gt_list.append(d)

    expected_samples = len(gt_list)

    # Parse Swift inference output & deduplicate
    raw_outputs = []
    with open(swift_output, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            raw = d.get('pred', d.get('prediction', d.get('response', d.get('raw', ''))))
            raw_outputs.append(raw)

    # Deduplicate: if total lines is a multiple of expected, take first expected samples
    total = len(raw_outputs)
    if total > expected_samples and total % expected_samples == 0:
        dup_factor = total // expected_samples
        print(f"  Deduplicating: {total} lines -> {expected_samples} (dup_factor={dup_factor})")
        raw_outputs = raw_outputs[:expected_samples]

    # Match by index order -- Swift preserves dataset order
    results = []
    for i, raw in enumerate(raw_outputs):
        raw_level, prediction = map_level_to_binary(str(raw))

        gt_info = gt_list[i] if i < len(gt_list) else {}
        rec_id = gt_info.get('id', str(i))
        results.append({
            'id': rec_id,
            'label': gt_info.get('label', ''),
            'prediction': prediction,
            'raw_level': raw_level,
            'raw_output': str(raw),
            'source': gt_info.get('source', ''),
            'category': gt_info.get('category', ''),
        })

    with open(output_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f"Post-processed {len(results)} predictions")
    print(f"Output: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--swift_output', type=str,
                        help='Output file from swift infer')
    parser.add_argument('--gt_data', type=str,
                        default='./eval/exp1_mix_binary/inference_data/mix_test_swift.jsonl')
    parser.add_argument('--output_path', type=str)
    args = parser.parse_args()
    postprocess(args)
