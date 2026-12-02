"""Compatibility entry point for paper-aligned five-level evaluation.

Use this module or ``enhanced_metrics.py`` for Table II/III results. Both
share the same fixed L0--L4 metric definition.
"""

import json
from typing import Dict

try:
    from .risk_metrics import compute_paper_metrics
except ImportError:  # Allows: python eval/base_metrics.py ...
    from risk_metrics import compute_paper_metrics


def calculate_classification_metrics(jsonl_file_path: str) -> Dict:
    """Compute the paper's per-level, Avg. Acc, and Avg. F1 metrics.

    ``parsed_answer`` is preferred when present; otherwise ``response`` is
    parsed. Missing or malformed ground truth raises an error. Malformed model
    outputs are counted as incorrect predictions.
    """
    pairs = []
    with open(jsonl_file_path, 'r', encoding='utf-8') as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            if 'labels' not in data and 'risk_level' not in data:
                raise ValueError(f'line {line_number}: missing ground-truth label')
            pairs.append((
                data.get('labels', data.get('risk_level')),
                data.get('parsed_answer', data.get('response', '')),
            ))
    return compute_paper_metrics(pairs)


def show_result(results: Dict, prefix_str: str = '') -> None:
    print(f'{prefix_str}Paper-aligned Risk Classification Metrics:')
    print(f"Avg. Acc: {results['avg_acc']:.4f}")
    print(f"Avg. F1: {results['avg_f1']:.4f}")
    print(f"Sample Accuracy: {results['sample_accuracy']:.4f}")
    print(f"Invalid predictions counted as errors: {results['invalid_predictions']}")
    for level in ('L0', 'L1', 'L2', 'L3', 'L4'):
        print(f"{level}: accuracy={results['per_class_accuracy'][level]:.4f}, "
              f"F1={results['f1_per_class'][level]:.4f}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Paper-aligned L0-L4 evaluation')
    parser.add_argument('jsonl_file')
    args = parser.parse_args()
    show_result(calculate_classification_metrics(args.jsonl_file))
