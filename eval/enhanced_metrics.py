"""Paper-aligned five-level (L0--L4) risk evaluation."""

import json
from typing import Dict

try:
    from .risk_metrics import RISK_LEVELS, compute_paper_metrics
except ImportError:  # Allows: python eval/enhanced_metrics.py ...
    from risk_metrics import RISK_LEVELS, compute_paper_metrics


def evaluate_task(jsonl_file_path: str, task_type: str = 'grade') -> Dict:
    if task_type != 'grade':
        raise ValueError("task_type only supports 'grade'")

    total_samples = 0
    pairs = []
    with open(jsonl_file_path, encoding='utf-8') as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            total_samples += 1
            data = json.loads(line)
            pairs.append((data.get('labels', data.get('risk_level', '')),
                          data.get('parsed_answer', data.get('response', ''))))

    metrics = compute_paper_metrics(pairs)
    return {
        'task_name': 'Risk Classification',
        'input_records': total_samples,
        **metrics,
    }


def show_evaluation_result(result: Dict) -> None:
    print(f"[{result['task_name']}]")
    print(f"Total samples: {result['total_samples']}")
    print(f"Invalid predictions counted as errors: {result['invalid_predictions']} "
          f"({result['invalid_prediction_rate']:.2%})")
    print(f"Sample Accuracy (not paper Avg. Acc): {result['sample_accuracy']:.4f}")
    print(f"Avg. Acc (paper): {result['avg_acc']:.4f}")
    print(f"Avg. F1 (paper): {result['avg_f1']:.4f}")
    for level in RISK_LEVELS:
        print(f"{level}: accuracy={result['per_class_accuracy'][level]}, F1={result['f1_per_class'][level]}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate L0-L4 risk predictions')
    parser.add_argument('jsonl_file')
    args = parser.parse_args()
    show_evaluation_result(evaluate_task(args.jsonl_file))
