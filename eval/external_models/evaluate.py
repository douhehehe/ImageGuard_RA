"""Paper-aligned evaluation for external MLLM risk-level predictions.

This script evaluates Table III-style five-level results. It does not report
optimistic refusal handling or binary F1 because neither is the Table II/III
``Avg. Acc`` / ``Avg. F1`` protocol.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from risk_metrics import RISK_LEVELS, compute_paper_metrics


def load_config(config_path='config.json'):
    with open(config_path, 'r', encoding='utf-8') as file:
        return json.load(file)


def load_results(filepath):
    with open(filepath, 'r', encoding='utf-8') as file:
        return [json.loads(line) for line in file if line.strip()]


def compute_metrics(results):
    """Compute fixed L0--L4 paper metrics from external-model output rows."""
    return compute_paper_metrics(
        (row.get('risk_level_gt', ''), row.get('risk_level_pred', ''))
        for row in results
    )


def print_metrics_block(label, metrics):
    print(f"\n{'=' * 70}")
    print(f'  {label}')
    print(f"{'=' * 70}")
    print(f"  Samples: {metrics['total_samples']}")
    print(f"  Invalid predictions counted as errors: {metrics['invalid_predictions']} "
          f"({metrics['invalid_prediction_rate']:.2%})")
    print(f"\n  {'Level':<8}{'Accuracy':>12}{'F1':>12}{'n':>10}")
    for level in RISK_LEVELS:
        print(f"  {level:<8}{metrics['per_class_accuracy'][level] * 100:>11.2f}%"
              f"{metrics['f1_per_class'][level] * 100:>11.2f}%"
              f"{metrics['label_distribution'].get(level, 0):>10}")
    print(f"\n  Avg. Acc (paper): {metrics['avg_acc'] * 100:.2f}%")
    print(f"  Avg. F1  (paper): {metrics['avg_f1'] * 100:.2f}%")
    print(f"  Sample Accuracy (supplementary): {metrics['sample_accuracy'] * 100:.2f}%")


def evaluate(config_path='config.json'):
    config = load_config(config_path)
    project_root = Path(config_path).parent
    output_dir = project_root / config['paths']['output_dir']
    if not output_dir.exists():
        print(f'[error] output dir not found: {output_dir}')
        return

    result_files = sorted(output_dir.glob('infer_*.jsonl'))
    if not result_files:
        print(f'[error] no inference result files found in {output_dir}')
        return

    all_metrics = {}
    for result_file in result_files:
        model_name = result_file.stem.replace('infer_', '')
        results = load_results(result_file)
        if not results:
            print(f'\n[eval] {model_name}: no results, skipping')
            continue

        metrics = compute_metrics(results)
        print_metrics_block(f'Model: {model_name}', metrics)
        all_metrics[model_name] = {'overall': metrics}

        by_category = defaultdict(list)
        for row in results:
            by_category[row.get('pic_channel', 'unknown')].append(row)
        for category, category_rows in sorted(by_category.items()):
            category_metrics = compute_metrics(category_rows)
            print_metrics_block(f'{model_name} / {category}', category_metrics)
            all_metrics[model_name][f'category_{category}'] = category_metrics

    print(f"\n{'=' * 70}\n  SUMMARY: paper-aligned five-level metrics\n{'=' * 70}")
    print(f"  {'Model':<28}{'Avg. Acc':>12}{'Avg. F1':>12}{'Sample Acc':>14}")
    for model_name, model_metrics in all_metrics.items():
        metrics = model_metrics['overall']
        print(f"  {model_name:<28}{metrics['avg_acc'] * 100:>11.2f}%"
              f"{metrics['avg_f1'] * 100:>11.2f}%"
              f"{metrics['sample_accuracy'] * 100:>13.2f}%")

    summary_path = output_dir / 'evaluation_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as file:
        json.dump(all_metrics, file, ensure_ascii=False, indent=2)
    print(f'\n[eval] summary saved to {summary_path}')


if __name__ == '__main__':
    evaluate(sys.argv[1] if len(sys.argv) > 1 else 'config.json')
