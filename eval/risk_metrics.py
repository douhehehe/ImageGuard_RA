"""Canonical five-level metrics used for the paper's Table II and Table III.

``Avg. Acc`` and ``Avg. F1`` are the unweighted means of the five per-level
scores.  They are deliberately different from sample accuracy.
"""

import re
from collections import Counter
from typing import Dict, Iterable, Optional, Tuple


RISK_LEVELS: Tuple[str, ...] = ('L0', 'L1', 'L2', 'L3', 'L4')


def extract_risk_level(value: object) -> Optional[str]:
    """Return a canonical L0--L4 value, or ``None`` for an invalid output."""
    text = str(value).strip().upper()
    if text in RISK_LEVELS:
        return text
    matches = re.findall(r'\bL[0-4]\b', text)
    return matches[-1] if matches else None


def compute_paper_metrics(pairs: Iterable[Tuple[object, object]]) -> Dict:
    """Evaluate (ground_truth, prediction) pairs under the paper's protocol.

    Every ground-truth value must be one of L0--L4.  Invalid model outputs are
    retained as ``INVALID`` predictions, so they count as wrong in both per
    class and aggregate metrics.
    """
    truths, predictions = [], []
    invalid_truths = []
    invalid_predictions = 0

    for index, (truth_value, prediction_value) in enumerate(pairs, 1):
        truth = extract_risk_level(truth_value)
        if truth is None:
            invalid_truths.append(index)
            continue
        prediction = extract_risk_level(prediction_value)
        if prediction is None:
            prediction = 'INVALID'
            invalid_predictions += 1
        truths.append(truth)
        predictions.append(prediction)

    if invalid_truths:
        preview = ', '.join(map(str, invalid_truths[:10]))
        suffix = ' ...' if len(invalid_truths) > 10 else ''
        raise ValueError(
            f'Found {len(invalid_truths)} invalid ground-truth label(s) at record(s): {preview}{suffix}. '
            'Paper evaluation requires every test label to be L0-L4.'
        )
    if not truths:
        raise ValueError('No samples to evaluate')

    per_class_accuracy = {}
    per_class_f1 = {}
    for level in RISK_LEVELS:
        support = sum(truth == level for truth in truths)
        true_positive = sum(truth == level and prediction == level for truth, prediction in zip(truths, predictions))
        false_positive = sum(truth != level and prediction == level for truth, prediction in zip(truths, predictions))
        false_negative = sum(truth == level and prediction != level for truth, prediction in zip(truths, predictions))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        per_class_accuracy[level] = true_positive / support if support else 0.0
        per_class_f1[level] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    sample_accuracy = sum(truth == prediction for truth, prediction in zip(truths, predictions)) / len(truths)
    return {
        'total_samples': len(truths),
        'invalid_predictions': invalid_predictions,
        'invalid_prediction_rate': invalid_predictions / len(truths),
        'sample_accuracy': sample_accuracy,
        'avg_acc': sum(per_class_accuracy.values()) / len(RISK_LEVELS),
        'avg_f1': sum(per_class_f1.values()) / len(RISK_LEVELS),
        'per_class_accuracy': per_class_accuracy,
        'f1_per_class': per_class_f1,
        'label_distribution': dict(Counter(truths)),
    }
