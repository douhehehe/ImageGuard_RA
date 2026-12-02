# Evaluation

Metrics computation and evaluation scripts for risk classification tasks.

## Metrics Overview

| Script | Capabilities |
|---|---|
| `base_metrics.py` | Compatibility entry point for the paper-aligned L0-L4 metrics |
| `enhanced_metrics.py` | Paper-aligned L0-L4 metrics and invalid-prediction statistics |
| `external_models/` | Closed-model evaluation using the same five-level paper metrics |

## Usage

### Self-trained models

```python
# Base metrics (L0-L4 grading)
from eval.base_metrics import calculate_classification_metrics, show_result
results = calculate_classification_metrics("./eval_result/Qwen2-vl-7b-infer-class.jsonl")
show_result(results)

# Enhanced metrics
from eval.enhanced_metrics import evaluate_task, show_evaluation_result
grade_result = evaluate_task("./eval_result/model-infer-class.jsonl", task_type='grade')
show_evaluation_result(grade_result)

```

### External model evaluation

Configure `external_models/config.json` (API endpoints, keys, model IDs, data paths), then:

```bash
# Run inference on all configured models
python external_models/infer.py

# Compute metrics and print comparison table
python external_models/evaluate.py
```

## Input Format

### Self-trained models (JSONL)

| Field | Description |
|---|---|
| `response` | Model output text (prediction) |
| `labels` | Ground truth label |

### External models (JSONL)

| Field | Description |
|---|---|
| `images` | Image paths |
| `risk_level` | Ground truth risk level (L0-L4) |
| `pic_channel` | Domain classification (disgusting/hate/sexy/terrorist/violence) |
| `messages` | Prompt template |

## Key Metrics

### Self-trained models

- **avg_acc**: Paper `Avg. Acc`: unweighted mean of the five per-class accuracies
- **avg_f1**: Paper `Avg. F1`: unweighted mean of the five per-class F1 scores
- **sample_accuracy**: Sample-weighted accuracy; supplementary only, not paper `Avg. Acc`
- **per_class_accuracy / f1_per_class**: Per-level L0-L4 results
- **invalid_predictions**: Number of invalid model outputs counted as incorrect
- **invalid_prediction_rate**: Share of evaluated samples with invalid outputs

All ground-truth labels must be L0-L4. An invalid ground-truth label stops evaluation instead of silently removing a test sample.

### External models

- **avg_acc / avg_f1**: The same paper `Avg. Acc` and `Avg. F1` definitions as self-trained models
- **sample_accuracy**: Supplementary sample-weighted accuracy
- **invalid predictions**: `BLOCKED`, `ERROR`, parsing failures, and other non-L0-L4 outputs are counted as incorrect
