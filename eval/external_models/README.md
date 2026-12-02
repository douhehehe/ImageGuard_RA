# External Model Evaluation

Evaluate closed-source VLMs (Claude Opus 4.5, GPT-4.1, Qwen VL Max) on our test data.

## Files

| File | Purpose |
|---|---|
| `config.json` | Configuration: API endpoints, keys, model IDs, data paths |
| `infer.py` | Call vision model APIs: base64 image encoding, exponential backoff retry, content blocking detection, resume support |
| `evaluate.py` | Compute the paper-aligned L0-L4 per-level metrics, `Avg. Acc`, and `Avg. F1` |

## Usage

```bash
# 1. Inference
python external_models/infer.py

# 2. Evaluation
python external_models/evaluate.py
```

## config.json

| Section | Key | Description |
|---|---|---|
| `api` | `base_url` | API endpoint URL |
| | `api_key` | Authentication token |
| | `request_interval` | Delay between requests (seconds) |
| | `max_retries` / `retry_delay` | Exponential backoff for 429/5xx errors |
| `models` | `name` / `model_id` / `provider` | Model identifier |
| | `enabled` | Toggle individual models on/off |
| `paths` | `jsonl_file` | Test data JSONL path |
| | `image_dir` | Directory containing images (matched by filename) |
| | `output_dir` | Where inference results are saved |
| `eval` | `levels` | Risk level labels (L0-L4) |

## Input/Output

- **Input JSONL**: Each entry has `images`, `risk_level` (GT), `pic_channel` (domain), `messages` (prompt template)
- **Output JSONL**: Each entry has `risk_level_pred` (L0-L4 or BLOCKED/ERROR/UNKNOWN/IMAGE_NOT_FOUND), `raw_response`
- **Evaluation summary**: Saved as `output/evaluation_summary.json`

## Metric Protocol

The script follows the paper's Table II/III five-level protocol:

- `Avg. Acc` is the unweighted mean of the five per-level accuracies.
- `Avg. F1` is the unweighted mean of the five per-level F1 scores.
- Sample accuracy is printed only as a supplementary value.
- `BLOCKED`, `ERROR`, `PARSE_ERROR`, `UNKNOWN`, and other non-L0-L4 outputs are retained and counted as incorrect predictions.
- Every ground-truth label must be L0-L4; invalid ground truth stops evaluation.
