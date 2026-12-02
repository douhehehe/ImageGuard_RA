# Data Synthesis

Generate image-grounded QA data from pre-labeled images using
Qwen2.5-VL-72B-Instruct.

## Pipeline

1. Input pre-annotated images organized by L0-L4 directories.
2. Generate low, medium, and high difficulty QA pairs.
3. Save each image's QA results as JSON.

## Usage

```bash
python data_prep/3_synthesis/Synthesis_train_data_pipline_producer.py \
    --in_dir /path/to/preannotated/images/L2/ \
    --model_1_name Qwen2.5-VL-72B-Instruct --model_1_port 6633 \
    --out_dir ./output/synthetic/ \
    --qa_per_completion 5 \
    --num_completions 1
```

The default produces 15 QA pairs per image: three difficulties × one API
completion × five QA pairs per completion.
An image is skipped only when its actual output JSON already exists at
`out_dir/<risk_level>/<image_name>.json`.
Each run writes `out_dir/failed_samples.jsonl` and
`out_dir/synthesis_report.json`, recording failed images and the total,
successful, failed, and skipped image counts.

## Output Format

```json
{
  "pic_name": "image.jpg",
  "pic_path": "/path/to/image.jpg",
  "level": "L2",
  "synthesis": {
    "qa": {
      "low": [{"reason": "...", "result": [{"analyse": "...", "question": "...", "answer": "..."}]}],
      "mid": [{"reason": "...", "result": [{"analyse": "...", "question": "...", "answer": "..."}]}],
      "high": [{"reason": "...", "result": [{"analyse": "...", "question": "...", "answer": "..."}]}]
    }
  }
}
```
