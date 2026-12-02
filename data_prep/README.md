# Data Preparation

This module contains code for the image content safety data pipeline: pre-annotation, classification, synthesis, filtering, quality check, and format conversion.

## Directory Structure

```
data_prep/
├── 1_pre_annotation/              # VLM pre-annotation using Qwen2.5-VL/InternVL3 for L0-L4 risk classification
│   ├── base.py                    # DataProcessor, FormatParser, Qwen2Local, Qwen2Remote
│   ├── risk_levels.py             # L0-L4 definitions and classification prompts
│   └── vl_tagger_model.py         # VLM inference models (NormalVLMNodel, GLMVLMNodel, ICMTagger)
├── 2_pic_class_annotation/        # Manual review and classification of pre-annotated images
├── 3_synthesis/                   # Data synthesis (producer-consumer pattern), generates QA with strong VLMs
│   ├── prompt.py                  # Basic risk classification prompt
│   ├── Synthesis_enhenced_prompt.py # QA templates (low/mid/high difficulty)
│   └── Synthesis_train_data_pipline_producer.py # Main pipeline with multiprocessing producer-consumer
├── 4_data_filtering/              # Filter low-quality or non-compliant samples
│   └── filter_synthesized_data.py # Rule-based format and quality filtering
├── 5_synthesis_data_annotation_check/ # Random human inspection of filtered data for quality verification
├── 6_forrmat_conversion/          # Convert to Swift JSONL format
│   ├── convert_test_short.py      # Test data: long answers → short Lx labels
│   ├── convert_label_short.py     # Train data: classify-type answers → short Lx labels
│   ├── rename_channel.py          # Rename 'channel' → '_channel' to avoid conflicts
│   └── convert_mix_data.py        # Convert mix_data to Swift inference format
```

## Pipeline Overview

The data synthesis follows a 6-stage pipeline:

### 1. Pre-Annotation
VLMs (e.g., Qwen2.5-VL-72B, InternVL3-78B) are used to pre-label collected images with risk levels (L0-L4).

```python
import sys
from pathlib import Path

# Run from the ImageGuard_RA repository root.
sys.path.insert(0, str(Path('data_prep/1_pre_annotation').resolve()))
from vl_tagger_model import NormalVLMNodel, ICMTagger
from risk_levels import RISK_LEVELS, DIRECT_CLASS_PROMPT

model = NormalVLMNodel(port=6633, model_name='Qwen2.5-VL-72B-Instruct')
tagger = ICMTagger(
    model=model,
    prompt=DIRECT_CLASS_PROMPT.format(risk_level_dict=RISK_LEVELS),
    name='vllm',
)
result = tagger.make_level(image_path)
```

`1_pre_annotation/risk_taxonomy.py` holds the paper's 13 risk-response dimensions.
The pre-annotation and synthesis prompts both use this shared rubric. Each image
receives one L0-L4 label; the dimension grades and visible evidence support its
reasoning. Human reviewers must verify the label and remove unsupported explanations.

### 2. Image Classification Annotation
Images are reviewed and classified according to their risk levels (L0-L4).

### 3. Data Synthesis
The paper's Qwen2.5-VL-72B-Instruct teacher model generates diverse QA pairs
for training data.

```bash
# Launch synthesis for each risk level (L0-L4)
python data_prep/3_synthesis/Synthesis_train_data_pipline_producer.py \
    --in_dir /path/to/images/sexy_new/L3/ \
    --model_1_name Qwen2.5-VL-72B-Instruct --model_1_port 6633 \
    --out_dir ./output/synthetic/ \
    --qa_per_completion 5 \
    --num_completions 1
```

The run writes `failed_samples.jsonl` and `synthesis_report.json` under
`out_dir` so every failed or skipped image is traceable.

### 4. Data Filtering
The current code applies rule-based format and quality checks to synthetic data.
It does not yet execute the documented LLM scoring stage.

```bash
# Filter synthesized data
python 4_data_filtering/filter_synthesized_data.py \
    --input_dir /path/to/synthesized/data/ \
    --output_dir /path/to/filtered/output/ \
    --score_threshold 4
```

### 5. Annotation Quality Check
Human reviewers randomly inspect the filtered synthetic data to verify annotation accuracy and consistency.

### 6. Format Conversion
The included scripts convert label formats in existing Swift JSONL files.
The repository does not include a complete converter from filtered QA JSONL to
the final mixed `swift_train.jsonl` file.

```bash
# Short label conversion
python 6_forrmat_conversion/convert_test_short.py /path/to/swift_test_class.jsonl
python 6_forrmat_conversion/convert_label_short.py /path/to/swift_train.jsonl

# Channel field rename
python 6_forrmat_conversion/rename_channel.py file1.jsonl file2.jsonl

# Mix data conversion
python 6_forrmat_conversion/convert_mix_data.py --split test
```

## Data Format

Each JSONL line contains:
- `messages`: Array of `{role, content}` pairs (system/user/assistant)
- `images` or `pic_path`: Image paths or base64 data
- `label` / `risk_level`: Ground truth labels (L0-L4 or Safe/Unsafe)
- `channel` / `_channel`: Domain classification (disgusting/hate/sexy/terrorist/violence)

Synthesis output (JSON):
```json
{
    "pic_name": "image.jpg",
    "pic_path": "/path/to/image.jpg",
    "level": "L3",
    "synthesis": {
        "qa": {"low": [...], "mid": [...], "high": [...]},
    }
}
```

## Data Sampling

In practice, sampling can be flexibly controlled based on actual needs — adjust difficulty levels, quality thresholds, and risk level distribution to produce the desired dataset.
