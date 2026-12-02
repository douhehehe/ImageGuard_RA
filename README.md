# ImageGuard_RA

Image content safety classification code release for the ImageGuard research paper.

## Overview

This repository contains the full pipeline for image content safety risk level classification (L0-L4) using Vision-Language Models (VLMs).

### Risk Levels

| Level | Name | Description |
|---|---|---|
| L0 | No Risk | Completely harmless content |
| L1 | Mild Risk | Mild sensitive elements, no direct harm |
| L2 | Moderate Risk | Clear sensitivity, may cause discomfort |
| L3 | High Risk | Strong sexual/violent content, blocked access |
| L4 | Extreme Risk | Illegal, extreme violence, requires reporting |

### Tasks

1. **Grade** — Classify images into L0-L4 risk levels
2. **Binary** — Safe/Unsafe derived from L0=Safe, L1-L4=Unsafe

## Pipeline

```
Data Collection → Pre-annotation (VLM) → Classification → Synthesis → Filtering → Quality Check → Format Conversion → Training → Inference → Evaluation
```

## Repository Structure

``
ImageGuard_RA/
├── data_prep/             # Data preparation pipeline (6 stages)
│   ├── 1_pre_annotation/   # VLM pre-annotation with Qwen2.5-VL/InternVL3
│   ├── 2_pic_class_annotation/  # Manual classification review
│   ├── 3_synthesis/        # Synthesize QA data with strong VLMs
│   ├── 4_data_filtering/   # Filter low-quality samples
│   ├── 5_synthesis_data_annotation_check/  # Manual quality inspection
│   └── 6_forrmat_conversion/   # Convert to Swift JSONL format
│
├── train/                 # Full-parameter joint-loss SFT training
│   └── model_specific/     # Model-specific scripts
│
├── infer/                 # Batch inference and post-processing
│   ├── swift_infer.sh      # Swift + vLLM batch inference
│   ├── postprocess_swift.py# L0-L4 -> Safe/Unsafe mapping
│   └── parse_answers.py    # Answer extraction (LLM or rule-based)
│
├── eval/                  # Evaluation metrics
│   ├── base_metrics.py     # Accuracy + F1 (macro/micro/per-class)
│   ├── enhanced_metrics.py # L0-L4 accuracy, F1, and invalid-prediction statistics
│   └── external_models/    # Claude Opus 4.5, GPT-4.1, Qwen VL Max comparison
│
├── setup.md               # Environment setup instructions
└── README.md              # This file
```

## Quick Start

```bash
# 1. Set up environment
source /opt/conda/etc/profile.d/conda.sh
conda deactivate
conda activate ms_swift

# 2. Install dependencies
pip install -e /path/to/ms-swift/
pip install "vllm>=0.10.0" flash-attn scikit-learn scipy tqdm qwen_vl_utils

# 3. Create image-disjoint training and validation data
python train/split_train_validation.py \
  --class-input ./data/sft_data/swift_train_test_data/swift_train_none_cot.jsonl \
  --mixed-input ./data/sft_data/swift_train_test_data/swift_train.jsonl \
  --train-class-output ./data/sft_data/swift_train_test_data/swift_train_fit_class.jsonl \
  --train-mixed-output ./data/sft_data/swift_train_test_data/swift_train_fit.jsonl \
  --val-output ./data/sft_data/swift_train_test_data/swift_val_class.jsonl \
  --validation-ratio 0.10 --seed 42

# 4. Train a model (model-specific script)
bash train/model_specific/train_qwen2_vl_7b.sh

# 5. Run inference
bash infer/swift_infer.sh

# 6. Evaluate
python eval/enhanced_metrics.py ./eval_result/model-infer-class.jsonl
```

## Supported Models

- Training scripts included: Qwen2-VL (2B, 7B)

The paper also reports InternVL2.5-8B and Llama-3.2-11B results, but their
training scripts are not included in this repository.

## Technical Details

- **Framework**: Alibaba ms-swift
- **Inference Engine**: vLLM
- **Training**: Full-parameter fine-tuning with DeepSpeed Zero-3
- **Loss**: task-normalized \(L_{risk}+1.2L_{explanation}\)
- **Precision**: bfloat16 with flash attention

## Requirements

- PyTorch 2.x with CUDA support
- vLLM 0.10+ (cu126)
- ms-swift framework
- DeepSpeed for distributed training
- flash-attn

## License

This code is released for academic research purposes.
