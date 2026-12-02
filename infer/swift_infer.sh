#!/usr/bin/env bash
# Batch inference using Swift + vLLM backend.
# Outputs JSONL with 'response' and 'logprobs.content' fields.
# Usage: Edit model paths and dataset below, then run.

set -e

test_class_data_path="./data/sft_data/swift_train_test_data/swift_test_class.jsonl"

top_prob_n=20

# --- Base Model Inference ---
base_model=/path/to/your/base/checkpoint/
CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model "$base_model" \
    --infer_backend vllm \
    --val_dataset "$test_class_data_path" \
    --max_new_tokens 1500 \
    --temperature 0 \
    --top_p 1.0 \
    --top_k -1 \
    --result_path ./eval_result/Qwen2_5-VL-3B-no-cot-no-loss-scale-infer-class-ckpt.jsonl \
    --max_batch_size 8 \
    --logprobs true \
    --top_logprobs "$top_prob_n"

# --- SFT Model Inference ---
# Uncomment and edit the following block for SFT model inference:
#
# sft_model=/path/to/your/sft/checkpoint/
# CUDA_VISIBLE_DEVICES=0 \
# swift infer \
#     --model "$sft_model" \
#     --infer_backend vllm \
#     --val_dataset "$test_class_data_path" \
#     --max_new_tokens 1500 \
#     --temperature 0 \
#     --top_p 1.0 \
#     --top_k -1 \
#     --max_batch_size 8 \
#     --result_path ./eval_result/sft-infer-class-with-reason.jsonl &
#
