#!/bin/bash
# Train Qwen2-VL-2B with risk-level and explanation supervision
# GPU: 4 GPUs
# Output: exp0_checkpoints/Qwen2-VL-2B-Instruct_full/

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_qwen2_vl_2b.log"

cd "$PROJECT_ROOT"
exec >> "$LOG_FILE" 2>&1

source /opt/conda/etc/profile.d/conda.sh >/dev/null 2>&1
conda deactivate >/dev/null 2>&1
conda activate ms_swift

export PYTORCH_ALLOC_CONF=expandable_segments:True
# Every sample contains both task responses for one image. The custom loss
# computes mean risk CE + 1.2 * mean explanation CE, rather than token weights.
train_data_path="./data/sft_data/swift_train_test_data/swift_train_fit.jsonl"
joint_train_data="./data/sft_data/swift_train_test_data/swift_train_joint.jsonl"
python "$PROJECT_ROOT/train/prepare_joint_sft.py" \
    --input "$train_data_path" --output "$joint_train_data" --qa-per-image 15 \
    --on-incomplete exclude --overwrite
NPROC_PER_NODE=4 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift sft \
    --attn_impl flash_attn \
    --model "/path/to/pretrained/Qwen2-VL-2B-Instruct/" \
    --tuner_type full \
    --dataset "$joint_train_data" \
    --val_dataset "./data/sft_data/swift_train_test_data/swift_val_class.jsonl" \
    --torch_dtype bfloat16 \
    --num_train_epochs 4 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --learning_rate 5e-6 \
    --gradient_accumulation_steps 1 \
    --optim adamw_torch \
    --adam_beta1 0.9 \
    --adam_beta2 0.99 \
    --weight_decay 0.01 \
    --seed 42 \
    --data_seed 42 \
    --save_total_limit 4 \
    --logging_steps 5 \
    --max_length 4000 \
    --output_dir "./exp0_checkpoints/Qwen2-VL-2B-Instruct_full/" \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 8 \
    --model_author "xxx" \
    --model_name "Qwen2-VL-2B-Instruct_full_joint_loss" \
    --max_grad_norm 0.9 \
    --external_plugins "$PROJECT_ROOT/train/joint_loss.py" \
    --loss_type risk_explanation_joint \
    --loss_scale default \
    --is_binary_loss_scale false \
    --deepspeed zero3 \
    --freeze_vit false \
    --freeze_aligner false \
    --packing false \
    --predict_with_generate false \
    --metric_for_best_model eval_loss \
    --greater_is_better false \
    --save_strategy epoch \
    --load_best_model_at_end true \
    --max_new_tokens 512 \
    --temperature 0.1 \
    --eval_strategy epoch
