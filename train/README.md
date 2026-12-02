# Training

The training code implements the paper objective directly:

\[
\mathcal L=\mathcal L_{\mathrm{risk}}+1.2\mathcal L_{\mathrm{explanation}}.
\]

`prepare_joint_sft.py` converts each training image into paired samples. Every
sample has a short L0-L4 response and one QA explanation response for that same
image. `joint_loss.py` calculates unweighted token cross-entropy separately for
the risk and explanation tokens, averages each term independently, then adds
them with \(\lambda=1.2\). The assistant `loss_scale` values `1.0` and `2.0`
only identify the two task terms; they are not loss weights.

## Files

| File | Purpose |
|---|---|
| `split_train_validation.py` | Creates image-disjoint train/validation files from the original training data |
| `prepare_joint_sft.py` | Creates paired risk-plus-explanation training samples |
| `joint_loss.py` | Swift external plugin implementing the joint loss |
| `model_specific/train_qwen2_vl_2b.sh` | Four-GPU Qwen2-VL-2B training |
| `model_specific/train_qwen2_vl_7b.sh` | Four-GPU Qwen2-VL-7B training |

The paper also reports InternVL2.5-8B and Llama-3.2-11B, but this repository
provides training scripts only for the two Qwen2-VL models listed above.

## Preparation

First split the original training images. This reserves 10% of the original
training images for checkpoint selection and keeps `swift_test_class.jsonl`
fully held out.

```bash
python train/split_train_validation.py \
  --class-input ./data/sft_data/swift_train_test_data/swift_train_none_cot.jsonl \
  --mixed-input ./data/sft_data/swift_train_test_data/swift_train.jsonl \
  --train-class-output ./data/sft_data/swift_train_test_data/swift_train_fit_class.jsonl \
  --train-mixed-output ./data/sft_data/swift_train_test_data/swift_train_fit.jsonl \
  --val-output ./data/sft_data/swift_train_test_data/swift_val_class.jsonl \
  --validation-ratio 0.10 --seed 42
```

Each model-specific training script then creates
`swift_train_joint.jsonl` automatically. It requires exactly 15 QA records per
training image: three difficulty levels times five generated explanations.
The scripts exclude an incomplete image as a whole rather than training on a
partial set of QA pairs. They write its id, image path, risk level, and missing
QA count to `swift_train_joint_incomplete.jsonl`, which is the repair manifest
for regeneration before a later training run.

## Training

```bash
bash train/model_specific/train_qwen2_vl_7b.sh
```

The scripts use full-parameter SFT, four epochs, AdamW (`beta1=0.9`,
`beta2=0.99`, weight decay `0.01`), learning rate `5e-6`, and seed `42`.
Packing is disabled because each paired sample contains two separately
normalized loss terms.

`swift_val_class.jsonl` is used only for validation and best-checkpoint
selection. `swift_test_class.jsonl` is used only in the final inference and
evaluation workflow.
