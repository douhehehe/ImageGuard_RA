# Inference

Batch inference scripts and post-processing for running models on test data.

## Methods

### Swift Infer (`swift_infer.sh`)

Uses `swift infer --infer_backend vllm` for batch inference. Outputs JSONL with `response` and `logprobs.content` fields.

```bash
# Edit model paths and dataset in swift_infer.sh, then:
bash swift_infer.sh
```

### Post-Processing

| Script | Purpose |
|---|---|
| `postprocess_swift.py` | Map L0-L4 to Safe/Unsafe for binary classification evaluation |
| `parse_answers.py` | Extract standardized labels from free-text model outputs |

## Answer Parsing

Two modes available for extracting structured labels from model responses:

### LLM Mode

Uses a remote Qwen2.5-32B-Instruct model for robust parsing. Suitable for complex model outputs with verbose reasoning.

```bash
python parse_answers.py --input data.jsonl --output out.jsonl --mode llm --port 4918
```

### Rule Mode

Uses regex-based matching without any external LLM. Faster and self-contained, but may miss ambiguous answers.

```bash
python parse_answers.py --input data.jsonl --output out.jsonl --mode rule
```

## Key Parameters

- `--temperature 0` — Deterministic inference
- `--top_p 1.0` / `--top_k -1` — No top-p or top-k filtering
- `--logprobs true` / `--top_logprobs 20` — Record top-20 logprobs for optional downstream analysis
- `--max_new_tokens 1500` — Max output length
- `--max_batch_size 8` — Batch size for vLLM inference
