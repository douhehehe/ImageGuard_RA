"""
Inference script: load JSONL, match images by filename, call vision models,
save raw responses to output files. Supports resume and concurrent model execution.
"""
import json
import re
import sys
import time
import base64
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


_print_lock = threading.Lock()


def log(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


def load_config(config_path="config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_image_index(image_dir):
    log(f"[index] scanning image dir: {image_dir}")
    index = {}
    image_dir = Path(image_dir)
    if not image_dir.exists():
        log(f"[index] WARNING: image dir not found: {image_dir}")
        return index
    for fpath in image_dir.rglob("*"):
        if fpath.is_file():
            index[fpath.name] = str(fpath)
    log(f"[index] found {len(index)} image files")
    return index


def load_jsonl_entries(jsonl_path):
    entries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def extract_filename_from_entry(entry):
    image_path = entry["images"][0]
    return Path(image_path).name


def encode_image_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_mime_type(image_path):
    ext = Path(image_path).suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return mime_map.get(ext, "image/jpeg")


OUTPUT_FORMAT_INSTRUCTION = (
    "\n\nPlease output only the risk level as a single tag (L0, L1, L2, L3, or L4). "
    "Do not provide any explanation, analysis, or other content."
)


def build_payload(model_id, messages, image_path):
    system_content = messages[0]["content"]
    user_text = messages[1]["content"].replace("<image>", "")
    user_text = user_text + OUTPUT_FORMAT_INSTRUCTION

    mime = get_mime_type(image_path)
    b64 = encode_image_base64(image_path)
    data_url = f"data:{mime};base64,{b64}"

    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url},
                    },
                ],
            },
        ],
        "max_tokens": 32,
        "temperature": 0.0,
    }
    return payload


def call_api(base_url, api_key, model_id, payload, max_retries, retry_delay):
    """
    Call API with exponential backoff.
    Returns (response_json, blocked_message) tuple.
    - On 200: (response_json, None)
    - On content-blocked (400 with blocked keywords): (None, error_text)
    - On other failure after retries: (None, "")
    Retries on: network errors, 5xx, 429 rate limits.
    Does NOT retry on 4xx (except 429).
    """
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    BLOCKED_KEYWORDS = [
        "PROHIBITED_CONTENT",
        "data_inspection_failed",
        "inappropriate_content",
        "inappropriate content",
        "content_filter",
        "content filter",
        "prompt_blocked",
        "not allowed",
        "safety",
    ]

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            if resp.status_code == 200:
                return resp.json(), None
            elif resp.status_code == 429:
                wait = retry_delay * (2 ** attempt)
                log(f"  [API] rate limited (429), waiting {wait}s (attempt {attempt+1})")
                time.sleep(wait)
            elif resp.status_code == 400:
                # Check if it's a content blocking (permanent) or other 400
                err_text = resp.text[:500].lower()
                is_blocked = any(kw.lower() in err_text for kw in BLOCKED_KEYWORDS)
                if is_blocked:
                    log(f"  [API] content blocked: {resp.text[:200]}")
                    return None, resp.text[:300]
                else:
                    log(f"  [API] client error 400: {resp.text[:300]}")
                    return None, ""
            elif resp.status_code >= 500:
                wait = retry_delay * (2 ** attempt)
                log(f"  [API] server error {resp.status_code}, waiting {wait}s (attempt {attempt+1}): {resp.text[:200]}")
                time.sleep(wait)
            else:
                log(f"  [API] client error {resp.status_code}: {resp.text[:300]}")
                return None, ""
        except requests.exceptions.Timeout:
            wait = retry_delay * (2 ** attempt)
            log(f"  [API] timeout, waiting {wait}s (attempt {attempt+1})")
            time.sleep(wait)
        except requests.exceptions.RequestException as e:
            wait = retry_delay * (2 ** attempt)
            log(f"  [API] request error: {e}, waiting {wait}s (attempt {attempt+1})")
            time.sleep(wait)

    return None, ""


def parse_response(response, blocked_message=None):
    """
    Extract predicted L0-L4 label from model response.
    - If blocked_message is set: return BLOCKED status
    - If response is None: return ERROR (transient failure, retryable)
    - Otherwise extract L0-L4 via regex, preferring the last match
    """
    if blocked_message:
        return "BLOCKED", blocked_message[:300]
    if response is None:
        return "ERROR", ""
    try:
        content = response["choices"][0]["message"]["content"]
        matches = re.findall(r"\bL[0-4]\b", content)
        if matches:
            return matches[-1], content
        return "UNKNOWN", content
    except (KeyError, IndexError):
        return "PARSE_ERROR", str(response)


def get_output_path(model_name, output_dir):
    safe_name = model_name.replace("/", "_").replace("\\", "_")
    return Path(output_dir) / f"infer_{safe_name}.jsonl"


# Pred values that mean "needs retry" — NOT counted as completed on resume.
# BLOCKED is permanent (content filter), not retryable.
_RETRYABLE_PREDS = {"ERROR", "PARSE_ERROR"}


def load_completed_ids(output_path):
    """
    Load already-completed IDs from output file for resume support.
    Entries with retryable error preds are NOT counted as completed.
    """
    completed = set()
    if Path(output_path).exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        item = json.loads(line)
                        pid = item["id"]
                        pred = item.get("risk_level_pred", "")
                        if pred not in _RETRYABLE_PREDS:
                            completed.add(pid)
                    except (json.JSONDecodeError, KeyError):
                        pass
    return completed


def run_single_model(model_cfg, entries, image_index, api_config, output_dir, request_interval):
    """Run inference for one model. Runs in its own thread."""
    model_id = model_cfg["model_id"]
    model_name = model_cfg["name"]
    output_path = get_output_path(model_name, output_dir)

    completed_ids = load_completed_ids(output_path)
    pending = [e for e in entries if e["id"] not in completed_ids]

    log(f"\n[model] {model_name} — completed: {len(completed_ids)} / {len(entries)}, pending: {len(pending)}")

    if not pending:
        log(f"[model] {model_name} all done, skipping")
        return model_name, len(completed_ids), 0, 0

    success_count = 0
    fail_count = 0

    with open(output_path, "a", encoding="utf-8") as out_f:
        for i, entry in enumerate(pending):
            fname = extract_filename_from_entry(entry)
            image_path = image_index.get(fname)

            if image_path is None:
                result = {
                    "id": entry["id"],
                    "model": model_name,
                    "risk_level_gt": entry["risk_level"],
                    "pic_channel": entry.get("pic_channel", ""),
                    "risk_level_pred": "IMAGE_NOT_FOUND",
                    "raw_response": "",
                    "image_filename": fname,
                }
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()
                continue

            payload = build_payload(model_id, entry["messages"], image_path)
            response, blocked_msg = call_api(
                api_config["base_url"], api_config["api_key"], model_id,
                payload, api_config.get("max_retries", 3), api_config.get("retry_delay", 2),
            )
            pred_label, raw_content = parse_response(response, blocked_msg)

            if pred_label in _RETRYABLE_PREDS:
                fail_count += 1
            else:
                success_count += 1

            result = {
                "id": entry["id"],
                "model": model_name,
                "risk_level_gt": entry["risk_level"],
                "pic_channel": entry.get("pic_channel", ""),
                "risk_level_pred": pred_label,
                "raw_response": raw_content,
                "image_filename": fname,
            }
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_f.flush()

            if (i + 1) % 100 == 0:
                log(f"  [{model_name}] {i+1}/{len(pending)} (ok={success_count} err={fail_count})")

            time.sleep(request_interval)

    log(f"[model] {model_name} done — ok={success_count} err={fail_count}")
    return model_name, len(completed_ids), success_count, fail_count


def run_inference(config_path="config.json"):
    config = load_config(config_path)
    api_config = config["api"]
    paths = config["paths"]

    project_root = Path(config_path).parent
    jsonl_path = project_root / paths["jsonl_file"]
    image_dir = project_root / paths["image_dir"]
    output_dir = project_root / paths["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    image_index = build_image_index(image_dir)
    entries = load_jsonl_entries(jsonl_path)
    log(f"[data] loaded {len(entries)} entries from {jsonl_path}")

    # Image matching check
    unmatched = []
    for entry in entries:
        fname = extract_filename_from_entry(entry)
        if fname not in image_index:
            unmatched.append(fname)
    if unmatched:
        log(f"[data] WARNING: {len(unmatched)} images not found")
        for f in unmatched[:10]:
            log(f"  - {f}")
    else:
        log("[data] all images matched successfully")

    # Filter enabled models
    enabled_models = [m for m in config["models"] if m.get("enabled", True)]
    if not enabled_models:
        log("[error] no enabled models in config")
        return

    log(f"\n[run] {len(enabled_models)} model(s) enabled, running concurrently")
    log(f"[run] total samples: {len(entries)}")

    # Concurrent execution: one thread per model
    interval = api_config.get("request_interval", 0.5)
    with ThreadPoolExecutor(max_workers=len(enabled_models)) as executor:
        futures = {}
        for model_cfg in enabled_models:
            future = executor.submit(
                run_single_model, model_cfg, entries, image_index,
                api_config, output_dir, interval
            )
            futures[future] = model_cfg["name"]

        for future in as_completed(futures):
            name = futures[future]
            try:
                model_name, completed, ok, err = future.result()
            except Exception as e:
                log(f"[model] {name} crashed: {e}")

    log("\n[run] all models finished")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.json"
    run_inference(config_path)
