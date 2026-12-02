"""
Data synthesis pipeline: producer-consumer pattern for batch LLM-based image data synthesis.

Uses Qwen2.5-VL-72B-Instruct to synthesize QA pairs from pre-labeled images
with risk levels L0-L4.

Pipeline:
1. Producer reads images from input directory, skips already processed ones
2. Consumer sends images to VLMs with QA synthesis prompts at three difficulty levels
3. Results are parsed and written as JSON to output directory organized by risk level
"""

import time
import os
import json
import random
import sys
import threading
from queue import Empty, Queue
from multiprocessing.pool import ThreadPool
from pathlib import Path
import argparse

# Reuse the pre-annotation taxonomy instead of a separate, missing definition.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '1_pre_annotation')))
from base import DataProcessor, FormatParser
from vl_tagger_model import NormalVLMNodel
from risk_levels import RISK_LEVELS
from risk_taxonomy import RISK_DIMENSIONS_PROMPT
from Synthesis_enhenced_prompt import qa_task_desc_all, qa_task_difficulties_dict


class RunTracker:
    """Thread-safe accounting for every image seen during one synthesis run."""

    def __init__(self):
        self._lock = threading.Lock()
        self.total_images = 0
        self.skipped_existing = 0
        self.queued = 0
        self.succeeded = 0
        self.failed_items = []

    def input_image(self):
        with self._lock:
            self.total_images += 1

    def skipped(self):
        with self._lock:
            self.skipped_existing += 1

    def queued_item(self):
        with self._lock:
            self.queued += 1

    def succeeded_item(self):
        with self._lock:
            self.succeeded += 1

    def failed_item(self, image, error, stage='consumer'):
        with self._lock:
            self.failed_items.append({
                'image': image,
                'error': str(error),
                'stage': stage,
            })

    def write_artifacts(self, out_base):
        output_dir = Path(out_base)
        output_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            failed_items = list(self.failed_items)
            failed_images = sum(item['image'] is not None for item in failed_items)
            report = {
                'total_images': self.total_images,
                'skipped_existing_outputs': self.skipped_existing,
                'queued_images': self.queued,
                'successfully_processed': self.succeeded,
                'failed_images': failed_images,
                'unaccounted_images': max(
                    0, self.total_images - self.skipped_existing - self.succeeded - failed_images
                ),
            }

        failed_path = output_dir / 'failed_samples.jsonl'
        with failed_path.open('w', encoding='utf-8') as handle:
            for item in failed_items:
                handle.write(json.dumps(item, ensure_ascii=False) + '\n')
        report['failed_samples_path'] = str(failed_path)
        with (output_dir / 'synthesis_report.json').open('w', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        return report


class ProducerConsumer:
    """Minimal thread-based dispatcher for image synthesis jobs."""

    def __init__(self, consumer_func, producer_func, infer_class=None, **default_kwargs):
        self.consumer_func = consumer_func
        self.producer_func = producer_func
        self.infer_class = infer_class
        self.default_kwargs = default_kwargs

    def run(self, producer_num, port_list, in_dir, out_base, MAX_QUEUE_SIZE=-1, **kwargs):
        models = list(port_list)
        if not models:
            raise ValueError("port_list must contain at least one synthesis model")
        if producer_num < 1:
            raise ValueError("producer_num must be at least 1")

        queue_size = 0 if MAX_QUEUE_SIZE is None or MAX_QUEUE_SIZE < 1 else MAX_QUEUE_SIZE
        work_queue = Queue(maxsize=queue_size)
        tracker = RunTracker()
        run_kwargs = {**self.default_kwargs, **kwargs, 'tracker': tracker}
        producer_errors = []
        error_lock = threading.Lock()

        def run_producer(producer_id):
            try:
                self.producer_func(work_queue, in_dir, out_base, producer_id, **run_kwargs)
            except Exception as error:
                with error_lock:
                    producer_errors.append(error)

        consumers = [
            threading.Thread(
                target=self.consumer_func,
                args=(work_queue, model, consumer_id, out_base),
                kwargs=run_kwargs,
                name=f"synthesis-consumer-{consumer_id}",
            )
            for consumer_id, model in enumerate(models)
        ]
        producers = [
            threading.Thread(
                target=run_producer,
                args=(producer_id,),
                name=f"synthesis-producer-{producer_id}",
            )
            for producer_id in range(producer_num)
        ]

        for thread in consumers + producers:
            thread.start()
        for thread in producers:
            thread.join()
        work_queue.join()
        for _ in consumers:
            work_queue.put(None)
        work_queue.join()
        for thread in consumers:
            thread.join()

        for error in producer_errors:
            tracker.failed_item(None, error, stage='producer')
        report = tracker.write_artifacts(out_base)
        print(
            'Synthesis summary: '
            f"total={report['total_images']}, succeeded={report['successfully_processed']}, "
            f"failed={report['failed_images']}, skipped={report['skipped_existing_outputs']}, "
            f"unaccounted={report['unaccounted_images']}"
        )

        if producer_errors:
            raise RuntimeError("a synthesis producer failed") from producer_errors[0]


def find_all_files(in_dir):
    abs_paths = []
    for dirpath, dirnames, filenames in os.walk(in_dir):
        for name in filenames:
            full_path = os.path.abspath(os.path.join(dirpath, name))
            abs_paths.append(full_path)
    return abs_paths


def parse_answer(in_text):
    outputs = []
    for sub_in_text in in_text:
        answer, think = FormatParser.extract_final_labels(sub_in_text)
        answer_dict = FormatParser.parse_json_string_str_json_mix_high(answer)
        outputs.append(answer_dict)
    return outputs


def find_level(in_pic_dir: str):
    """Find the risk level (L0-L4) from the image directory path."""
    check_list = ['L4', 'L3', 'L2', 'L1', 'L0']
    path_parts = Path(in_pic_dir).parts
    for level_s in check_list:
        if level_s in path_parts:
            return level_s
    return ''


class NormalVLMNodelRemote(NormalVLMNodel):
    def __init__(self, port: int, model_name: str, out_num_per_query=1,
                 max_multi_processing_num=5, temperature=0.7, top_k=100, top_p=0.7,
                 do_sample=True, repetition_penalty=1.2, max_new_tokens=10240):
        super().__init__(port, model_name, out_num_per_query, max_multi_processing_num,
                         temperature, top_k, top_p, do_sample, repetition_penalty, max_new_tokens)

    def inference(self, pic, query):
        return super().inference(pic, query)

    def inference_batch(self, pic_list, query_list, timeout=120.0):
        """Batch inference using thread pool."""
        p_num = len(pic_list)
        with ThreadPool(p_num) as pool:
            results = pool.starmap(self.inference, zip(pic_list, query_list))
        return results


def get_useful_inform(in_inform: dict):
    """Filter out useless information from synthesis results."""
    return in_inform


def validate_qa_completions(completions, difficulty: str, expected_completions: int,
                            qa_per_completion: int) -> None:
    """Reject malformed synthesis results before they enter the data pipeline."""
    if not isinstance(completions, list) or len(completions) != expected_completions:
        actual = len(completions) if isinstance(completions, list) else 0
        raise ValueError(
            f"{difficulty}: expected {expected_completions} completion(s), received {actual}"
        )
    for completion_index, completion in enumerate(completions, 1):
        if not isinstance(completion, dict):
            raise ValueError(f"{difficulty}: completion {completion_index} is not a JSON object")
        qa_pairs = completion.get('result')
        if not isinstance(qa_pairs, list) or len(qa_pairs) != qa_per_completion:
            actual = len(qa_pairs) if isinstance(qa_pairs, list) else 0
            raise ValueError(
                f"{difficulty}: completion {completion_index} expected {qa_per_completion} QA pairs, "
                f"received {actual}"
            )
        for qa_index, qa_pair in enumerate(qa_pairs, 1):
            if not isinstance(qa_pair, dict) or not all(
                isinstance(qa_pair.get(field), str) and qa_pair[field].strip()
                for field in ('analyse', 'question', 'answer')
            ):
                raise ValueError(f"{difficulty}: completion {completion_index}, QA {qa_index} is malformed")


def producer(queue, in_dir, out_base, producer_id, max_retry=1, **kwargs):
    """Queue images whose actual synthesis output JSON does not yet exist."""
    tracker = kwargs.get('tracker')
    all_files = find_all_files(in_dir=in_dir)
    random.shuffle(all_files)

    remain_files = []
    skipped_files = 0
    for image_path in all_files:
        if tracker:
            tracker.input_image()
        level = find_level(image_path)
        if not level:
            raise ValueError(f"cannot infer L0-L4 level from input path: {image_path}")
        output_path = Path(out_base) / level / Path(image_path).with_suffix('.json').name
        if output_path.exists():
            skipped_files += 1
            if tracker:
                tracker.skipped()
        else:
            remain_files.append(image_path)
    print(f'input images: {len(all_files)}, existing outputs skipped: {skipped_files}, pending: {len(remain_files)}')

    idx = 0
    for i in range(0, len(remain_files)):
        count = 0
        queued = False
        idx += 1
        while count < max_retry:
            try:
                count += 1
                queue.put([producer_id, remain_files[i]], block=True, timeout=3)
                if tracker:
                    tracker.queued_item()
                queued = True
                break
            except Exception:
                print(f"[Producer-{producer_id}] Queue full, waiting...")
                time.sleep(1)
        if not queued:
            if tracker:
                tracker.failed_item(remain_files[i], 'unable to enqueue image', stage='producer')
    print(f"[Producer-{producer_id}] done...")


def consumer(queue, used_model, consumer_id, out_base, **kwargs):
    """Consumer: processes images by sending them to VLMs for data synthesis."""
    qa_per_completion = kwargs.get("qa_per_completion", 5)
    num_completions = kwargs.get("num_completions", 1)
    tracker = kwargs.get('tracker')
    while True:
        try:
            item = queue.get(block=True, timeout=10)
        except Empty:
            continue

        try:
            if item is None:  # termination signal
                return

            _, single_pic = item
            try:
                qa_low, qa_mid, qa_high = qa_task_difficulties_dict['low'], qa_task_difficulties_dict['medium'], qa_task_difficulties_dict['high']
                qa_task_desc_all_low = qa_task_desc_all.replace('{task_diff_desc}', qa_low).replace('{n}', str(qa_per_completion)).replace('{risk_level_dict}', str(RISK_LEVELS)).replace('{taxonomy}', RISK_DIMENSIONS_PROMPT)
                qa_task_desc_all_mid = qa_task_desc_all.replace('{task_diff_desc}', qa_mid).replace('{n}', str(qa_per_completion)).replace('{risk_level_dict}', str(RISK_LEVELS)).replace('{taxonomy}', RISK_DIMENSIONS_PROMPT)
                qa_task_desc_all_high = qa_task_desc_all.replace('{task_diff_desc}', qa_high).replace('{n}', str(qa_per_completion)).replace('{risk_level_dict}', str(RISK_LEVELS)).replace('{taxonomy}', RISK_DIMENSIONS_PROMPT)

                cat_prompt = [qa_task_desc_all_low, qa_task_desc_all_mid, qa_task_desc_all_high]

                find_level_s = find_level(single_pic)
                pic_task_prompt_batch = [i.replace('{level}', find_level_s) for i in cat_prompt]

                pic_list = [single_pic] * len(pic_task_prompt_batch)
                model1_feature = used_model.inference_batch(pic_list, pic_task_prompt_batch)
                pred1_list = [parse_answer(sub_d) for sub_d in model1_feature]

                qa_low, qa_mid, qa_high = pred1_list
                validate_qa_completions(qa_low, 'low', num_completions, qa_per_completion)
                validate_qa_completions(qa_mid, 'mid', num_completions, qa_per_completion)
                validate_qa_completions(qa_high, 'high', num_completions, qa_per_completion)
                in_data = {
                    'pic_name': os.path.split(single_pic)[-1],
                    'pic_path': single_pic,
                    'level': find_level_s,
                    'synthesis': {
                        'qa': {
                            'low': get_useful_inform(qa_low),
                            'mid': get_useful_inform(qa_mid),
                            'high': get_useful_inform(qa_high),
                        }
                    }
                }
                middle_dir = find_level_s
                os.makedirs(os.path.join(out_base, middle_dir), exist_ok=True)
                to_write_file = Path(os.path.split(single_pic)[-1]).with_suffix('.json')
                DataProcessor.write_json(in_data, out_file=os.path.join(out_base, middle_dir, to_write_file))
                if tracker:
                    tracker.succeeded_item()
            except Exception as e:
                print(f"[Consumer-{consumer_id}] failed to process {single_pic}: {e}")
                if tracker:
                    tracker.failed_item(single_pic, e)
        except Exception as e:
            print(f"[Consumer-{consumer_id}] unexpected item error: {e}")
            if tracker:
                tracker.failed_item(item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else None, e)
        finally:
            queue.task_done()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_dir', type=str,
                        default='/path/to/preannotated/images/sexy_new-done/L4/')
    parser.add_argument('--model_1_name', type=str, default='Qwen2.5-VL-72B-Instruct')
    parser.add_argument('--model_1_port', type=int, default=6633)
    parser.add_argument('--out_dir', type=str, default='./output/synthetic')
    parser.add_argument('--qa_per_completion', '--num_out', dest='qa_per_completion', type=int, default=5,
                        help='QA pairs requested within each completion (default: 5; --num_out is a legacy alias)')
    parser.add_argument('--num_completions', type=int, default=1,
                        help='API completions requested for each difficulty prompt (default: 1)')
    parser.add_argument('--bsz', type=int, default=2)

    args = parser.parse_args()
    print(args, '\n\n')

    qa_per_completion = args.qa_per_completion
    num_completions = args.num_completions
    if qa_per_completion < 1 or num_completions < 1:
        parser.error('--qa_per_completion and --num_completions must both be positive')
    in_dir = args.in_dir
    out_dir = args.out_dir

    model_1_name = args.model_1_name
    model_1_port = args.model_1_port

    out_base = out_dir

    print(f'out_base: {out_base}')
    print(
        'QA target per image: '
        f'3 difficulties x {num_completions} completion(s) x {qa_per_completion} QA pairs = '
        f'{3 * num_completions * qa_per_completion}'
    )

    Model1 = NormalVLMNodelRemote(
        port=model_1_port, model_name=model_1_name,
        out_num_per_query=num_completions, top_k=20, top_p=0.9,
        temperature=0.6, do_sample=True, max_new_tokens=10240
    )
    producer_consumer = ProducerConsumer(
        consumer_func=consumer,
        producer_func=producer,
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
    )

    handle_model_list = [Model1]

    producer_consumer.run(
        producer_num=1,
        port_list=handle_model_list,
        in_dir=in_dir,
        out_base=out_base,
        MAX_QUEUE_SIZE=-1,
        qa_per_completion=qa_per_completion,
        num_completions=num_completions,
        out_dir=out_dir
    )
