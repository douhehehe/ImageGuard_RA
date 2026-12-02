"""
Data processing utilities: file I/O, format parsing, and format conversion.
"""

import json
import os
import re
import time
import copy
import requests
import torch
import numpy as np
import multiprocessing
from tqdm import tqdm


class DataProcessor:
    """File I/O utilities for JSON, JSONL, and plain text files."""

    @classmethod
    def read_jsonl(cls, in_file, keep_json_format=False):
        datas = []
        assert ('txt' in in_file or 'jsonl' in in_file or 'xa' in in_file), 'Unsupported input file format'
        if os.path.isfile(in_file):
            with open(in_file, 'r', encoding='utf-8') as f1:
                for line in f1:
                    if keep_json_format:
                        data_ = line.strip()
                    else:
                        data_ = json.loads(line.strip())
                    datas.append(data_)
        return datas

    @classmethod
    def write_list_to_file(cls, in_data: list, out_file):
        new_data = [i.strip() + '\n' for i in in_data]
        with open(out_file, 'w', encoding='utf-8') as f1:
            f1.writelines(new_data)

    @classmethod
    def read_jsonl_multi_files(cls, in_file_list: list, keep_json_format=False):
        all_datas = []
        for f_ in in_file_list:
            d_ = cls.read_jsonl(f_, keep_json_format=keep_json_format)
            all_datas.extend(d_)
        return all_datas

    @classmethod
    def read_data_line(cls, in_file):
        with open(in_file, 'r', encoding='utf-8') as f1:
            data = f1.readlines()
        return ''.join(data)

    @classmethod
    def read_data_lines_list(cls, in_file):
        with open(in_file, 'r', encoding='utf-8') as f1:
            data = f1.readlines()
        return [i.strip() for i in data]

    def read_prompt(self, in_file):
        with open(in_file, 'r', encoding='utf-8') as f1:
            data = f1.readlines()
        return [i for i in data if len(i.strip()) > 0]

    @classmethod
    def write_json(cls, data, out_file):
        with open(out_file, 'w', encoding='utf-8') as f1:
            json.dump(data, f1, ensure_ascii=False, indent=4)

    @classmethod
    def write_jsonl_single(cls, data: dict, out_file):
        with open(out_file, 'w', encoding='utf-8') as f1:
            f1.write(json.dumps(data, ensure_ascii=False) + '\n')

    @classmethod
    def write_json_line(cls, data, out_file):
        with open(out_file, 'w', encoding='utf-8') as f1:
            for d_ in data:
                try:
                    f1.write(json.dumps(d_, ensure_ascii=False) + '\n')
                except Exception as e:
                    print(e)
                    continue

    @classmethod
    def read_json(cls, in_file: str):
        datas = None
        assert ('json' in in_file or 'jsonl' in in_file), 'Unsupported input file format'
        if os.path.isfile(in_file):
            with open(in_file, 'r', encoding='utf-8') as f1:
                datas = json.load(f1)
        return datas


class FormatParser:
    """Utilities for parsing and extracting structured data from model outputs."""

    @classmethod
    def parse_json_string_str_json_mix(cls, in_json_string, language='zh'):
        assert language in ['zh', 'en']
        try:
            parse_string = in_json_string.split('```json')[-1].split('```')[0].replace('\n', '')
            content_res = json.loads(parse_string)
            return content_res
        except Exception as e:
            return None

    @classmethod
    def parse_json_string_str_json_mix_high(cls, in_json_string, language='zh'):
        assert language in ['zh', 'en']
        try:
            parse_string = re.sub(r'\\(x[0-9a-fA-F]{2})', ' ', in_json_string).split('```json')[-1].split('```')[0].replace('\n', '')
            content_res = json.loads(parse_string)
            return content_res
        except Exception as e:
            return None

    @classmethod
    def extract_final_labels(cls, response_text: str):
        try:
            think, answer = response_text.split('</think>')
        except Exception:
            think = ''
            answer = response_text
        return answer, think.replace('<think>', '')

    def parse_json_string_only_json(self, in_json_string, language='zh'):
        assert language in ['zh', 'en']
        try:
            if language == 'zh':
                parse_string = in_json_string.replace('\n', '').replace(' ', '')
            else:
                parse_string = in_json_string.replace('\n', '')
            content_res = json.loads(parse_string)
            return content_res
        except Exception:
            return None


class LLM:
    def inference(self, prompt, url=None):
        raise NotImplementedError

    def adjust_params(self, **kargs):
        self.__dict__.update(kargs)


class LlmParameter:
    def __init__(
        self,
        temperature=0.7,
        top_k=100,
        top_p=0.7,
        max_tokens=4096,
        do_sample=True,
        repetition_penalty=1.11,
        max_new_tokens=4096
    ):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.do_sample = do_sample
        self.repetition_penalty = repetition_penalty
        self.max_new_tokens = max_new_tokens


class SelectedCausalLM(LLM, DataProcessor, FormatParser, LlmParameter):
    def __init__(
        self,
        model_name,
        bias,
        user_parameter_priority=False,
        temperature=0.7,
        top_k=30,
        top_p=0.7,
        repetition_penalty=1.12,
        max_new_tokens=4096,
        max_tokens=8192,
        do_sample=True
    ):
        if user_parameter_priority:
            super().__init__(
                temperature=temperature, top_k=top_k, top_p=top_p,
                max_tokens=max_tokens, do_sample=do_sample,
                repetition_penalty=repetition_penalty, max_new_tokens=max_new_tokens
            )
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, GenerationConfig
            self.resource_dict = self.read_json(os.path.join(os.getcwd(), 'base', 'resource.json'))['models']
            assert model_name in self.resource_dict, 'Model name out of range or incorrect!'
            model_inform_dict = self.resource_dict.get(model_name)
            max_memory_mapping = {}
            [max_memory_mapping.update({i + bias: '80GB'}) for i in range(model_inform_dict.get('gpu'))]
            self.generation_config = GenerationConfig.from_pretrained(
                model_inform_dict.get('path'), trust_remote_code=True
            )
            super().__init__(
                temperature=temperature if not self.generation_config.temperature else self.generation_config.temperature,
                top_k=top_k if not self.generation_config.top_k else self.generation_config.top_k,
                top_p=top_p if not self.generation_config.top_p else self.generation_config.top_p,
                max_tokens=max_tokens,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty if not self.generation_config.repetition_penalty else self.generation_config.repetition_penalty,
                max_new_tokens=max_new_tokens
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_inform_dict.get('path'),
            trust_remote_code=True,
            cache_dir='/path/to/huggingface/cache/',
            torch_dtype="auto",
            device_map='auto',
            max_memory=max_memory_mapping
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_inform_dict.get('path'), trust_remote_code=True)
        print(f'load model: {model_name} done!')

    def clean_gpu(self):
        self.model.cpu()
        del self.model
        torch.cuda.empty_cache()

    def inference(self, prompt):
        messages = []
        messages.append({"role": "user", "content": prompt})
        input_ids = self.tokenizer.apply_chat_template(
            conversation=messages, max_length=2048, tokenize=True,
            add_generation_prompt=True, return_tensors='pt'
        )
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids.to(self.model.device),
                max_new_tokens=self.max_new_tokens,
                max_length=self.max_tokens,
                repetition_penalty=self.repetition_penalty,
                top_p=self.top_p,
                top_k=self.top_k,
                temperature=self.temperature,
                do_sample=self.do_sample,
                use_cache=True
            )
            response = self.tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
        return response


class Qwen2Local(LLM, DataProcessor, FormatParser):
    def __init__(
        self,
        port=7790,
        temperature=0.6,
        top_k=20,
        top_p=0.6,
        repetion_penalty=1.05,
        max_new_tokens=4096,
        max_tokens=32768,
        do_sample=True,
        url2="http://127.0.0.1:"
    ):
        super().__init__()
        self.url = url2 + str(port) if len(str(port)) else url2
        self.extra_body = {
            "top_k": top_k, "max_tokens": max_tokens, "max_new_tokens": max_new_tokens,
            "top_p": top_p, "do_sample": do_sample, "temperature": temperature,
            "repetition_penalty": repetion_penalty, "stop": ["#&@%*$"],
            "system": ["You are a helpful AI assistant."]
        }

    def use_model(self, query, normal=False):
        in_data = {"query": query}
        if normal:
            extra_body_copy = copy.deepcopy(self.extra_body)
            del extra_body_copy['system']
            del extra_body_copy['stop']
            in_data.update(extra_body_copy)
        else:
            extra_body_copy = copy.deepcopy(self.extra_body)
            extra_body_copy['system'] = ["You are a helpful AI assistant."] * len(query)
            in_data.update(extra_body_copy)
        response = requests.post(self.url, json=in_data).json()['response']
        return response

    def inference(self, prompt, loop_nums=6):
        for _ in range(loop_nums):
            try:
                ans = self.use_model([prompt])
                if isinstance(ans, str):
                    checks = ans
                elif isinstance(ans, list):
                    checks = ans[0]
                if len(checks) > 10:
                    return ans
                continue
            except Exception as e:
                ans = "API call failed"
                print(ans, e)
                time.sleep(1)
                continue
        return "API call failed"

    def robust_inference_batch(self, prompt: list, check_func, bsz=8, check_loop_nums=5, **kwargs):
        assert isinstance(prompt, list)
        answer_list = []
        loops = len(prompt) // bsz + 1
        for loop_ in range(loops):
            start, end = loop_ * bsz, (loop_ + 1) * bsz
            small_batch = prompt[start: end]
            if not small_batch:
                continue
            answer_dict = {}
            all_index, all_index_copy = list(range(len(small_batch))), list(range(len(small_batch)))
            wrong_index = list(range(len(small_batch)))
            for _ in range(check_loop_nums):
                try:
                    small_ans = self.use_model(small_batch)
                    status, wrong_index_this = check_func(small_ans, **kwargs)
                    wrong_index_this = [wrong_index[x] for x in wrong_index_this]
                    right_index = [i for i in all_index if i not in wrong_index_this and i not in answer_dict]
                    [answer_dict.update({j: small_ans[wrong_index.index(j)]}) for j in right_index]
                    if not wrong_index_this or status:
                        break
                    wrong_index = wrong_index_this
                    small_batch = [prompt[i] for i in wrong_index]
                    time.sleep(1)
                except Exception:
                    continue
            right_answer = [answer_dict.get(k) for k in all_index_copy]
            answer_list.extend(right_answer)
        return answer_list

    def inference_batch(self, prompt: list, bsz=8):
        assert isinstance(prompt, list)
        for _ in range(6):
            try:
                answer_list = []
                loops = len(prompt) // bsz + 1
                for loop_ in range(loops):
                    start, end = loop_ * bsz, (loop_ + 1) * bsz
                    small_batch = prompt[start: end]
                    small_ans = self.use_model(small_batch)
                    answer_list.extend(small_ans)
                return answer_list
            except Exception as e:
                ans = "API call failed"
                print(ans, e)
                time.sleep(1)
                continue
        return "API call failed"

    def inference_normal(self, prompt, loop_nums=6):
        for _ in range(loop_nums):
            try:
                ans = self.use_model(prompt, normal=True)
                if isinstance(ans, str):
                    checks = ans
                elif isinstance(ans, list):
                    checks = ans[0]
                if len(checks) > 10:
                    return ans
                continue
            except Exception as e:
                ans = "API call failed"
                print(ans, e)
                time.sleep(1)
                continue
        return "API call failed"


class Qwen2Remote(LLM, DataProcessor, FormatParser, LlmParameter):
    """Client for remote Qwen2 API."""

    def __init__(
        self,
        temperature=0.7,
        top_k=50,
        top_p=0.8,
        max_tokens=4096,
        do_sample=True,
        url="http://xxx.xxx.xxx.xxx:port/v1/chat/completions",
    ):
        super().__init__(temperature=temperature, top_k=top_k, top_p=top_p,
                         max_tokens=max_tokens, do_sample=do_sample)
        self.url = url

    def make_input(self, prompt, history):
        payload = json.dumps({
            "model": "qwen_72B",
            "messages": self.gen_message(prompt, history),
            "max_tokens": 1024,
            "do_sample": True,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": False
        })
        return payload

    def inference(self, prompt, url=None, loop_nums=6):
        history = []
        headers = {'Content-Type': 'application/json', 'Cookie': 'Secure; Secure'}
        for _ in range(loop_nums):
            try:
                payload = self.make_input(prompt, history=history)
                response = requests.request("POST", url if url else self.url, headers=headers, data=payload)
                response.encoding = "utf-8"
                recvdata = json.loads(response.content.decode())
                ans = recvdata['choices'][0]['message']['content']
                return ans
            except Exception as e:
                ans = "API call failed"
                print(ans)
                time.sleep(1)
                continue
        return "API call failed"

    def gen_message(self, prompt, history):
        res = []
        system = "You are a helpful AI assistant."
        res.append({"role": "system", "content": system})
        for query, ans in history:
            res.append({"role": "user", "content": query})
            res.append({"role": "assistant", "content": ans})
        res.append({"role": "user", "content": prompt})
        return res
