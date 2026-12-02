"""
VLM tagger models for image pre-annotation and risk-level classification.

Provides HTTP client classes for calling vLLM-deployed VLMs (Qwen2.5-VL, GLM-4V, etc.)
with batch inference, retry logic, and JSON answer parsing.
"""

import base64
import requests
import time
import json
import os
import copy
import multiprocessing
import asyncio
import aiohttp
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor

from base import DataProcessor, FormatParser


class BaseVLTagger:
    """Base class for VLM tagger models."""

    def __init__(
        self,
        port: int,
        model_name: str,
        out_num_per_query=1,
        max_multi_processing_num=5,
        temperature=0.8,
        top_k=100,
        top_p=0.8,
        do_sample=True,
        repetition_penalty=1.20,
        max_new_tokens=8192,
    ):
        self.port = port
        self.max_multi_processing_num = max_multi_processing_num
        self.out_num_per_query = out_num_per_query
        self.model_name = model_name
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.do_sample = do_sample
        self.repetition_penalty = repetition_penalty
        self.max_new_tokens = max_new_tokens
        self.url = f"http://127.0.0.1:{str(self.port)}/v1/chat/completions"

    @abstractmethod
    def inference(self, pic, query):
        """Inference for a single image."""
        pass

    @abstractmethod
    def parse_answer(self, in_text):
        """Parse JSON answer from model output."""
        pass


class NormalVLMNodel(BaseVLTagger):
    """Standard VLM tagger using OpenAI-compatible vLLM API."""

    def __init__(
        self,
        port: int,
        model_name: str,
        out_num_per_query=1,
        max_multi_processing_num=5,
        temperature=0.7,
        top_k=100,
        top_p=0.7,
        do_sample=True,
        repetition_penalty=1.2,
        max_new_tokens=10240,
    ):
        super().__init__(
            port=port, model_name=model_name, out_num_per_query=out_num_per_query,
            max_multi_processing_num=max_multi_processing_num,
            temperature=temperature, top_k=top_k, top_p=top_p,
            do_sample=do_sample, repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens
        )

    def encode_image_to_base64(self, image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def inference(self, pic, query):
        base64_pic = self.encode_image_to_base64(pic)
        conversation_s = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_pic}"}},
                    {"type": "text", "text": query}
                ]
            }
        ]
        payload = {
            "model": self.model_name,
            "messages": conversation_s,
            "n": self.out_num_per_query,
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": False
        }
        content = ['' * self.out_num_per_query]
        for _ in range(5):
            try:
                response = requests.post(self.url, json=payload, headers={'content-type': 'application/json'})
                response_data = json.loads(response.text)
                content = [i["message"]["content"] for i in response_data["choices"]]
                for sub_content in content:
                    self.parse_answer(sub_content)  # validate format, retry if broken
                break
            except Exception:
                continue
        return content

    def inference_batch(self, pic_list, query_list):
        """Batch inference using thread pool."""
        p_num = len(pic_list)
        with ThreadPoolExecutor(max_workers=p_num) as pool:
            results = pool.starmap(self.inference, zip(pic_list, query_list))
        return results

    def parse_answer(self, in_text):
        answer, think = FormatParser.extract_final_labels(in_text)
        answer_dict = FormatParser.parse_json_string_str_json_mix_high(answer)
        return answer_dict, think


class GLMVLMNodel(BaseVLTagger):
    """VLM tagger for GLM-style models with async batch support."""

    def __init__(
        self,
        port_list: list,
        model_name: str,
        out_num_per_query=1,
        max_multi_processing_num=5,
        temperature=0.7,
        top_k=100,
        top_p=0.7,
        do_sample=True,
        repetition_penalty=1.2,
        max_new_tokens=8192,
    ):
        super().__init__(
            port=port_list[0], model_name=model_name, out_num_per_query=out_num_per_query,
            max_multi_processing_num=max_multi_processing_num,
            temperature=temperature, top_k=top_k, top_p=top_p,
            do_sample=do_sample, repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens
        )
        self.port_list = port_list

    def inference_atom_single(self, pic, query, url):
        payload = {
            "query": query, "images": pic, "n": self.out_num_per_query,
            "top_k": self.top_k, "max_new_tokens": self.max_new_tokens,
            "top_p": self.top_p, "do_sample": self.do_sample,
            "temperature": self.temperature, "repetition_penalty": self.repetition_penalty,
        }
        for attempt in range(1, 6):
            try:
                response = requests.post(url, json=payload, headers={'content-type': 'application/json'})
                response_data = json.loads(response.text)["response"]
                self.parse_answer(response_data)
                return response_data
            except Exception as e:
                print(e)
                if attempt == 5:
                    raise
        return ""

    async def inference_atom(self, pic, query, url):
        payload = {
            "query": query, "images": pic, "n": self.out_num_per_query,
            "top_k": self.top_k, "max_new_tokens": self.max_new_tokens,
            "top_p": self.top_p, "do_sample": self.do_sample,
            "temperature": self.temperature, "repetition_penalty": self.repetition_penalty,
        }
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as session:
            for attempt in range(1, 6):
                try:
                    async with session.post(url, json=payload, headers={'content-type': 'application/json'}) as resp:
                        resp.raise_for_status()
                        response_data = (await resp.json())["response"]
                        self.parse_answer(response_data)
                        return response_data
                except Exception as e:
                    print(e)
                    if attempt == 5:
                        raise
                    await asyncio.sleep(0.2 * attempt)
        return {"error": str(e)}

    async def _async_inference(self, pic, query):
        url_list = [f"http://127.0.0.1:{str(port_)}" for port_ in self.port_list[:self.out_num_per_query]]
        tasks = [self.inference_atom(pic, query, url) for url in url_list]
        return await asyncio.gather(*tasks)

    def inference_single(self, pic, query, url):
        return self.inference_atom_single(pic, query, url)

    def inference(self, pic, query):
        return asyncio.run(self._async_inference(pic, query))

    async def _async_inference_v2(self, pic_list, query_list):
        tasks_list = []
        for ix in range(len(pic_list)):
            urls = f"http://127.0.0.1:{str(self.port_list[ix])}"
            tasks_ = self.inference_atom(pic_list[ix], query_list[ix], urls)
            tasks_list.append(tasks_)
        return await asyncio.gather(*tasks_list)

    def inference_batch(self, pic_list, query_list):
        return asyncio.run(self._async_inference_v2(pic_list, query_list))

    def parse_answer(self, in_text):
        answer, think = FormatParser.extract_final_labels(in_text)
        answer_dict = FormatParser.parse_json_string_str_json_mix_high(answer)
        return answer_dict, think


class GlmNewVLMNodel(BaseVLTagger):
    """VLM tagger for newer GLM models."""

    def __init__(
        self,
        port: int,
        model_name: str,
        out_num_per_query=1,
        max_multi_processing_num=5,
        temperature=0.7,
        top_k=100,
        top_p=0.7,
        do_sample=True,
        repetition_penalty=1.2,
        max_new_tokens=8192,
    ):
        super().__init__(
            port=port, model_name=model_name, out_num_per_query=out_num_per_query,
            max_multi_processing_num=max_multi_processing_num,
            temperature=temperature, top_k=top_k, top_p=top_p,
            do_sample=do_sample, repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens
        )
        self.url = f"http://127.0.0.1:{str(self.port)}"

    def inference_atom(self, pic, query):
        payload = {
            "query": query, "images": pic, "n": self.out_num_per_query,
            "top_k": self.top_k, "max_new_tokens": self.max_new_tokens,
            "top_p": self.top_p, "do_sample": self.do_sample,
            "temperature": self.temperature, "repetition_penalty": self.repetition_penalty,
        }
        for attempt in range(1, 6):
            try:
                response = requests.post(self.url, json=payload, headers={'content-type': 'application/json'})
                response_data = json.loads(response.text)["response"]
                self.parse_answer(response_data)
                return response_data
            except Exception as e:
                print(e)
                if attempt == 5:
                    raise
        return ""

    def inference(self, pic, query):
        batch_results = self.inference_atom(pic, query)
        res_split_list = [self.parse_answer(i_str) for i_str in batch_results]
        res_list, think_list = zip(*res_split_list)
        final_list = []
        for think_, res_ in zip(think_list, res_list):
            try:
                pred_dict = res_.copy()
                pred_dict.update({'think': think_})
                final_list.append(pred_dict)
            except Exception:
                final_list.append({})
        return final_list

    def parse_answer(self, in_text):
        answer, think = FormatParser.extract_final_labels(in_text)
        answer_dict = FormatParser.parse_json_string_str_json_mix_high(answer)
        return answer_dict, think


class ICMTagger:
    """Wrapper that combines a VLM model with a classification prompt."""

    def __init__(self, model: BaseVLTagger, prompt: str, name: str):
        self.model = model
        self.prompt = prompt
        self.name = name

    def make_level(self, pic_path, **kwargs):
        """Run inference on a single image."""
        final_list = []
        if 'glm' in self.name:
            res = self.model.inference_single(pic=pic_path, query=self.prompt)
        else:
            res = self.model.inference(pic=pic_path, query=self.prompt)
        res_split_list = [self.model.parse_answer(i_str) for i_str in res]
        res_list, think_list = zip(*res_split_list)
        for think_, res_ in zip(think_list, res_list):
            try:
                pred_dict = res_.copy()
                pred_dict.update({'think': think_})
                final_list.append(pred_dict)
            except Exception:
                final_list.append({})
        return final_list

    def batch_make_level(self, pic_list: list):
        """Batch inference with multiprocessing."""
        if 'kimi' in self.name:
            results = []
            for pic_path in pic_list:
                res = self.make_level(pic_path)
                results.append(res)
            return results
        elif 'glm' in self.name:
            results = self.model.inference_batch(
                pic_list, query_list=[self.prompt] * len(pic_list)
            )
            return results
        else:
            p_num = min(self.model.max_multi_processing_num, len(pic_list))
            with multiprocessing.Pool(p_num) as pool:
                results = pool.map(self.make_level, pic_list)
            return results
