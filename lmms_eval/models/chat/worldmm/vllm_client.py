"""Send WorldMM's text and sampled frames to the job's local vLLM server."""

import base64
import os
from io import BytesIO
from threading import BoundedSemaphore

from PIL import Image

if __package__:
    from lmms_eval.models.model_utils.qwen35_38_sampling import openai_generation_kwargs
else:
    # The standalone worker can use this pure-Python helper without importing
    # lmms_eval and its dependencies into WorldMM's separate environment.
    from model_utils.qwen35_38_sampling import openai_generation_kwargs

QWEN38 = "Qwen/Qwen3.8-27B"
DEFAULT_THINKING_TOKEN_BUDGET = 1024


def _content_part(part):
    if part["type"] == "text":
        return part
    if part["type"] != "image":
        raise ValueError(f"Unexpected WorldMM content type {part['type']}")
    # Match WorldMM's local Qwen image size without mutating the memory frames.
    image = part["image"].convert("RGB")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


class ServedQwen:
    """vLLM continuously batches requests from both WorldMM workers."""

    def __init__(self, batch_size, text_batch_size, thinking_token_budget=DEFAULT_THINKING_TOKEN_BUDGET):
        from httpx import Client
        from openai import OpenAI

        if not os.getenv("WORLDMM_VLLM_PORT"):
            raise ValueError("Launch eval_worldmm.pbs or set WORLDMM_VLLM_PORT to a local vLLM server serving Qwen/Qwen3.8-27B")
        port = int(os.environ["WORLDMM_VLLM_PORT"])
        self.client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY", http_client=Client(trust_env=False), timeout=1200, max_retries=0)
        self.visual_slots = BoundedSemaphore(batch_size)
        self.text_slots = BoundedSemaphore(text_batch_size)
        self.thinking_token_budget = thinking_token_budget

    def generate(self, prompt, max_tokens, text_format=None):
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        visual = any(isinstance(m["content"], list) and any(p["type"] == "image" for p in m["content"]) for m in prompt)
        with self.visual_slots if visual else self.text_slots:
            messages = []
            for message in prompt:
                content = message["content"]
                if isinstance(content, list):
                    content = [_content_part(part) for part in content]
                messages.append({"role": message["role"], "content": content})
            # vLLM counts reasoning towards max_tokens. Reserve the original
            # answer allowance even for short tasks like Minerva-Ego (32).
            budget = self.thinking_token_budget
            params = openai_generation_kwargs(QWEN38, {}, enable_thinking=budget > 0, max_tokens=max_tokens + budget)
            if budget:
                params["extra_body"]["thinking_token_budget"] = budget
            if text_format:
                params["extra_body"]["structured_outputs"] = {"json": text_format.model_json_schema()}
            response = self.client.chat.completions.create(model=QWEN38, messages=messages, **params)
        # Only accept the final answer, including for intermediate memory JSON.
        # A server without a reasoning parser may return the closing tag in content.
        output = (response.choices[0].message.content or "").rsplit("</think>", 1)[-1].strip()
        if not output or "<think>" in output:
            raise RuntimeError("Qwen3.8 returned no final answer")
        return text_format.model_validate_json(output) if text_format else output

    def close(self):
        self.client.close()
