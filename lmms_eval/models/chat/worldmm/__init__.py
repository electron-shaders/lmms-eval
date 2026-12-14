"""MINERVA-Ego and M3-Bench-Robot adapter for the sibling WorldMM checkout."""

import asyncio
import json
import os
import subprocess
from pathlib import Path

from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.qwen35_38_sampling import thinking_enabled

from .vllm_client import DEFAULT_THINKING_TOKEN_BUDGET, QWEN38


@register_model("worldmm")
class WorldMMModel(lmms):
    is_simple = False

    def __init__(
        self, worldmm_path="", worldmm_python="", cache_dir="", model_name=QWEN38, max_rounds=5, batch_size=1, text_batch_size=None, num_workers=1, enable_thinking=True, thinking_token_budget=DEFAULT_THINKING_TOKEN_BUDGET, **kwargs
    ):
        super().__init__()
        self.root = Path(worldmm_path or Path(__file__).resolve().parents[5] / "WorldMM").expanduser().resolve()
        self.python = Path(worldmm_python or self.root / ".venv/bin/python").expanduser().absolute()
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None
        self.model_name = model_name
        self.thinking_token_budget = 0
        if model_name == QWEN38 and thinking_enabled(enable_thinking):
            self.thinking_token_budget = int(thinking_token_budget)
            if self.thinking_token_budget < 1:
                raise ValueError("thinking_token_budget must be positive when thinking is enabled")
        self.max_rounds = int(max_rounds)
        self.batch_size = int(batch_size)
        self.text_batch_size = self.batch_size if text_batch_size is None else int(text_batch_size)
        self.num_workers = int(num_workers)
        if min(self.max_rounds, self.batch_size, self.text_batch_size, self.num_workers) < 1:
            raise ValueError("max_rounds, batch_size, text_batch_size and num_workers must be positive")

    def generate_until(self, requests):
        by_task = {}
        for i, request in enumerate(requests):
            _, doc_to_messages, gen_kwargs, doc_id, task, split = request.args
            doc = self.task_dict[task][split][doc_id]
            parts = [part for message in doc_to_messages(doc) if message["role"] == "user" for part in message["content"]]
            videos = [part["url"] for part in parts if part["type"] == "video"]
            prompt = "\n".join(part["text"] for part in parts if part["type"] == "text")
            if len(videos) != 1 or not prompt:
                raise ValueError("WorldMM requires one local video and a question")
            # Robot's doc_to_messages supplies a timestamp-trimmed MP4. Group
            # by that path, never by the untrimmed source or shared video ID.
            video = str(Path(videos[0]).expanduser().resolve(strict=True))
            template = "m3_bench_robot" if task == "m3_bench_robot" else "minerva_ego"
            by_video = by_task.setdefault(template, {})
            max_tokens = gen_kwargs.get("max_new_tokens", 1024 if template == "m3_bench_robot" else 32)
            # Let WorldMM format Query and Choices once for both retrieval and
            # answering. The task's preformatted text already includes choices.
            if task == "minerva_ego":
                choices = {letter: str(doc[f"answer_choice_{n}"]).strip() for n, letter in enumerate("ABCDE")}
                query = {"query": doc["question"].strip(), "choices": choices}
            else:
                query = {"query": prompt}
            by_video.setdefault(video, []).append((i, query, max_tokens))

        answers = {}
        for template, by_video in by_task.items():
            answers.update(asyncio.run(self._run_workers(by_video, template)))
        return [answers[str(i)] for i in range(len(requests))]

    async def _run_workers(self, by_video, template):
        # Respect PBS device ordering, including GPU UUIDs. Never split one
        # video's questions across processes writing to the same memory cache.
        count = min(self.num_workers, len(by_video))
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = [str(i) for i in range(count)] if visible is None else [s.strip() for s in visible.split(",")][:count]
        if len(set(devices)) != count or any(d in ("", "-1") for d in devices):
            raise ValueError(f"WorldMM needs {count} distinct GPUs, got CUDA_VISIBLE_DEVICES={visible!r}")

        # File size approximates how much video needs captioning.
        shards = {device: {} for device in devices}
        loads = dict.fromkeys(devices, 0)
        sizes = {video: os.path.getsize(video) for video in by_video}
        for video in sorted(by_video, key=sizes.get, reverse=True):
            device = min(devices, key=loads.get)
            shards[device][video] = by_video[video]
            loads[device] += max(1, sizes[video])

        results = await asyncio.gather(*(self._run_worker(device, shard, template) for device, shard in shards.items()))
        return {i: answer for result in results for i, answer in result.items()}

    async def _run_worker(self, device, shard, template):
        # WorldMM pins a different Python, PyTorch and Transformers stack.
        paths = [self.root / "preprocess", self.root / "data/Video-MME/utils", Path(__file__).resolve().parents[2]]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)), "CUDA_VISIBLE_DEVICES": device}
        # Faster-Whisper loads cuDNN dynamically, outside PyTorch's library path.
        for lib in (self.root / ".venv/lib").glob("python*/site-packages/nvidia/*/lib"):
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(lib), env.get("LD_LIBRARY_PATH"))))
        process = await asyncio.create_subprocess_exec(
            self.python,
            Path(__file__).with_name("worker.py"),
            self.cache_dir or self.root / ".cache" / template,
            self.model_name,
            template,
            str(self.thinking_token_budget),
            str(self.max_rounds),
            str(self.batch_size),
            str(self.text_batch_size),
            cwd=self.root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            output, _ = await process.communicate(json.dumps(shard).encode())
        finally:
            # asyncio.run cancels the remaining workers if a sibling fails.
            if process.returncode is None:
                process.terminate()
                await process.wait()
        if process.returncode:
            raise RuntimeError(f"WorldMM worker on GPU {device} exited with status {process.returncode}")
        return json.loads(output)

    def loglikelihood(self, requests):
        raise NotImplementedError

    def generate_until_multi_round(self, requests):
        raise NotImplementedError
