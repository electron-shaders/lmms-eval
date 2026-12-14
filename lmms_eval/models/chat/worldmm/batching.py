"""Combine concurrent WorldMM calls into padded Qwen3-VL generations."""

import logging
from collections import Counter, defaultdict
from concurrent.futures import Future
from queue import Empty, Queue
from threading import Thread
from time import monotonic

import torch
from qwen_vl_utils import extract_vision_info, process_vision_info


class QwenBatcher:
    """Only the consumer thread runs the shared model and processor."""

    def __init__(self, qwen, batch_size, text_batch_size):
        self.qwen = qwen
        self.qwen.processor.tokenizer.padding_side = "left"
        self.batch_size = batch_size
        self.text_batch_size = text_batch_size
        self.batch_counts = Counter()
        self.queue = Queue()
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def generate(self, prompt, max_tokens, text_format=None):
        messages = self.qwen._normalize_prompt(prompt)
        limit = self.batch_size if extract_vision_info(messages) else self.text_batch_size
        future = Future()
        self.queue.put((limit, max_tokens, messages, future))
        output = future.result()
        return self.qwen._parse_structured_response(output, text_format) if text_format else output

    def close(self):
        self.queue.put(None)
        self.thread.join()

    def _run(self):
        while self._process_pending():
            pass

    def _process_pending(self):
        item = self.queue.get()
        groups = defaultdict(list)
        # Flush partial batches promptly at the end of a processing stage.
        deadline = monotonic() + 0.05
        while item is not None:
            limit, max_tokens, messages, future = item
            batch = groups[limit, max_tokens]
            batch.append((messages, future))
            if len(batch) >= limit:
                break
            try:
                item = self.queue.get(timeout=max(0, deadline - monotonic()))
            except Empty:
                break
        for (_, max_tokens), batch in groups.items():
            self._dispatch(batch, max_tokens)
        return item is not None

    def _dispatch(self, batch, max_tokens):
        try:
            outputs = self._generate([messages for messages, _ in batch], max_tokens)
            if len(outputs) != len(batch):
                raise RuntimeError("Qwen returned an unexpected number of answers")
        except Exception as exc:
            if len(batch) == 1 or not isinstance(exc, torch.cuda.OutOfMemoryError):
                for _, future in batch:
                    future.set_exception(exc)
                return
        else:
            self.batch_counts[len(batch)] += 1
            for (_, future), output in zip(batch, outputs):
                future.set_result(output)
            return

        # Leave the exception scope first so the failed forward's tensors can
        # be released. A visual QA call can contain many more frames than a caption.
        logging.warning("Splitting a WorldMM batch of %d after CUDA OOM", len(batch))
        torch.cuda.empty_cache()
        mid = len(batch) // 2
        self._dispatch(batch[:mid], max_tokens)
        self._dispatch(batch[mid:], max_tokens)

    @torch.inference_mode()
    def _generate(self, prompts, max_tokens):
        processor = self.qwen.processor
        conversations = [self.qwen._preprocess_prompt(prompt) for prompt in prompts]
        texts = [processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) for messages in conversations]
        images, videos = process_vision_info(conversations)
        inputs = processor(text=texts, images=images, videos=videos, padding=True, return_tensors="pt").to(self.qwen.model.device)
        ids = self.qwen.model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
        # All generated continuations start after the full left-padded width.
        tokens = ids[:, inputs.input_ids.shape[1] :]
        return [text.strip() for text in processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)]
