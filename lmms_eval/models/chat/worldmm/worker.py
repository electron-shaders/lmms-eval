"""Run WorldMM's general-video pipeline in its own virtual environment."""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path
from string import Template
from threading import Lock, local
from time import monotonic

import av
from batching import QwenBatcher
from episodic_memory.generate_fine_caption import process_video
from semantic_memory.consolidate_semantic_memory import run_semantic_consolidation
from semantic_memory.extract_semantic_triples import run_semantic_extraction
from transcribe import build_model, transcribe_video
from visual_memory.extract_visual_features import process_caption_dir
from vllm_client import QWEN38, ServedQwen
from worldmm.embedding import EmbeddingModel
from worldmm.llm import LLMModel, PromptTemplateManager, dynamic_retry_decorator
from worldmm.llm.templates.qa_egolife import worldmm_qa_system as egolife_qa
from worldmm.memory import WorldMemory
from worldmm.memory.episodic.gen_multiscale import gen_multiscale

GRANULARITIES = ["10sec", "30sec", "3min", "10min"]
END_OF_VIDEO = 123595999  # DAY1 23:59:59.99 in WorldMM's timestamp format.
UPSTREAM_CHOICES = "A, B, C, or D"
MINERVA_CHOICES = "A, B, C, D, or E"
QA_SYSTEMS = {
    "minerva_ego": egolife_qa.replace(UPSTREAM_CHOICES, MINERVA_CHOICES),
    "m3_bench_robot": """You are an AI assistant that answers questions about a robot's observations using retrieved memory context. Your task is to answer open-ended questions based on this accumulated context.

# Guidelines
- Analyze all provided context carefully.
- Support each part of your answer with the most relevant evidence.
- If evidence is unclear, make the most reasonable inference.

# Output Format
Provide a concise answer in natural language. Include the specific details needed to answer every part of the question.""",
}


class WorldMMLLM:
    def __init__(self, model_name, batch_size, text_batch_size, thinking_token_budget):
        # WorldMM embeds model_name in OpenIE and semantic JSON filenames.
        self.model_name = model_name.replace("/", "_")
        self.request = local()
        self.max_retries = 3
        if model_name == QWEN38:
            self.backend = ServedQwen(batch_size, text_batch_size, thinking_token_budget)
        else:
            qwen = LLMModel(model_name, provider="qwen3vl", do_sample=False).model
            self.backend = QwenBatcher(qwen, batch_size, text_batch_size)

    @dynamic_retry_decorator
    def generate(self, prompt, text_format=None):
        # Only final answers inherit the task's token budget. Parse structured
        # responses per caller so one malformed row doesn't retry the batch.
        final = isinstance(prompt, list) and prompt[0]["content"] in QA_SYSTEMS.values()
        if final and prompt[0]["content"] == QA_SYSTEMS["minerva_ego"]:
            # WorldMemory.answer also appends an A-D example after the context.
            instruction = prompt[-1]["content"][-1]
            if instruction.get("text", "").startswith("\nPlease provide only the final answer from the choices given"):
                instruction["text"] = instruction["text"].replace(UPSTREAM_CHOICES, MINERVA_CHOICES)
        return self.backend.generate(prompt, self.request.answer_tokens if final else 2048, text_format)


class SharedEmbeddings(EmbeddingModel):
    """Protect lazy encoder loading and tokenization during concurrent retrieval."""

    def __init__(self):
        super().__init__()
        self.lock = Lock()

    def encode_text(self, texts, **kwargs):
        with self.lock:
            return super().encode_text(texts, **kwargs)

    def encode_vis_query(self, texts, **kwargs):
        with self.lock:
            return super().encode_vis_query(texts, **kwargs)


@cache
def whisper():
    return build_model("distil-large-v3.5", batch_size=1)


def prepare_video(memory, video, root):
    llm = memory.retriever_llm_model
    stat = video.stat()
    identity = f"{video}:{stat.st_size}:{stat.st_mtime_ns}"
    key = f"{video.stem}-{hashlib.sha256(identity.encode()).hexdigest()[:12]}"
    captions = root / "caption" / key
    fine = captions / "10sec.json"
    if not fine.exists():
        captions.mkdir(parents=True, exist_ok=True)
        transcript = captions / "audio.srt"
        if not transcript.exists():
            with av.open(str(video)) as container:
                has_audio = bool(container.streams.audio)
            if has_audio:
                transcribe_video(whisper(), video, transcript)
            else:
                transcript.touch()
        process_video(video, transcript, fine, llm, unit_time=10)
    gen_multiscale(fine, captions, llm, perspective="egocentric")

    memory.reset()
    episodic = root / "episodic_memory" / key
    memory.episodic_memory.save_dir_root = str(episodic)
    memory.load_episodic_captions(caption_data={g: json.loads((captions / f"{g}.json").read_text()) for g in GRANULARITIES})
    memory.episodic_memory.index(END_OF_VIDEO)

    # HippoRAG already extracted triples for the 10s captions during indexing.
    openie = episodic / "10sec" / f"openie_results_{llm.model_name}.json"
    semantic = root / "semantic_memory" / key
    extracted = semantic / f"semantic_extraction_results_{llm.model_name}.json"
    consolidated = semantic / f"semantic_consolidation_results_{llm.model_name}.json"
    if not consolidated.exists():
        if not extracted.exists():
            run_semantic_extraction(fine, openie, semantic, llm.model_name, llm)
        run_semantic_consolidation(extracted, semantic, llm.model_name, llm, memory.embedding_model)
    memory.load_semantic_triples(file_path=str(consolidated))

    visual = root / "visual_memory"
    process_caption_dir(captions.parent, visual, memory.embedding_model, num_frames=10, video_ids=[key])
    memory.load_visual_clips(embeddings_path=str(visual / key / "visual_embeddings.pkl"), clips_path=str(fine))
    memory.index(END_OF_VIDEO)
    # HippoRAG otherwise initializes its graph and query caches on first use.
    for index in memory.episodic_memory.hipporag.values():
        index.prepare_retrieval_objects()


def evaluate(by_video, cache_dir, model_name, task, thinking_token_budget, max_rounds, batch_size, text_batch_size):
    llm = WorldMMLLM(model_name, batch_size, text_batch_size, thinking_token_budget)
    cache_dir = cache_dir / llm.model_name
    if model_name == QWEN38:
        # Captions and extracted facts depend on the sampling mode. Keep both
        # presets separate from each other and from the older greedy cache.
        cache_dir /= f"thinking-{thinking_token_budget}" if thinking_token_budget else "non-thinking"
    templates = PromptTemplateManager()
    templates.templates[task] = [{"role": "system", "content": Template(QA_SYSTEMS[task])}]
    memory = WorldMemory(
        embedding_model=SharedEmbeddings(),
        retriever_llm_model=llm,
        prompt_template_manager=templates,
        episodic_granularities=GRANULARITIES,
        qa_template_name=task,
        max_rounds=max_rounds,
    )

    def answer(question):
        i, query, max_tokens = question
        llm.request.answer_tokens = max_tokens
        response = memory.answer(**query, until_time=END_OF_VIDEO).answer
        if not response or response == "Unable to generate answer":
            raise RuntimeError(f"WorldMM failed to answer request {i}")
        return i, response

    answers = {}
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            for n, (video, questions) in enumerate(by_video.items(), 1):
                start = monotonic()
                if isinstance(llm.backend, QwenBatcher):
                    llm.backend.batch_counts.clear()
                print(f"WorldMM GPU {device} video {n}/{len(by_video)}: {video} ({len(questions)} questions)", flush=True)
                prepare_video(memory, Path(video), cache_dir)
                # Finish all queries before resetting memory for the next video.
                answers.update(pool.map(answer, questions))
                print(f"WorldMM GPU {device} finished {Path(video).name} in {monotonic() - start:.1f}s", flush=True)
                if isinstance(llm.backend, QwenBatcher):
                    print(f"Qwen calls by batch size: {dict(sorted(llm.backend.batch_counts.items()))}", flush=True)
    finally:
        llm.backend.close()
        memory.cleanup()
    return answers


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        answers = evaluate(json.load(sys.stdin), Path(sys.argv[1]), sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
    json.dump(answers, sys.stdout)
