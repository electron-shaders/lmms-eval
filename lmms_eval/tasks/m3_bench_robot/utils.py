import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from datasets import Dataset
from filelock import FileLock
from huggingface_hub import constants, hf_hub_download

from lmms_eval.llm_judge import Request, ServerConfig, get_server

REPO_ID = "SitongGong/M3-Bench-robot"

# prompt_agent_verify_answer_referencing from ByteDance-Seed/m3-agent
# (Copyright 2025 Bytedance Ltd. and/or its affiliates, Apache-2.0).
JUDGE_PROMPT = """You are provided with a question, a ground truth answer, and an answer from an agent model. Your task is to determine whether the ground truth answer can be logically inferred from the agent's answer, in the context of the question.

Do not directly compare the surface forms of the agent answer and the ground truth answer. Instead, assess whether the meaning expressed by the agent answer supports or implies the ground truth answer. If the ground truth can be reasonably derived from the agent answer, return "Yes". If it cannot, return "No".

Important notes:
	•	Do not require exact wording or matching structure.
	•	Semantic inference is sufficient, as long as the agent answer entails or implies the meaning of the ground truth answer, given the question.
	•	Only return "Yes" or "No", with no additional explanation or formatting.

Input fields:
	•	question: the question asked
	•	ground_truth_answer: the correct answer
	•	agent_answer: the model's answer to be evaluated

Now evaluate the following input:

Input:
	•	question: {question}
	•	ground_truth_answer: {ground_truth_answer}
	•	agent_answer: {agent_answer}

Output ('Yes' or 'No'):"""


def process_docs(dataset):
    # The text builder reads robot.json as one document keyed by video ID.
    videos = json.loads(dataset[0]["text"])
    rows = []
    for video_id, video in videos.items():
        # The upstream annotation paths start at the M3-Agent checkout.
        video_path = video["video_path"].removeprefix("data/")
        for qa in video["qa_list"]:
            rows.append({"video_id": video_id, "video_path": video_path, **qa})
    return Dataset.from_list(rows)


@lru_cache(maxsize=None)
def _download_file(filename):
    return hf_hub_download(REPO_ID, filename, repo_type="dataset")


def dataset_file(filename):
    root = os.environ.get("M3_BENCH_ROBOT_DATA_DIR")
    return Path(root).expanduser().absolute() / filename if root else Path(_download_file(filename))


def resolve_m3agent_source(doc, graph_dir, memory):
    if memory.get("mem_path"):
        return "", memory
    graph = graph_dir / f"{doc['video_id']}.pkl"
    if graph.is_file():
        return "", {**memory, "mem_path": str(graph)}
    return str(dataset_file(doc["video_path"])), memory


def _video_prefix(source, end_seconds):
    # Most video backends accept only a filename. Cache a playable prefix with
    # its audio so these backends cannot read past the question timestamp.
    stat = source.stat()
    identity = f"{source.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    directory = Path(constants.HF_HOME) / "m3_bench_robot" / "prefixes" / digest
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{source.stem}_{end_seconds}s.mp4"
    with FileLock(str(target) + ".lock"):
        if target.is_file():
            return str(target)
        temporary = target.with_suffix(".tmp.mp4")
        # Stream-copy can retain future reference frames when cutting a GOP
        # containing B-frames. Re-encode to cut at presentation time.
        command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "2", "-i", str(source), "-t", str(end_seconds)]
        command += ["-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "2", "-c:a", "aac", str(temporary)]
        try:
            subprocess.run(command, check=True)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return str(target)


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    filename = doc["video_path"]
    root = os.environ.get("M3_BENCH_ROBOT_DATA_DIR")
    use_graph = (lmms_eval_specific_kwargs or {}).get("use_memory_graph", False)
    if use_graph:
        # The worker uses the full source once and applies before_clip at retrieval.
        # Defer remote MP4 downloads until the controller needs to build a graph.
        return [str((Path(root).expanduser() / filename).resolve()) if root else f"hf://datasets/{REPO_ID}/{filename}"]
    source = dataset_file(filename)
    minutes, seconds = map(int, doc["timestamp"].split(":"))
    return [_video_prefix(source, 60 * minutes + seconds)]


@lru_cache(maxsize=1)
def _judge():
    config = ServerConfig(model_name=os.getenv("MODEL_VERSION", "gpt-4o-2024-11-20"), temperature=0, max_tokens=2048)
    return get_server(os.getenv("API_TYPE", "openai"), config)


def process_results(doc, results):
    prediction = results[0].strip()
    if not prediction:
        return {"judge_accuracy": 0}

    prompt = JUDGE_PROMPT.format(question=doc["question"], ground_truth_answer=doc["answer"], agent_answer=prediction)
    response = _judge().evaluate(Request(messages=[{"role": "system", "content": "You are an expert in video understanding."}, {"role": "user", "content": prompt}]))
    if not response.success or not response.content.strip():
        raise RuntimeError(f"Missing judge verdict for {doc['question_id']}: {response.error_message}")
    # Match eval_answer in the released M3-Agent controller.
    return {"judge_accuracy": int("yes" in response.content.lower())}
