# M3-Bench-Robot

`m3_bench_robot` evaluates 1,276 open-ended questions across 100 robot-perspective videos. Each question has an observation cutoff. Video models receive an MP4 with audio and video ending at the annotated timestamp. The reference answer is used for scoring. [Dataset](https://huggingface.co/datasets/SitongGong/M3-Bench-robot) · [Benchmark](https://github.com/bytedance-seed/m3-agent)

## Run with a video model

Install this version of lmms-eval and the dependencies for your chosen backend. Video input requires `ffmpeg` on your `PATH` with H.264 (`libx264`) and AAC encoding support. This example writes predictions for the first five questions.

```bash
python -m lmms_eval \
  --model qwen2_5_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct \
  --tasks m3_bench_robot --batch_size 1 --limit 5 \
  --predict_only --log_samples --output_path ./results/m3_bench_robot
```

The task downloads annotations and videos from the Hugging Face Hub on demand. Each test row includes `question_id`, `video_id`, question types (`type`), `timestamp` and `before_clip`. The task caches video prefixes under `m3_bench_robot/prefixes/` in the Hugging Face cache home. Set `HF_HOME` to choose a different cache location. To use a local dataset, set `M3_BENCH_ROBOT_DATA_DIR` to the directory containing `annotations/robot.json` and `videos/robot/<video_id>.mp4`.

## Scoring

Remove `--predict_only` to score answers and omit `--limit 5` to evaluate the full test split. The default judge uses `OPENAI_API_KEY` and calls `gpt-4o-2024-11-20` at temperature zero. To use your own judge, set `API_TYPE=local`, `MODEL_VERSION` to its served model name, and `LLM_JUDGE_URL` to its full chat completions URL.

`judge_accuracy` is the fraction of predictions the judge accepts as entailing the reference answer. Empty predictions score zero. Report the judge model alongside the score. [Upstream scoring implementation](https://raw.githubusercontent.com/bytedance-seed/m3-agent/master/m3_agent/control.py)
