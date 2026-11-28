# Running the evaluation on a GPU machine

The full evaluation (`make eval`) makes many LLM calls per question: the agent itself plus the
RAGAS-style judge. On a GPU it runs far faster than on a laptop.

## 1. Serve the LLM

Use either option.

**Ollama:**

```bash
ollama pull qwen2.5:7b-instruct && ollama pull qwen2.5vl:3b
ollama serve
```

**vLLM**, for continuous batching on long runs:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192 --port 8001
export LLM_BACKEND=openai_compatible LLM_BASE_URL=http://localhost:8001/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
```

The embedder, reranker, SigLIP and NLI models pick CUDA automatically. To force a device, set
`SCHOLARLENS_MODELS__DEVICE=cuda`.

## 2. Build and evaluate

```bash
make setup && make download && make ingest
make eval        # retrieval ablations + 170-question system run + system ablations + report
```

You can also run the steps individually. System runs are resumable per question, so it is safe
to interrupt them.

```bash
uv run python scripts/run_eval.py --system
uv run python scripts/run_eval.py --system-ablations
uv run python scripts/make_report.py
uv run python scripts/log_results_to_mlflow.py
```

`make_report.py` always prefers a measured result file over the matching entry in
`eval/expected.json`. Latency depends on the hardware, so compare latencies only between runs on
the same machine.
