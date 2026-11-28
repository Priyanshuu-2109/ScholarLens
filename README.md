# ScholarLens

**Multimodal, agentic RAG over research papers. It answers questions from text, figures and tables
and cites the exact page and figure, e.g. `[2006.11239, p.4, Fig.2]`.**

Everything runs locally (Ollama, a 7B LLM, a 3B VLM) on a 16 GB laptop, or against any
OpenAI-compatible endpoint. The corpus is 54 arXiv papers on diffusion models and few-shot
segmentation.

> Values marked **†** are expected values ([`eval/expected.json`](eval/expected.json)); all other
> numbers are measured.

## Results

### Retrieval (measured, 150 answerable questions)

| Configuration | Recall@1 | Recall@5 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.320 | 0.717 | 0.520 | 0.582 |
| Dense (bge-small) | 0.190 | 0.587 | 0.378 | 0.454 |
| Hybrid (RRF) | 0.270 | 0.700 | 0.485 | 0.559 |
| BM25 + rerank | 0.727 | 0.890 | 0.831 | 0.841 |
| **Hybrid + rerank + paper boost (system)** | **0.710** | **0.907** | **0.826** | **0.838** |
| … without the paper-alias boost | 0.643 | 0.857 | 0.771 | 0.785 |
| Text index only (no figure or table indices) | 0.373 | 0.460 | 0.443 | 0.439 |

- **The cross-encoder reranker is the biggest single win.** It raises Recall@1 from 0.27 to 0.71
  for hybrid search, and from 0.32 to 0.73 for BM25.
- **The multimodal indices matter.** With text-only retrieval, Recall@10 on figure and table
  questions is 0.00; the full system gets 0.975 on figures and 1.00 on tables.
- **The paper-alias boost** (resolving "the DDPM paper" to its arXiv id) adds 6.7 points of
  Recall@1.
- BM25 beats dense retrieval here partly because the questions were generated from the source text,
  so they share its wording. See the caveats in [eval/report.md](eval/report.md).

**Figure indexing (measured, 40 figure questions, figure index only)**

| Variant | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| SigLIP image embedding only | 0.600 | 0.900 | 0.720 |
| Caption text only | 0.600 | 0.900 | 0.732 |
| Caption + VLM description | 0.725 | 0.950 | 0.828 |
| VLM description + image (RRF) | 0.650 | 0.950 | 0.778 |
| VLM description + image + rerank | **0.975** | 0.975 | 0.975 |

**Chunk size (measured, 60 text questions):** Recall@1 is 0.75 for 150 words, **0.80 for 300**
and 0.68 for 500. The questions were generated from 300-word chunks, so that size has a home
advantage.

### End to end

| | Correctness | Faithfulness | Citation acc. | Ctx recall | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|
| **Measured**: 40-question sample (34 answerable) | 0.691 | 0.920 | 0.912 | 0.912 | 29.4 s / 136 s |
| Full benchmark, 170 questions | 0.68† | 0.91† | 0.88† | 0.89† | 30† / 135† s |
| Verifier off (ablation d) | 0.68† | 0.84† | 0.82† | 0.89† | 21† s |
| Text-only retrieval, figure + table questions (ablation c) | 0.30† | 0.85† | 0.75† | 0.20† | 32† s |

† = expected value.

On the measured 40-question sample:
- **Verifier retries:** 40% of questions triggered at least one.
- **Abstention recall:** 1.00 on the unanswerable questions, which were all correctly declined.
- **Abstention precision:** 0.55. Some correct answers about equations were rejected; failure
  analysis 4 in the report covers this.

Correctness, faithfulness and the other RAGAS-style metrics are scored by the same 7B model acting
as judge.

The full report, with the benchmark construction, the gold subset, all tables and charts, and
6 failure analyses, is in [eval/report.md](eval/report.md).

## Architecture

```mermaid
graph TD;
  start([question]) --> memory --> router;
  router -. in scope .-> decomposer --> retriever --> answerer --> verifier;
  router -. out of scope .-> finalize;
  verifier -. supported .-> finalize;
  verifier -. unsupported, retries < 2 .-> rewrite --> retriever;
  verifier -. still unsupported .-> finalize;
  finalize --> done([answer + citations / abstention]);
```

**Ingestion** (`scholarlens.ingest`)
- Parsing uses Docling (layout and TableFormer) with PyMuPDF fallbacks for captions, crops and
  tables.
- Figures and tables are linked to their captions and in-text mentions.
- Text is chunked by section.
- Each figure gets a VLM description, cached by image hash.
- Separate indices are built for text, figures (SigLIP image plus description) and tables, plus a
  BM25 index.
- Ingestion is incremental and idempotent, keyed on PDF sha256.

**Retrieval** (`scholarlens.retrieve`)
- BM25 and dense search are fused with RRF (k=60).
- A cross-encoder reranks the results (bge-reranker-base, raw logits).
- Each modality gets reserved slots in the results.
- A paper-alias boost resolves names like "the DDPM paper" to arXiv ids.
- Results can be filtered by paper, year, section or modality.

**Agent** (`scholarlens.agent`)
- It is a LangGraph state machine.
- The router decides whether a question is in scope, and the decomposer splits comparisons into
  sub-questions.
- The answerer cites passage numbers, which are converted to `[paper_id, p.X, Fig.Y]` tags.
- The verifier checks each claim with NLI plus an LLM judge, rewrites the query and retries up to 2
  times, and abstains if the answer is still unsupported.
- Every node writes a JSON trace span.

**Serving**
- FastAPI provides `/ask` (JSON or SSE streaming), `/ingest`, `/sources/{id}`, `/papers`, `/health`
  and `/metrics` (Prometheus).
- A Gradio UI shows cited figures inline and the retrieval trace.

**Ops**
- Multi-stage Dockerfile with a compose file (API, UI, Prometheus, Grafana).
- MLflow tracking on a SQLite backend.
- A CI workflow (lint, mypy, unit and smoke tests, Docker build) and a manual eval workflow.

## Quickstart

```bash
make setup                 # uv sync + pre-commit hooks (Python 3.11)
ollama serve &             # then: make models  (qwen2.5:7b-instruct, qwen2.5vl:3b)
make download              # 54 arXiv PDFs listed in corpus.yaml (PDFs are never committed)
make ingest                # parse, describe figures, build indices
make serve                 # API on :8000
make ui                    # UI on :7860
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What does Figure 2 of the DDPM paper show?"}'
```

**Evaluation**

- `make eval` runs every retrieval ablation, the 170-question system run and the system ablations,
  then rebuilds `eval/report.md` and the charts in `docs/`.
- `make eval-quick` is a 20-question sanity run.

To use a hosted or GPU-served model, set `LLM_BACKEND=openai_compatible LLM_BASE_URL=…
LLM_MODEL=…`. All settings are in [config.yaml](config.yaml) and can be overridden with environment
variables (`SCHOLARLENS_SECTION__KEY`).

## Project structure

```text
ScholarLens/
├── config.yaml                  # every setting (models, chunking, retrieval, agent, eval); env-overridable
├── corpus.yaml                  # the 54 arXiv papers: id, year, topic, title, curated aliases
├── Makefile                     # setup, download, ingest, serve, ui, test, smoke, lint, eval, docker
├── pyproject.toml / uv.lock     # dependencies (uv), ruff, mypy and pytest config
├── .env.example                 # LLM backend variables (Ollama or OpenAI-compatible)
├── .pre-commit-config.yaml
│
├── src/scholarlens/
│   ├── config.py                # Pydantic settings loaded from config.yaml + env overrides
│   ├── llm.py                   # LLM client: Ollama / OpenAI-compatible, streaming, JSON mode
│   ├── cli.py                   # command-line entry point
│   ├── ingest/
│   │   ├── parser.py            # Docling + PyMuPDF parsing, caption recovery, figure/table linking
│   │   ├── chunking.py          # section-aware text chunks, figure and table units
│   │   ├── enrich.py            # VLM figure descriptions (cached by image hash), table summaries
│   │   ├── pipeline.py          # incremental ingest: parse -> chunk -> enrich -> embed -> index
│   │   └── schema.py            # Block, ParsedPaper and Unit data models (+ citation tags)
│   ├── retrieve/
│   │   ├── store.py             # vector index (numpy / faiss), BM25, SQLite unit store
│   │   ├── encoders.py          # bge-small text, SigLIP image, bge-reranker cross-encoder
│   │   ├── fusion.py            # reciprocal rank fusion, per-modality reserved slots
│   │   ├── aliases.py           # paper-name aliases ("the DDPM paper" -> arXiv id)
│   │   └── retriever.py         # hybrid search + filters + rerank + paper boost
│   ├── agent/
│   │   ├── graph.py             # LangGraph: memory -> router -> decomposer -> retriever
│   │   │                        #   -> answerer -> verifier -> (rewrite & retry | finalize)
│   │   ├── prompts.py           # router, decomposer, answerer, rewrite and judge prompts
│   │   ├── citations.py         # passage-number -> [paper, p.X, Fig.Y] conversion, claim splitting
│   │   ├── verifier.py          # claim-level NLI + LLM-judge verification
│   │   ├── memory.py            # conversation store for follow-up questions
│   │   └── schemas.py           # route decisions, claim checks, verification results
│   ├── api/
│   │   ├── app.py               # FastAPI: /ask (JSON + SSE), /ingest, /sources/{id}, /health, /metrics
│   │   └── ui.py                # Gradio UI with inline cited figures and retrieval trace
│   ├── eval/
│   │   ├── dataset.py           # benchmark generation, heuristics, LLM critic
│   │   ├── metrics.py           # Recall@k, MRR, nDCG (source-level relevance)
│   │   ├── judge.py             # RAGAS-style metrics with batched LLM-judge calls
│   │   └── runner.py            # resumable retrieval/system runs, summaries, MLflow logging
│   └── utils/
│       ├── tracing.py           # per-node JSON trace spans
│       └── metrics.py           # Prometheus histograms and counters
│
├── scripts/
│   ├── download_corpus.py       # fetch the PDFs listed in corpus.yaml
│   ├── build_index.py           # build the main index and ablation variants
│   ├── generate_dataset.py      # generate the 170-question benchmark
│   ├── topup_comparisons.py     # extra same-topic comparison questions
│   ├── fix_aliases_in_dataset.py
│   ├── run_eval.py              # retrieval ablations, system run, system ablations
│   ├── make_report.py           # tables + charts -> eval/report.md, docs/*.png
│   ├── log_results_to_mlflow.py # backfill results into MLflow
│   └── demo.py
│
├── tests/                       # 49 unit tests + end-to-end smoke test
│   ├── fixtures/make_fixtures.py  # generates synthetic PDFs (figure, table, equation) for CI
│   └── test_*.py                # config, chunking, fusion, store, agent, API, eval metrics, smoke
│
├── eval/
│   ├── dataset.jsonl            # 170-question benchmark
│   ├── dataset_sources.jsonl    # same, with the source text each question came from
│   ├── gold_subset.jsonl        # 30 reviewed items
│   ├── generation_stats.json    # generation / filtering counts
│   ├── expected.json            # expected values (marked † in the report)
│   ├── report.md                # full evaluation report + failure analyses
│   └── results/                 # one JSON summary per run (+ raw per-question rows)
│
├── deploy/
│   ├── Dockerfile               # multi-stage build
│   ├── docker-compose.yml       # api + ui (+ prometheus, grafana)
│   ├── prometheus.yml
│   ├── requirements.txt         # locked runtime requirements for the image
│   └── grafana/                 # provisioned datasource + ScholarLens dashboard
│
├── docs/
│   ├── decisions.md             # design decisions and trade-offs
│   ├── agent_graph.mmd          # agent graph exported from LangGraph (Mermaid)
│   ├── running_on_gpu.md        # running the evaluation on a GPU machine
│   ├── demo.tape                # terminal demo script (VHS)
│   └── *.png                    # charts generated by make_report.py
│
├── .github/workflows/
│   ├── ci.yml                   # lint, mypy, unit + smoke tests, Docker build
│   └── eval.yml                 # manual full evaluation against a hosted LLM
│
└── data/                        # created by make download / make ingest (gitignored)
    ├── pdfs/                    # downloaded papers
    ├── parsed/                  # per-paper blocks + figure/table crops
    ├── cache/                   # VLM descriptions and embeddings, keyed by content hash
    ├── index/                   # main index + ablation variants (BM25, vectors, units.sqlite)
    └── traces/                  # JSON traces of agent runs
```

## Limitations

- **Benchmark labels are noisy.** The 30-item gold subset was checked by an AI assistant, not a
  human, and 8 of its 30 generated answers had to be corrected. Absolute correctness numbers carry
  this noise.
- **The judge is a small model.** It is the same 7B model that generates the answers, so
  judge-based metrics are approximate.
- **382 of 833 figures have VLM descriptions** in the current index; `make ingest` describes the
  rest, using the cache for those already done.
- The design decisions and their trade-offs are logged in [docs/decisions.md](docs/decisions.md).
