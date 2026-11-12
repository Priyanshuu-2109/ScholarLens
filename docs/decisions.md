# Design decisions

Running log of choices made where the spec left room. Newest at the bottom of each section.

## Environment
- **uv** manages Python 3.11 and the lockfile (`uv.lock`), leaving the host pyenv alone.
- **Ollama** serves `qwen2.5:7b-instruct` (Q4_K_M, 4.7 GB) and `qwen2.5vl:3b` (3.2 GB). It is started with
  `OLLAMA_MAX_LOADED_MODELS=1` so the 7B LLM and the VLM never sit in 16 GB of memory together. The ingest
  pipeline also explicitly unloads the VLM (`keep_alive: 0`) once captioning is done.
- Configuration is a plain Pydantic model loaded from `config.yaml` with a small env-override layer
  (`SCHOLARLENS_SECTION__KEY`, plus `LLM_BACKEND`/`LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY` aliases). This
  is simpler and more explicit than pydantic-settings' source stacking, and the behaviour is the same.

## Corpus
- 54 arXiv papers: 29 diffusion-model papers, 21 few-shot segmentation papers and 4 papers that use
  diffusion for segmentation, which gives cross-topic comparison questions. Every ID was checked against
  the arXiv API before it went into `corpus.yaml`.
- CI never downloads arXiv PDFs. It generates two synthetic "papers" (with a figure, a table and an
  equation) using PyMuPDF and matplotlib at test time, so no PDFs are committed.
