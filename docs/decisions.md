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

## Parsing (P2)
- **Docling** for layout (figures, tables via TableFormer, captions, formulas, headers), running on MPS
  at about 5–20 s per paper. **PyMuPDF** renders figure/table crops at 2× and extracts formula text from
  the formula bbox, which avoids enabling Docling's slow formula-VLM enrichment.
- Docling's own caption linking is incomplete: on DDPM it missed 4 of 19 figure captions. Our
  post-processing:
  1. Recover missing `Figure N:` captions from PyMuPDF text blocks.
  2. Assign every picture on a page to the nearest figure caption below it, so subfigures merge into
     one figure.
  3. For a caption with no picture, crop the region above it if that region contains vector drawings
     or images.
  4. Clip over-merged regions at their own caption and at any other caption above them.
  On DDPM this recovers all 19 figures.
- A caption must match `Figure N:` or `Figure N.`; the separator is required. Otherwise body sentences
  such as "Table 1 shows…" get eaten as captions.
- When a table's TableFormer structure fails (hits the decode limit, or has fewer than 2 rows or
  columns), we fall back to PyMuPDF `find_tables`, then to line-preserving raw text.
- The reference list is dropped; appendix sections after it are kept.
