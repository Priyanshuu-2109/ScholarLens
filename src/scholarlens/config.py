"""Typed configuration loaded from ``config.yaml`` with env-var overrides.

Precedence (highest first): explicit overrides passed to :func:`load_settings`,
environment variables (``SCHOLARLENS_SECTION__KEY`` and the ``LLM_*`` aliases),
``config.yaml``, field defaults.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

ROOT = Path(os.environ.get("SCHOLARLENS_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_PATH = Path(os.environ.get("SCHOLARLENS_CONFIG", ROOT / "config.yaml"))


class PathsCfg(BaseModel):
    data_dir: Path = Path("data")
    pdf_dir: Path = Path("data/pdfs")
    parsed_dir: Path = Path("data/parsed")
    index_dir: Path = Path("data/index")
    cache_dir: Path = Path("data/cache")
    traces_dir: Path = Path("data/traces")
    corpus_file: Path = Path("corpus.yaml")

    def resolved(self, root: Path) -> PathsCfg:
        return PathsCfg(**{k: (v if v.is_absolute() else root / v) for k, v in self})


class IngestCfg(BaseModel):
    images_scale: float = 2.0
    do_ocr: bool = False
    chunk_size: int = 300
    chunk_overlap: int = 50
    min_chunk_words: int = 25
    vlm_captions: bool = True
    vlm_max_side: int = 1024
    table_summaries: bool = True
    embed_batch_size: int = 32


class ModelsCfg(BaseModel):
    text_embedding: str = "BAAI/bge-small-en-v1.5"
    image_embedding: str = "google/siglip-base-patch16-224"
    reranker: str = "BAAI/bge-reranker-base"
    nli: str = "cross-encoder/nli-deberta-v3-base"
    device: Literal["auto", "cpu", "mps"] = "auto"


class LLMCfg(BaseModel):
    backend: Literal["ollama", "openai_compatible"] = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:7b-instruct"
    vlm_model: str = "qwen2.5vl:3b"
    api_key: str | None = None
    temperature: float = 0.0
    num_ctx: int = 8192
    max_tokens: int = 700
    timeout_s: float = 300
    keep_alive: str = "5m"


Modality = Literal["text", "figure", "table"]


def _all_modalities() -> list[Modality]:
    return ["text", "figure", "table"]


class RetrievalCfg(BaseModel):
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    vector_backend: Literal["numpy", "faiss"] = "numpy"
    modalities: list[Modality] = Field(default_factory=_all_modalities)
    figure_mode: Literal["description", "image", "both"] = "both"
    bm25_k: int = 30
    dense_k: int = 30
    rrf_k: int = 60
    fuse_k: int = 30
    rerank: bool = True
    paper_boost: bool = True
    paper_boost_logit: float = 2.0
    top_n: int = 8
    min_per_modality: int = 1


class AgentCfg(BaseModel):
    verifier: Literal["nli", "llm", "hybrid", "none"] = "hybrid"
    faithfulness_threshold: float = 0.6
    max_retries: int = 2
    max_subquestions: int = 3
    memory_turns: int = 4
    nli_entail_threshold: float = 0.5


class ApiCfg(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    ui_port: int = 7860
    api_url: str = "http://localhost:8000"


class EvalCfg(BaseModel):
    dataset: Path = Path("eval/dataset.jsonl")
    gold_subset: Path = Path("eval/gold_subset.jsonl")
    results_dir: Path = Path("eval/results")
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    mlflow_tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    experiment: str = "scholarlens-eval"
    judge: Literal["llm"] = "llm"


class Settings(BaseModel):
    root: Path = ROOT
    paths: PathsCfg = Field(default_factory=PathsCfg)
    ingest: IngestCfg = Field(default_factory=IngestCfg)
    models: ModelsCfg = Field(default_factory=ModelsCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    agent: AgentCfg = Field(default_factory=AgentCfg)
    api: ApiCfg = Field(default_factory=ApiCfg)
    eval: EvalCfg = Field(default_factory=EvalCfg)

    @property
    def p(self) -> PathsCfg:
        """Absolute paths."""
        return self.paths.resolved(self.root)

    def with_overrides(self, overrides: dict[str, Any]) -> Settings:
        """Return a copy with dotted-key overrides, e.g. ``{"retrieval.mode": "dense"}``."""
        data = self.model_dump()
        _apply_dotted(data, overrides)
        return Settings.model_validate(data)


_ENV_ALIASES = {
    "LLM_BACKEND": "llm.backend",
    "LLM_BASE_URL": "llm.base_url",
    "LLM_MODEL": "llm.model",
    "LLM_API_KEY": "llm.api_key",
}


def _apply_dotted(data: dict[str, Any], overrides: dict[str, Any]) -> None:
    for dotted, value in overrides.items():
        node = data
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value


def _env_overrides() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for env, dotted in _ENV_ALIASES.items():
        if env in os.environ:
            out[dotted] = os.environ[env]
    prefix = "SCHOLARLENS_"
    for key, value in os.environ.items():
        if key.startswith(prefix) and "__" in key:
            section, _, field = key[len(prefix) :].lower().partition("__")
            parsed: Any = value
            if value.startswith(("[", "{")) or value.lower() in {"true", "false", "null"}:
                parsed = yaml.safe_load(value)
            out[f"{section}.{field}"] = parsed
    return out


def load_settings(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Settings:
    cfg_path = path or CONFIG_PATH
    data: dict[str, Any] = {}
    if cfg_path.exists():
        data = copy.deepcopy(yaml.safe_load(cfg_path.read_text()) or {})
    _apply_dotted(data, _env_overrides())
    if overrides:
        _apply_dotted(data, overrides)
    return Settings.model_validate(data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
