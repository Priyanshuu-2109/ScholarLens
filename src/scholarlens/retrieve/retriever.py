"""Multi-modal hybrid retriever.

Per modality (text / figure / table):
  BM25 list + dense (bge) list [+ SigLIP text->image list for figures]  --RRF-->  fused list
Across modalities:
  RRF of the per-modality fused lists -> top ``fuse_k`` candidates -> cross-encoder rerank
  -> top ``top_n`` with per-modality reserved slots (e.g. >=1 figure for figure questions).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scholarlens.config import Settings, get_settings
from scholarlens.ingest.schema import Unit
from scholarlens.retrieve.aliases import AliasMatcher
from scholarlens.retrieve.fusion import reserve_per_group, rrf
from scholarlens.retrieve.store import MODALITIES, Hit, IndexStore, index_text
from scholarlens.utils import get_logger, metrics

log = get_logger(__name__)


@dataclass
class Filters:
    paper_ids: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit]
    candidates: list[str] = field(default_factory=list)  # fused order before rerank (for eval)
    debug: dict[str, Any] = field(default_factory=dict)

    @property
    def ids(self) -> list[str]:
        return [h.unit.id for h in self.hits]


class Retriever:
    def __init__(
        self, s: Settings | None = None, store: IndexStore | None = None, index_name: str = "main"
    ) -> None:
        self.s = s or get_settings()
        self.store = store or IndexStore(self.s.p.index_dir / index_name, self.s.retrieval.vector_backend)
        if not self.store.exists():
            raise FileNotFoundError(f"index not found at {self.store.path}; run `make ingest` first")
        self.aliases = AliasMatcher(self.store.manifest.get("aliases", {}))

    # ------------------------------------------------------------- per modality
    def _modality_lists(
        self, query: str, modality: str, allow: set[str] | None, qvec: Any, cfg: Any
    ) -> dict[str, list[str]]:
        from scholarlens.retrieve.encoders import get_image_encoder

        lists: dict[str, list[str]] = {}
        use_text_index = modality != "figure" or cfg.figure_mode in ("description", "both")
        if use_text_index and cfg.mode in ("bm25", "hybrid"):
            lists[f"bm25:{modality}"] = [
                i for i, _ in self.store.bm25_search(modality, query, cfg.bm25_k, allow)
            ]
        if use_text_index and cfg.mode in ("dense", "hybrid"):
            lists[f"dense:{modality}"] = [
                i for i, _ in self.store.dense_search(modality, qvec, cfg.dense_k, allow)
            ]
        if modality == "figure" and cfg.figure_mode in ("image", "both"):
            ivec = get_image_encoder(self.s).encode_text(query)
            lists["image:figure"] = [
                i for i, _ in self.store.dense_search("figure", ivec, cfg.dense_k, allow, image=True)
            ]
        return lists

    # --------------------------------------------------------------------- main
    def search(
        self,
        query: str,
        *,
        modalities: list[str] | None = None,
        top_n: int | None = None,
        filters: Filters | None = None,
        min_per_modality: dict[str, int] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        from scholarlens.retrieve.encoders import get_reranker, get_text_encoder

        cfg = self.s.retrieval.model_copy(update=overrides or {})
        mods = [m for m in (modalities or cfg.modalities) if m in cfg.modalities and m in MODALITIES]
        top_n = top_n or cfg.top_n
        filters = filters or Filters()
        t0 = time.perf_counter()
        qvec = get_text_encoder(self.s).encode_query(query) if cfg.mode in ("dense", "hybrid") else None

        mentioned = self.aliases.match(query) if cfg.paper_boost else []
        per_mod_fused: dict[str, list[str]] = {}
        debug_lists: dict[str, list[str]] = {}
        for m in mods:
            allow = self.store.filter_ids(m, filters.paper_ids, filters.year_min, filters.year_max)
            lists = self._modality_lists(query, m, allow, qvec, cfg)
            if mentioned:
                # extra ranked lists restricted to the papers named in the query (soft boost)
                boost_allow = self.store.filter_ids(m, mentioned) or set()
                if allow is not None:
                    boost_allow &= allow
                if boost_allow:
                    boost_cfg = cfg.model_copy(update={"figure_mode": "description"})
                    for name, lst in self._modality_lists(query, m, boost_allow, qvec, boost_cfg).items():
                        lists[f"boost:{name}"] = lst
            debug_lists.update({k: v[:10] for k, v in lists.items()})
            fused = rrf(list(lists.values()), k=cfg.rrf_k)
            per_mod_fused[m] = [d for d, _ in fused]
        t_first = time.perf_counter() - t0

        # Cross-modal merge (rank-based so BM25/cosine/SigLIP score scales never mix)
        merged = rrf(list(per_mod_fused.values()), k=cfg.rrf_k)
        candidates = [d for d, _ in merged][: max(cfg.fuse_k, top_n)]
        # Always let the best few of every requested modality reach the reranker
        for m in mods:
            for d in per_mod_fused[m][:5]:
                if d not in candidates:
                    candidates.append(d)

        units = [self.store.units[d] for d in candidates]
        t1 = time.perf_counter()
        if cfg.rerank and units:
            scores = get_reranker(self.s).score(query, [_rerank_text(u) for u in units])
            if mentioned:
                scores = scores + np.array(
                    [cfg.paper_boost_logit * (u.paper_id in mentioned) for u in units], np.float32
                )
            ranked = sorted(zip(candidates, scores.tolist(), strict=True), key=lambda kv: -kv[1])
            source = "rerank"
        else:
            merged_scores = dict(merged)
            ranked = [(d, merged_scores.get(d, 0.0)) for d in candidates]
            source = "rrf"
        t_rerank = time.perf_counter() - t1

        group_of = {d: self.store.units[d].modality for d, _ in ranked}
        reserve: dict[str, int] = {str(m): n for m, n in (min_per_modality or {}).items() if m in mods}
        final = reserve_per_group(ranked, group_of, top_n, reserve)
        hits = [
            Hit(unit=self.store.units[d], score=float(sc), source=source, rank=i + 1)
            for i, (d, sc) in enumerate(final)
        ]
        for h in hits:
            metrics.RETRIEVAL_HITS.labels(modality=h.unit.modality).inc()
        return RetrievalResult(
            query=query,
            hits=hits,
            candidates=[d for d, _ in ranked],
            debug={
                "modalities": mods,
                "mentioned_papers": mentioned,
                "mode": cfg.mode,
                "figure_mode": cfg.figure_mode,
                "rerank": cfg.rerank,
                "lists": debug_lists,
                "latency_ms": {"first_stage": round(t_first * 1000, 1), "rerank": round(t_rerank * 1000, 1)},
            },
        )


def _rerank_text(u: Unit, max_words: int = 300) -> str:
    words = index_text(u).split()
    return " ".join(words[:max_words])


_retrievers: dict[str, Retriever] = {}


def get_retriever(s: Settings | None = None, index_name: str = "main") -> Retriever:
    s = s or get_settings()
    key = f"{s.p.index_dir}/{index_name}"
    if key not in _retrievers:
        _retrievers[key] = Retriever(s, index_name=index_name)
    return _retrievers[key]
