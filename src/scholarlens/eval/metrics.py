"""Retrieval metrics with source-level relevance.

A gold source is ``{paper_id, page, figure_id?, modality}``. A retrieved unit is relevant to it if
* figure/table gold: same paper and same figure_id;
* text gold: same paper and the unit's page range covers the gold page.
Matching at source level (rather than chunk id) keeps metrics comparable across index variants
(e.g. the chunk-size sweep, where chunk ids differ).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from scholarlens.ingest.schema import Unit


def is_relevant(u: Unit, gold: dict[str, Any]) -> bool:
    if u.paper_id != gold["paper_id"]:
        return False
    if gold.get("figure_id"):
        return u.figure_id == gold["figure_id"]
    page = gold.get("page")
    if page is None:
        return True
    return u.modality == "text" and u.page <= page <= (u.page_end or u.page)


def gold_hits(units: Sequence[Unit], golds: Sequence[dict[str, Any]]) -> list[int | None]:
    """For each gold source, the 1-based rank of its first relevant unit (None if missed)."""
    out: list[int | None] = []
    for g in golds:
        rank = next((i + 1 for i, u in enumerate(units) if is_relevant(u, g)), None)
        out.append(rank)
    return out


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr(units: Sequence[Unit], golds: Sequence[dict[str, Any]], k: int = 10) -> float:
    for i, u in enumerate(units[:k]):
        if any(is_relevant(u, g) for g in golds):
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(units: Sequence[Unit], golds: Sequence[dict[str, Any]], k: int = 10) -> float:
    """Binary-relevance nDCG; each gold source can be 'consumed' once (no credit for duplicates)."""
    remaining = list(golds)
    dcg = 0.0
    for i, u in enumerate(units[:k]):
        match = next((g for g in remaining if is_relevant(u, g)), None)
        if match is not None:
            remaining.remove(match)
            dcg += 1.0 / math.log2(i + 2)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(golds), k)))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(
    units: Sequence[Unit], golds: Sequence[dict[str, Any]], ks: Sequence[int]
) -> dict[str, float]:
    ranks = gold_hits(units, golds)
    out = {f"recall@{k}": recall_at_k(ranks, k) for k in ks}
    out["mrr"] = mrr(units, golds, max(ks))
    out["ndcg@10"] = ndcg_at_k(units, golds, 10)
    return out


def percentile(xs: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=float), q)) if len(xs) else float("nan")


def mean(xs: Sequence[float | None]) -> float:
    vals = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(sum(vals) / len(vals)) if vals else float("nan")
