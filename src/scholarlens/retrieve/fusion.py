"""Rank fusion utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def rrf(
    ranked_lists: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (Cormack et al., 2009).

    score(d) = sum_i w_i / (k + rank_i(d)), ranks starting at 1. Documents missing from a list
    contribute nothing for that list. Ties are broken by best (lowest) single rank, then by
    first appearance, so the output is deterministic.
    """
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights must match ranked_lists")
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    order = 0
    for i, lst in enumerate(ranked_lists):
        w = 1.0 if weights is None else weights[i]
        seen_here: set[str] = set()
        for rank, doc in enumerate(lst, start=1):
            if doc in seen_here:  # ignore duplicates inside one list
                continue
            seen_here.add(doc)
            scores[doc] = scores.get(doc, 0.0) + w / (k + rank)
            best_rank[doc] = min(best_rank.get(doc, rank), rank)
            if doc not in first_seen:
                first_seen[doc] = order
                order += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], first_seen[kv[0]]))


def reserve_per_group(
    ranked: Sequence[tuple[str, float]], group_of: Mapping[str, str], n: int, min_per_group: Mapping[str, int]
) -> list[tuple[str, float]]:
    """Take the top-n while guaranteeing ``min_per_group[g]`` items of each group if available.

    Used to make sure e.g. a figure question gets at least one figure in its context even when
    text chunks outscore every figure. Output keeps the original relative order.
    """
    chosen: list[int] = []
    counts: dict[str, int] = {}
    # 1) reserved slots
    for g, m in min_per_group.items():
        got = 0
        for i, (doc, _) in enumerate(ranked):
            if got >= m:
                break
            if group_of.get(doc) == g and i not in chosen:
                chosen.append(i)
                got += 1
        counts[g] = got
    # 2) fill the rest by rank
    for i in range(len(ranked)):
        if len(chosen) >= n:
            break
        if i not in chosen:
            chosen.append(i)
    return [ranked[i] for i in sorted(chosen[:n])]
