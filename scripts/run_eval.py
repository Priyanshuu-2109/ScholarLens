"""Run the ScholarLens evaluation suite.

  python scripts/run_eval.py --retrieval            # all retrieval ablations (a, b, c, e, f + paper boost)
  python scripts/run_eval.py --system               # full agent on the whole benchmark (+ RAGAS-style judge)
  python scripts/run_eval.py --system-ablations     # (d) verifier off, (c) text-only end to end, on subsets
  python scripts/run_eval.py --all                  # everything above
  python scripts/run_eval.py --system --limit 20 --tag quick

Results: eval/results/<label>.json (+ raw per-question JSONL), every run logged to MLflow.
Index variants for (e)/(f) are built on demand from cached parses/embeddings.
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

from scholarlens.config import Settings, get_settings
from scholarlens.eval.dataset import read_jsonl
from scholarlens.eval.runner import log_mlflow, run_retrieval, run_system
from scholarlens.utils import get_logger

log = get_logger("run_eval")

# (label, retriever overrides, modalities, index, question filter)
RETRIEVAL_ABLATIONS: list[tuple[str, dict[str, Any], list[str] | None, str, str | None]] = [
    # (a) + (b): sparse vs dense vs hybrid, each with and without the cross-encoder reranker
    ("ret_bm25", {"mode": "bm25", "rerank": False}, None, "main", None),
    ("ret_dense", {"mode": "dense", "rerank": False}, None, "main", None),
    ("ret_hybrid", {"mode": "hybrid", "rerank": False}, None, "main", None),
    ("ret_bm25_rerank", {"mode": "bm25", "rerank": True}, None, "main", None),
    ("ret_dense_rerank", {"mode": "dense", "rerank": True}, None, "main", None),
    ("ret_hybrid_rerank", {"mode": "hybrid", "rerank": True}, None, "main", None),  # = full system retriever
    # paper-alias boost (design choice of this repo)
    (
        "ret_hybrid_rerank_noboost",
        {"mode": "hybrid", "rerank": True, "paper_boost": False},
        None,
        "main",
        None,
    ),
    # (c) text-only vs multimodal indices
    ("ret_text_only", {"mode": "hybrid", "rerank": True}, ["text"], "main", None),
    # (e) figure retrieval: raw image embedding only vs caption-only text vs caption+VLM description
    ("fig_image_only", {"figure_mode": "image", "rerank": False}, ["figure"], "main", "figure"),
    ("fig_caption_only", {"figure_mode": "description", "rerank": False}, ["figure"], "nodesc", "figure"),
    ("fig_vlm_desc", {"figure_mode": "description", "rerank": False}, ["figure"], "main", "figure"),
    ("fig_vlm_desc_plus_image", {"figure_mode": "both", "rerank": False}, ["figure"], "main", "figure"),
    ("fig_vlm_desc_plus_image_rerank", {"figure_mode": "both", "rerank": True}, ["figure"], "main", "figure"),
    # (f) chunk size sweep (text questions, page-level relevance)
    ("chunk_150", {"mode": "hybrid", "rerank": True}, None, "cs150", "text"),
    ("chunk_300", {"mode": "hybrid", "rerank": True}, None, "main", "text"),
    ("chunk_500", {"mode": "hybrid", "rerank": True}, None, "cs500", "text"),
]

INDEX_VARIANTS = {
    "cs150": {"ingest.chunk_size": 150, "ingest.chunk_overlap": 25},
    "cs500": {"ingest.chunk_size": 500, "ingest.chunk_overlap": 80},
    "nodesc": {"__no_descriptions__": True},
}


def ensure_variant(s: Settings, name: str) -> None:
    from scholarlens.ingest.pipeline import rebuild_index_variant

    if name == "main" or (s.p.index_dir / name / "manifest.json").exists():
        return
    spec = dict(INDEX_VARIANTS[name])
    no_desc = spec.pop("__no_descriptions__", False)
    log.info("building index variant %s", name)
    rebuild_index_variant(s.with_overrides(spec), name, use_descriptions=not no_desc)


def stratified_subset(items: list[dict[str, Any]], n: int, seed: int = 7) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by.setdefault(it["modality"], []).append(it)
    total = len(items)
    out: list[dict[str, Any]] = []
    for _mod, lst in sorted(by.items()):
        k = max(1, round(n * len(lst) / total))
        out += rng.sample(lst, min(k, len(lst)))
    return out


def save(s: Settings, summary: dict[str, Any], params: dict[str, Any]) -> None:
    out_dir = s.root / s.eval.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{summary['label']}.json"
    p.write_text(json.dumps(summary | {"params": params}, indent=2, default=str))
    log_mlflow(s, summary, params, [p, out_dir / "raw" / f"{summary['label']}.jsonl"])
    log.info("%s -> %s", summary["label"], json.dumps(summary.get("overall")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--system", action="store_true")
    ap.add_argument("--system-ablations", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", type=str, default=None, help="comma-separated retrieval ablation labels")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--ablation-size", type=int, default=60)
    args = ap.parse_args()

    s = get_settings()
    items = read_jsonl(s.root / (args.dataset or s.eval.dataset))
    if args.limit:
        items = stratified_subset(items, args.limit)
    suffix = f"_{args.tag}" if args.tag else ""

    if args.retrieval or args.all:
        only = set(args.only.split(",")) if args.only else None
        for label, ov, mods, index, qfilter in RETRIEVAL_ABLATIONS:
            if only and label not in only:
                continue
            ensure_variant(s, index)
            qs = [it for it in items if qfilter is None or it["modality"] == qfilter]
            summary = run_retrieval(s, qs, label + suffix, overrides=ov, modalities=mods, index_name=index)
            save(
                s,
                summary,
                {
                    "overrides": ov,
                    "modalities": mods,
                    "index": index,
                    "question_filter": qfilter,
                    "n_questions": summary["n"],
                },
            )

    if args.system or args.all:
        summary = run_system(s, items, "sys_full" + suffix, judge=not args.no_judge)
        save(
            s,
            summary,
            {"config": "full", "verifier": s.agent.verifier, "llm": s.llm.model, "n_questions": summary["n"]},
        )

    if args.system_ablations or args.all:
        sub = stratified_subset([it for it in items if it["modality"] != "unanswerable"], args.ablation_size)
        sub += [it for it in items if it["modality"] == "unanswerable"][:6]
        ids = {it["id"] for it in sub}
        (s.root / s.eval.results_dir).mkdir(parents=True, exist_ok=True)
        (s.root / s.eval.results_dir / f"ablation_subset{suffix}.json").write_text(json.dumps(sorted(ids)))
        # (d) verifier off on the same subset (full run rows for these ids serve as the 'on' arm)
        s_nov = s.with_overrides({"agent.verifier": "none"})
        summary = run_system(s_nov, sub, "sys_no_verifier" + suffix, judge=not args.no_judge)
        save(s_nov, summary, {"config": "no_verifier", "n_questions": summary["n"], "subset": "stratified"})
        # (c) end to end with text-only retrieval, on figure + table questions of the subset
        s_txt = s.with_overrides({"retrieval.modalities": ["text"]})
        ft = [it for it in sub if it["modality"] in ("figure", "table")]
        summary = run_system(s_txt, ft, "sys_text_only" + suffix, judge=not args.no_judge)
        save(
            s_txt,
            summary,
            {
                "config": "text_only_retrieval",
                "n_questions": summary["n"],
                "subset": "figure+table of stratified subset",
            },
        )


if __name__ == "__main__":
    main()
