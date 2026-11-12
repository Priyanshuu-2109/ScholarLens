"""Generate the evaluation benchmark (eval/dataset.jsonl) from the parsed corpus.

Oversamples sources, generates one question per source with the LLM, filters with heuristics and
an LLM critic, and keeps the target counts per modality plus 20 unanswerable questions.
Also writes eval/dataset_sources.jsonl (with the source text each item was generated from, for
audit/hand-labelling) and eval/generation_stats.json.
"""

from __future__ import annotations

import argparse
import json

from scholarlens.config import get_settings
from scholarlens.eval.dataset import DatasetBuilder, sample_units, write_jsonl
from scholarlens.ingest.pipeline import corpus_meta
from scholarlens.llm import LLMClient
from scholarlens.retrieve.store import IndexStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=int, default=60)
    ap.add_argument("--figure", type=int, default=40)
    ap.add_argument("--table", type=int, default=30)
    ap.add_argument("--comparison", type=int, default=20)
    ap.add_argument("--oversample", type=float, default=1.7)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    s = get_settings()
    store = IndexStore(s.p.index_dir / "main")
    targets = {"text": args.text, "figure": args.figure, "table": args.table, "comparison": args.comparison}
    counts = {k: int(v * args.oversample) for k, v in targets.items()}
    sampled = sample_units(list(store.units.values()), counts, seed=args.seed)
    builder = DatasetBuilder(
        LLMClient(s.llm),
        store.manifest.get("aliases", {}),
        {pid: m["aliases"] for pid, m in corpus_meta(s).items() if m.get("aliases")},
    )
    items, stats = builder.build(sampled, targets, seed=args.seed)
    write_jsonl(items, s.root / "eval" / "dataset.jsonl")
    write_jsonl(items, s.root / "eval" / "dataset_sources.jsonl", keep_private=True)
    (s.root / "eval" / "generation_stats.json").write_text(
        json.dumps(stats | {"targets": targets, "sampled": {k: len(v) for k, v in sampled.items()}}, indent=2)
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
