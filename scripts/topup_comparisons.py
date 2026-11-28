"""Top up comparison questions with same-topic paper pairs (first pass yielded too few)."""

from __future__ import annotations

import json
import sys

from tqdm import tqdm

from scholarlens.config import get_settings
from scholarlens.eval.dataset import DatasetBuilder, read_jsonl, topic_pairs, write_jsonl
from scholarlens.ingest.pipeline import corpus_meta
from scholarlens.llm import LLMClient
from scholarlens.retrieve.store import IndexStore

target = int(sys.argv[1]) if len(sys.argv) > 1 else 20
s = get_settings()
store = IndexStore(s.p.index_dir / "main")
items = read_jsonl(s.root / "eval" / "dataset_sources.jsonl")
have = [it for it in items if it["modality"] == "comparison"]
used = {frozenset(g["paper_id"] for g in it["gold_sources"]) for it in have}
topics = {pid: m["topic"] for pid, m in corpus_meta(s).items()}
pairs = [
    p
    for p in topic_pairs(
        list(store.units.values()), topics, 90, seed=int(sys.argv[2]) if len(sys.argv) > 2 else 29
    )
    if frozenset((p[0].paper_id, p[1].paper_id)) not in used
]
b = DatasetBuilder(
    LLMClient(s.llm),
    store.manifest.get("aliases", {}),
    {pid: m["aliases"] for pid, m in corpus_meta(s).items() if m.get("aliases")},
)
stats = {"generated": 0, "heuristic_rejected": 0, "critic_rejected": 0}
seen = {it["question"].lower() for it in items}
new = []
for a, c in tqdm(pairs, desc="comparison top-up"):
    if len(have) + len(new) >= target:
        break
    it = b.generate_pair(a, c)
    stats["generated"] += 1
    if it is None or not b.heuristic_ok(it)[0] or it["question"].lower() in seen:
        stats["heuristic_rejected"] += 1
        continue
    cr = b.critic(it)
    if cr is None or min(cr.answerable, cr.self_contained, cr.correct) < 4:
        stats["critic_rejected"] += 1
        continue
    it["critic"] = cr.model_dump()
    new.append(it)
start = max(int(it["id"][1:]) for it in items) + 1
for i, it in enumerate(new):
    it["id"] = f"q{start + i:03d}"
items += new
write_jsonl(items, s.root / "eval" / "dataset.jsonl")
write_jsonl(items, s.root / "eval" / "dataset_sources.jsonl", keep_private=True)
st = json.loads((s.root / "eval" / "generation_stats.json").read_text())
st["comparison_topup"] = stats | {"added": len(new)}
st["kept"]["comparison"] = len(have) + len(new)
(s.root / "eval" / "generation_stats.json").write_text(json.dumps(st, indent=2))
print(json.dumps(st["comparison_topup"]))
