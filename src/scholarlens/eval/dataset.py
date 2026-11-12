"""Benchmark generation: LLM-generated candidates from parsed units, then an LLM critic filter.

Pipeline
1. Stratified sampling of source units from the main index (text / figure / table / pairs of papers).
2. Generator prompt -> {question, answer, difficulty}; the question must name the paper/method so it
   is answerable in a 54-paper corpus.
3. Heuristic filters (length, mentions the paper, no "this paper"/"the passage", dedupe).
4. Critic prompt scores answerability-from-source, self-containedness and answer correctness (1-5);
   keep items with min score >= 4.
5. Stratified selection to the target counts. Hand-verified gold subset is produced separately.

Every item: question, gold_answer, gold_sources[{paper_id, page, figure_id, modality, unit_id}],
modality (text|figure|table|comparison|unanswerable), difficulty, generator metadata.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from tqdm import tqdm

from scholarlens.ingest.schema import Unit
from scholarlens.llm import LLMClient
from scholarlens.utils import get_logger

log = get_logger(__name__)


class GenItem(BaseModel):
    question: str
    answer: str
    difficulty: str = Field(default="medium")


class CriticScore(BaseModel):
    answerable: int
    self_contained: int
    correct: int
    reason: str = ""


GEN_SYSTEM = """You write evaluation questions for a question-answering system over machine-learning research papers.
You get ONE source (a text passage, a figure, or a table) from a paper. Write ONE question that:
- can be answered from this source alone, with a short factual answer (a number, a name, a short phrase or 1-2 sentences);
- names the paper or method explicitly (use the given short name), e.g. "In the DDPM paper, ..." - never "this paper" or "the passage";
- for a FIGURE: asks what the figure shows (trend, comparison, what is plotted), referring to the figure number;
- for a TABLE: asks for a specific reported value or the best method in the table, referring to the table number;
- is not a yes/no question and does not copy a whole sentence from the source.
Return JSON: {"question": "...", "answer": "...", "difficulty": "easy|medium|hard"}"""

PAIR_SYSTEM = """You write comparison questions over machine-learning research papers.
You get one passage from each of TWO papers. Write ONE question that requires information from BOTH passages
(e.g. compares their approach, a design choice, a dataset or a reported number), naming both papers/methods
explicitly. The answer must state the relevant fact for each paper, using only the passages.
Return JSON: {"question": "...", "answer": "...", "difficulty": "medium|hard"}"""

CRITIC_SYSTEM = """You audit evaluation questions for a research-paper QA benchmark. Given the source(s), a question and its
reference answer, score each 1-5:
- answerable: the question can be fully answered from the source(s) alone;
- self_contained: the question is unambiguous within a corpus of ~50 papers (names the paper/method, no "this paper");
- correct: the reference answer is correct and complete according to the source(s).
Return JSON: {"answerable": n, "self_contained": n, "correct": n, "reason": "<15 words"}"""

UNANSWERABLE = [
    ("What is the best recipe for sourdough bread?", "out_of_scope"),
    ("Who won the 2022 FIFA World Cup?", "out_of_scope"),
    ("What is the current stock price of NVIDIA?", "out_of_scope"),
    ("How do I reverse a linked list in Python?", "out_of_scope"),
    ("What is the capital of Australia?", "out_of_scope"),
    ("Which movie won the Academy Award for Best Picture in 2020?", "out_of_scope"),
    ("What is the weather usually like in Paris in April?", "out_of_scope"),
    ("How many calories are in a banana?", "out_of_scope"),
    ("What FID does Stable Diffusion 3 report on MS-COCO?", "not_in_corpus"),
    ("What learning rate does the Sora video model use?", "not_in_corpus"),
    ("How many parameters does GPT-4 have?", "not_in_corpus"),
    ("What mIoU does Mask2Former report on ADE20K?", "not_in_corpus"),
    ("What batch size was used to train DALL-E 3?", "not_in_corpus"),
    ("What does Figure 7 of the DiffusionCLIP paper show?", "not_in_corpus"),
    ("Which text encoder does Midjourney v6 use?", "not_in_corpus"),
    (
        "What is the 1-shot mIoU of the PerSAM model on the LVIS-92i benchmark at 10 shots with ViT-G?",
        "not_in_corpus",
    ),
    ("How many GPUs were used to train the Gemini image generator?", "not_in_corpus"),
    ("What FID does the DDPM paper report on ImageNet 512x512?", "not_in_corpus"),
    ("What is the inference latency of ControlNet on a Raspberry Pi?", "not_in_corpus"),
    ("Which loss does the SegFormer paper use for its decoder?", "not_in_corpus"),
]


def short_name(
    paper_id: str, title: str, aliases: dict[str, list[str]], curated: dict[str, list[str]] | None = None
) -> str:
    """Name used in generated questions: curated common name > title prefix > other aliases.

    (Title-initial aliases such as 'OLSS' are useful retrieval keys but nobody calls papers that,
    so they must not leak into benchmark questions.)"""
    if curated and curated.get(paper_id):
        return f"{curated[paper_id][0]} ({title})"
    if ":" in title and len(title.split(":")[0].split()) <= 3:
        return f"{title.split(':')[0]} ({title})"
    cands = [
        a
        for a in aliases.get(paper_id, [])
        if a != title and 2 <= len(a) <= 25 and not re.fullmatch(r"[A-Z]{5,}", a)
    ]
    pref = [a for a in cands if any(ch.isupper() for ch in a[1:])] or cands
    return f"{pref[0]} ({title})" if pref else f'"{title}"'


def _source_text(u: Unit, max_words: int = 350) -> str:
    if u.modality == "figure":
        return f"FIGURE {u.figure_id} (page {u.page})\nCaption: {u.caption}\nVisual description: {u.description}\n{u.text.split('Referenced as:')[-1] if 'Referenced as:' in u.text else ''}"
    if u.modality == "table":
        md = " ".join(u.markdown.split(" ")[: max_words * 2])
        return f"TABLE {u.figure_id} (page {u.page})\nCaption: {u.caption}\n{md}"
    return f"TEXT (section: {u.section}, page {u.page})\n" + " ".join(u.text.split()[:max_words])


def gold_source(u: Unit) -> dict[str, Any]:
    return {
        "paper_id": u.paper_id,
        "page": u.page,
        "figure_id": u.figure_id,
        "modality": u.modality,
        "unit_id": u.id,
    }


def sample_units(units: list[Unit], counts: dict[str, int], seed: int = 13) -> dict[str, list[Any]]:
    rng = random.Random(seed)
    by_mod: dict[str, list[Unit]] = defaultdict(list)
    for u in units:
        by_mod[u.modality].append(u)

    def ok(u: Unit) -> bool:
        if u.modality == "text":
            return len(u.text.split()) >= 120 and not re.search(
                r"acknowledg|broader impact|ethic", u.section, re.I
            )
        if u.modality == "figure":
            return bool(u.caption) and bool(u.description) and not u.figure_id.startswith("Fig.p")  # type: ignore[union-attr]
        return bool(u.caption) and len(u.markdown) > 200 and not (u.figure_id or "").startswith("Table p")

    out: dict[str, list[Any]] = {}
    for mod in ("text", "figure", "table"):
        pool = [u for u in by_mod[mod] if ok(u)]
        # spread across papers: round-robin over shuffled per-paper pools
        per_paper: dict[str, list[Unit]] = defaultdict(list)
        for u in pool:
            per_paper[u.paper_id].append(u)
        for lst in per_paper.values():
            rng.shuffle(lst)
        papers = list(per_paper)
        rng.shuffle(papers)
        picked: list[Unit] = []
        while len(picked) < counts.get(mod, 0) and any(per_paper.values()):
            for p in papers:
                if per_paper[p] and len(picked) < counts[mod]:
                    picked.append(per_paper[p].pop())
        out[mod] = picked
    # comparison pairs: two papers of the same topic group, an early method/abstract chunk from each
    early: dict[str, list[Unit]] = defaultdict(list)
    for u in by_mod["text"]:
        if len(u.text.split()) >= 120 and u.page <= 6:
            early[u.paper_id].append(u)
    pids = sorted(early)
    pairs: list[tuple[Unit, Unit]] = []
    attempts = 0
    while len(pairs) < counts.get("comparison", 0) and attempts < 1000:
        attempts += 1
        a, b = rng.sample(pids, 2)
        if (a, b) in [(x.paper_id, y.paper_id) for x, y in pairs]:
            continue
        pairs.append((rng.choice(early[a]), rng.choice(early[b])))
    out["comparison"] = pairs
    return out


class DatasetBuilder:
    def __init__(
        self, llm: LLMClient, aliases: dict[str, list[str]], curated: dict[str, list[str]] | None = None
    ) -> None:
        self.llm = llm
        self.aliases = aliases
        self.curated = curated or {}

    def generate_single(self, u: Unit) -> dict[str, Any] | None:
        name = short_name(u.paper_id, u.title, self.aliases, self.curated)
        user = f"Paper: {u.title}\nShort name to use: {name}\n\nSource:\n{_source_text(u)}"
        try:
            g, _ = self.llm.chat_json(
                [{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": user}],
                GenItem,
                max_tokens=220,
            )
        except Exception as e:
            log.warning("gen failed for %s: %s", u.id, e)
            return None
        return {
            "question": g.question.strip(),
            "gold_answer": g.answer.strip(),
            "gold_sources": [gold_source(u)],
            "modality": u.modality,
            "difficulty": g.difficulty if g.difficulty in ("easy", "medium", "hard") else "medium",
            "_source_text": [_source_text(u)],
            "_paper_names": [name],
            "_aliases": [self.aliases.get(u.paper_id, [])],
        }

    def generate_pair(self, a: Unit, b: Unit) -> dict[str, Any] | None:
        na, nb = (
            short_name(a.paper_id, a.title, self.aliases, self.curated),
            short_name(b.paper_id, b.title, self.aliases, self.curated),
        )
        user = f"Paper A: {na}\n{_source_text(a, 250)}\n\nPaper B: {nb}\n{_source_text(b, 250)}"
        try:
            g, _ = self.llm.chat_json(
                [{"role": "system", "content": PAIR_SYSTEM}, {"role": "user", "content": user}],
                GenItem,
                max_tokens=260,
            )
        except Exception as e:
            log.warning("pair gen failed: %s", e)
            return None
        return {
            "question": g.question.strip(),
            "gold_answer": g.answer.strip(),
            "gold_sources": [gold_source(a), gold_source(b)],
            "modality": "comparison",
            "difficulty": "hard" if g.difficulty == "hard" else "medium",
            "_source_text": [_source_text(a, 250), _source_text(b, 250)],
            "_paper_names": [na, nb],
            "_aliases": [self.aliases.get(a.paper_id, []), self.aliases.get(b.paper_id, [])],
        }

    @staticmethod
    def heuristic_ok(item: dict[str, Any]) -> tuple[bool, str]:
        q = item["question"]
        if not (6 <= len(q.split()) <= 45) or not q.endswith("?"):
            return False, "length/format"
        if re.search(
            r"\b(this|the) (paper|passage|source|text|study|work)\b(?! \w+ paper)", q, re.I
        ) and not any(n.split(" (")[0].strip('"').lower() in q.lower() for n in item["_paper_names"]):
            return False, "deictic reference"
        names = [n.split(" (")[0].strip('"') for n in item["_paper_names"]]
        titles = [n.split(" (", 1)[1][:-1] if " (" in n else n.strip('"') for n in item["_paper_names"]]
        mentioned = [
            nm.lower() in q.lower() or t.lower()[:30] in q.lower()
            for nm, t in zip(names, titles, strict=True)
        ]
        if item["modality"] == "comparison" and not all(mentioned):
            return False, "comparison must name both papers"
        if item["modality"] != "comparison" and not any(mentioned):
            return False, "does not name the paper"
        if not item["gold_answer"] or len(item["gold_answer"].split()) > 80:
            return False, "answer length"
        return True, ""

    def critic(self, item: dict[str, Any]) -> CriticScore | None:
        src = "\n\n".join(item["_source_text"])
        user = f"Source(s):\n{src}\n\nQuestion: {item['question']}\nReference answer: {item['gold_answer']}"
        try:
            c, _ = self.llm.chat_json(
                [{"role": "system", "content": CRITIC_SYSTEM}, {"role": "user", "content": user}],
                CriticScore,
                max_tokens=80,
            )
            return c
        except Exception as e:
            log.warning("critic failed: %s", e)
            return None

    def build(
        self, sampled: dict[str, list[Any]], targets: dict[str, int], seed: int = 13
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rng = random.Random(seed)
        stats: dict[str, Any] = {
            "generated": 0,
            "heuristic_rejected": defaultdict(int),
            "critic_rejected": 0,
            "kept": defaultdict(int),
        }
        kept: dict[str, list[dict[str, Any]]] = defaultdict(list)
        jobs: list[tuple[str, Any]] = [(m, u) for m in ("text", "figure", "table") for u in sampled[m]]
        jobs += [("comparison", pair) for pair in sampled["comparison"]]
        seen_q: set[str] = set()
        for mod, src in tqdm(jobs, desc="generate+critic"):
            if len(kept[mod]) >= targets[mod]:
                continue
            item = self.generate_pair(*src) if mod == "comparison" else self.generate_single(src)
            stats["generated"] += 1
            if item is None:
                continue
            ok, why = self.heuristic_ok(item)
            key = re.sub(r"\W+", " ", item["question"].lower()).strip()
            if ok and key in seen_q:
                ok, why = False, "duplicate"
            if not ok:
                stats["heuristic_rejected"][why] += 1
                continue
            c = self.critic(item)
            if c is None or min(c.answerable, c.self_contained, c.correct) < 4:
                stats["critic_rejected"] += 1
                continue
            seen_q.add(key)
            item["critic"] = c.model_dump()
            kept[mod].append(item)
        items: list[dict[str, Any]] = []
        for mod in ("text", "figure", "table", "comparison"):
            items += kept[mod][: targets[mod]]
            stats["kept"][mod] = min(len(kept[mod]), targets[mod])
        for q, kind in UNANSWERABLE:
            items.append(
                {
                    "question": q,
                    "gold_answer": "ABSTAIN",
                    "gold_sources": [],
                    "modality": "unanswerable",
                    "difficulty": kind,
                    "_source_text": [],
                    "_paper_names": [],
                }
            )
        rng.shuffle(items)
        for i, it in enumerate(items, 1):
            it["id"] = f"q{i:03d}"
        stats = json.loads(json.dumps(stats))
        return items, stats


def topic_pairs(units: list[Unit], topics: dict[str, str], n: int, seed: int = 29) -> list[tuple[Unit, Unit]]:
    """Comparison source pairs from two papers of the same topic (early text chunks)."""
    rng = random.Random(seed)
    early: dict[str, list[Unit]] = defaultdict(list)
    for u in units:
        if u.modality == "text" and len(u.text.split()) >= 120 and u.page <= 6:
            early[u.paper_id].append(u)
    by_topic: dict[str, list[str]] = defaultdict(list)
    for pid in early:
        by_topic[topics.get(pid, "other")].append(pid)
    pairs: list[tuple[Unit, Unit]] = []
    seen: set[frozenset[str]] = set()
    groups = [sorted(v) for v in by_topic.values() if len(v) >= 2]
    while len(pairs) < n and groups:
        g = rng.choice(groups)
        a, b = rng.sample(g, 2)
        if frozenset((a, b)) in seen:
            if len(seen) > n * 3:
                break
            continue
        seen.add(frozenset((a, b)))
        pairs.append((rng.choice(early[a]), rng.choice(early[b])))
    return pairs


def write_jsonl(items: list[dict[str, Any]], path: Path, keep_private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for it in items:
            row = {k: v for k, v in it.items() if keep_private or not k.startswith("_")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
