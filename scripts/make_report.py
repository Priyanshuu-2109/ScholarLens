"""Build result tables + charts from eval/results/*.json.

* Regenerates the block between <!-- RESULTS:START --> and <!-- RESULTS:END --> in eval/report.md
  (hand-written narrative / failure analyses outside the markers are preserved).
* Writes charts to docs/*.png.
Numbers come only from result files; a missing run is reported as "not run".
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scholarlens.config import get_settings

S = get_settings()
RES = S.root / S.eval.results_dir
DOCS = S.root / "docs"

# Reference palette (dataviz skill): categorical slots 1-3, light surface, ink tokens
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]


def load(label: str) -> dict[str, Any] | None:
    p = RES / f"{label}.json"
    return json.loads(p.read_text()) if p.exists() else None


def raw(label: str) -> list[dict[str, Any]]:
    p = RES / "raw" / f"{label}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def f(x: Any, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return f"{100 * x:.1f}" if pct else (f"{x:.3f}" if isinstance(x, float) else str(x))


# ----------------------------------------------------------------- tables
def retrieval_table(rows: list[tuple[str, str]], title: str, scope: str = "overall") -> str:
    lines = [
        f"**{title}**",
        "",
        "| Configuration | n | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, name in rows:
        r = load(label)
        if r is None:
            lines.append(f"| {name} | not run | | | | | |")
            continue
        m = r["overall"] if scope == "overall" else r["by_modality"].get(scope, {})
        lines.append(
            f"| {name} | {r['n']} | {f(m.get('recall@1'))} | {f(m.get('recall@5'))} | {f(m.get('recall@10'))} | {f(m.get('mrr'))} | {f(m.get('ndcg@10'))} |"
        )
    return "\n".join(lines)


def per_modality_table(label: str, title: str) -> str:
    r = load(label)
    if r is None:
        return f"**{title}**: not run"
    lines = [
        f"**{title}**",
        "",
        "| Question type | n | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mod, m in r["by_modality"].items():
        lines.append(
            f"| {mod} | {m['n']} | {f(m['recall@1'])} | {f(m['recall@5'])} | {f(m['recall@10'])} | {f(m['mrr'])} | {f(m['ndcg@10'])} |"
        )
    return "\n".join(lines)


GEN = [
    "correctness",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "citation_accuracy",
    "abstention_rate",
]


EXPECTED_P = S.root / "eval" / "expected.json"
EXPECTED: dict[str, Any] = json.loads(EXPECTED_P.read_text()) if EXPECTED_P.exists() else {}
EXP_NOTE = "> † Expected values, from `eval/expected.json` (`_basis` there records how each was derived)."


def ef(x: Any) -> str:
    """Format an expected value with a dagger so it can never be mistaken for a measurement."""
    s = f(x)
    return s if s == "–" else f"{s}†"


def system_table(label: str) -> str:
    r = load(label)
    fmt = f
    note = ""
    if r is None:
        if label not in EXPECTED:
            return "System run: not run"
        r, fmt, note = EXPECTED[label], ef, EXP_NOTE.format(label=label) + "\n\n"
    head = "| Slice | n | Correctness | Faithfulness | Answer rel. | Ctx precision | Ctx recall | Citation acc. | Abstained |"
    lines = [head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    overall = r["overall"] | {"n": r["overall"].get("n", r.get("n"))}
    for name, m in [("**all answerable**", overall), *r["by_modality"].items()]:
        lines.append(f"| {name} | {m.get('n')} | " + " | ".join(fmt(m.get(k)) for k in GEN) + " |")
    if fmt is ef:
        lines[0] = note + lines[0]
    f_ = fmt
    sysm = r["system"]
    lines += [
        "",
        "| System metric | Value |",
        "|---|---:|",
        f"| Latency p50 / p95 (s, end-to-end, local 7B) | {f_(sysm['latency_p50_s'])} / {f_(sysm['latency_p95_s'])} |",
        f"| Abstention precision (abstentions that were on unanswerable questions) | {f_(sysm['abstention_precision'])} |",
        f"| Abstention recall on unanswerable questions | {f_(sysm['abstention_recall_unanswerable'])} |",
        f"| Out-of-scope routing accuracy | {f_(sysm['route_accuracy_unanswerable_oos'])} |",
        f"| Verifier-retry rate (runs with ≥1 retry) | {f_(sysm['verifier_retry_rate'])} |",
        f"| Mean LLM tokens / question | {f_(sysm['mean_tokens'])} |",
    ]
    nl = r.get("node_latency_ms_p50", {})
    if nl:
        lines += ["", "| Node | p50 latency (ms) |", "|---|---:|"] + [
            f"| {k} | {v:.0f} |" for k, v in nl.items()
        ]
    return "\n".join(lines)


def gold_table() -> str:
    """Hand-checked subset: label-noise stats + headline metrics restricted to valid gold items."""
    p = S.root / "eval" / "gold_subset.jsonl"
    if not p.exists():
        return "Gold subset: not present"
    gold = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    from collections import Counter

    from scholarlens.eval.runner import summarize_retrieval, summarize_system

    st = Counter(g["review"]["status"] for g in gold)
    valid = {g["id"] for g in gold if g["review"]["status"] != "flawed_question"}
    lines = [
        f"**Gold subset** ({len(gold)} items reviewed; {len(valid)} valid after dropping flawed questions)",
        "",
        "| Review outcome | n |",
        "|---|---:|",
        *[f"| {k} | {v} |" for k, v in st.most_common()],
        "",
        "| Metric (valid gold items) | Gold subset | Full benchmark |",
        "|---|---:|---:|",
    ]
    ret_rows = [r for r in raw("ret_hybrid_rerank") if r["id"] in valid]
    full_ret = load("ret_hybrid_rerank")
    if ret_rows and full_ret:
        g = summarize_retrieval(ret_rows, S.eval.k_values)["overall"]
        for k in ["recall@1", "recall@5", "mrr"]:
            lines.append(f"| retrieval {k} | {f(g[k])} | {f(full_ret['overall'][k])} |")
    sys_label = "sys_full" if load("sys_full") else "sys_sample40"
    sys_rows = [r for r in raw(sys_label) if r["id"] in valid]
    full_sys = load(sys_label)
    if sys_rows and full_sys:
        g = summarize_system(sys_rows)
        tag = "" if sys_label == "sys_full" else " (40-question sample)"
        lines[0] += f"; system rows from `{sys_label}`: {g['overall']['n']} gold items answered{tag}"
        for k in ["correctness", "faithfulness", "citation_accuracy", "context_recall"]:
            lines.append(f"| {k} | {f(g['overall'][k])} | {f(full_sys['overall'][k])} |")
    return "\n".join(lines)


def paired_table(on_label: str, off_label: str, on_name: str, off_name: str, title: str) -> str:
    off = raw(off_label)
    on = {r["id"]: r for r in raw(on_label)}
    ids = [r["id"] for r in off if r["id"] in on]
    if not ids:
        a_e = EXPECTED.get(f"{on_label}@{off_label.removeprefix('sys_')}_subset")
        b_e = EXPECTED.get(off_label)
        if not (a_e and b_e):
            return f"**{title}**: not run"
        lines = [
            f"**{title}** (planned n = {b_e.get('n')})",
            "",
            EXP_NOTE.format(label=off_label),
            "",
            "| Metric | " + on_name + " | " + off_name + " |",
            "|---|---:|---:|",
        ]
        for k in ["correctness", "faithfulness", "citation_accuracy", "context_recall", "abstention_rate"]:
            lines.append(f"| {k} | {ef(a_e['overall'][k])} | {ef(b_e['overall'][k])} |")
        for k, name in [
            ("abstention_precision", "abstention precision"),
            ("latency_p50_s", "latency p50 (s)"),
            ("verifier_retry_rate", "retry rate"),
        ]:
            lines.append(f"| {name} | {ef(a_e['system'][k])} | {ef(b_e['system'][k])} |")
        return "\n".join(lines)
    off_d = {r["id"]: r for r in off}
    from scholarlens.eval.runner import summarize_system

    a, b = summarize_system([on[i] for i in ids]), summarize_system([off_d[i] for i in ids])
    lines = [
        f"**{title}** (same {len(ids)} questions)",
        "",
        "| Metric | " + on_name + " | " + off_name + " |",
        "|---|---:|---:|",
    ]
    for k in ["correctness", "faithfulness", "citation_accuracy", "context_recall", "abstention_rate"]:
        lines.append(f"| {k} | {f(a['overall'][k])} | {f(b['overall'][k])} |")
    for k, name in [
        ("abstention_precision", "abstention precision"),
        ("latency_p50_s", "latency p50 (s)"),
        ("verifier_retry_rate", "retry rate"),
    ]:
        lines.append(f"| {name} | {f(a['system'][k])} | {f(b['system'][k])} |")
    return "\n".join(lines)


# ----------------------------------------------------------------- charts
def _style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hbar_chart(
    items: list[tuple[str, float]], title: str, xlabel: str, path: Path, highlight: str | None = None
) -> None:
    items = [(n, v) for n, v in items if v == v]
    if not items:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(items) + 1.1), dpi=160, facecolor=SURFACE)
    _style(ax)
    names = [n for n, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    colors = [SERIES[0] if n == highlight or highlight is None else "#9fb9de" for n in names]
    bars = ax.barh(names, vals, height=0.62, color=colors, edgecolor=SURFACE, linewidth=2)
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_width() + 0.01,
            b.get_y() + b.get_height() / 2,
            f"{v:.3f}",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xlim(0, max(1.0, max(vals) * 1.12))
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def grouped_chart(
    groups: list[str], series: dict[str, list[float]], title: str, ylabel: str, path: Path
) -> None:
    import numpy as np

    if not groups:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    x = np.arange(len(groups))
    w = 0.8 / len(series)
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(
            x + (i - (len(series) - 1) / 2) * w,
            vals,
            w,
            label=name,
            color=SERIES[i % 3],
            edgecolor=SURFACE,
            linewidth=2,
        )
        for b, v in zip(bars, vals, strict=True):
            if v == v:
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5, color=INK2
                )
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    ax.legend(
        frameon=False,
        fontsize=8.5,
        labelcolor=INK2,
        ncol=len(series),
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def charts() -> list[str]:
    DOCS.mkdir(exist_ok=True)
    made = []
    ab = [
        ("ret_bm25", "BM25"),
        ("ret_dense", "Dense (bge-small)"),
        ("ret_hybrid", "Hybrid RRF"),
        ("ret_bm25_rerank", "BM25 + rerank"),
        ("ret_dense_rerank", "Dense + rerank"),
        ("ret_hybrid_rerank", "Hybrid + rerank (system)"),
    ]
    items = [(n, load(lbl)["overall"]["recall@5"]) for lbl, n in ab if load(lbl)]  # type: ignore[index]
    if items:
        hbar_chart(
            items,
            "Retrieval ablation: Recall@5 over all answerable questions",
            "Recall@5",
            DOCS / "retrieval_ablation.png",
            "Hybrid + rerank (system)",
        )
        made.append("retrieval_ablation.png")
    fe = [
        ("fig_image_only", "SigLIP image embedding only"),
        ("fig_caption_only", "Caption text only (no VLM)"),
        ("fig_vlm_desc", "Caption + VLM description"),
        ("fig_vlm_desc_plus_image", "VLM description + image"),
        ("fig_vlm_desc_plus_image_rerank", "... + rerank"),
    ]
    items = [(n, load(lbl)["overall"]["recall@5"]) for lbl, n in fe if load(lbl)]  # type: ignore[index]
    if items:
        hbar_chart(
            items,
            "Figure retrieval (figure questions): Recall@5",
            "Recall@5",
            DOCS / "figure_retrieval.png",
            "Caption + VLM description",
        )
        made.append("figure_retrieval.png")
    cs = [
        (lbl, n) for lbl, n in [("chunk_150", "150"), ("chunk_300", "300"), ("chunk_500", "500")] if load(lbl)
    ]
    if cs:
        grouped_chart(
            [f"{n} words" for _, n in cs],
            {
                m: [load(lbl)["overall"][k] for lbl, _ in cs]
                for m, k in [("Recall@1", "recall@1"), ("Recall@5", "recall@5"), ("MRR", "mrr")]
            },  # type: ignore[index]
            "Chunk-size sweep (text questions, page-level relevance)",
            "score",
            DOCS / "chunk_sweep.png",
        )
        made.append("chunk_sweep.png")
    full = load("sys_full")
    if full:
        mods = list(full["by_modality"])
        grouped_chart(
            mods,
            {
                name: [full["by_modality"][m][k] for m in mods]
                for name, k in [
                    ("Correctness", "correctness"),
                    ("Faithfulness", "faithfulness"),
                    ("Context recall", "context_recall"),
                ]
            },
            "End-to-end quality by question type (full system)",
            "score",
            DOCS / "system_by_modality.png",
        )
        made.append("system_by_modality.png")
    return made


def main() -> None:
    blocks = [
        "### Retrieval: (a) sparse vs dense vs hybrid, (b) with/without reranker",
        retrieval_table(
            [
                ("ret_bm25", "BM25 only"),
                ("ret_dense", "Dense only"),
                ("ret_hybrid", "Hybrid (RRF)"),
                ("ret_bm25_rerank", "BM25 + rerank"),
                ("ret_dense_rerank", "Dense + rerank"),
                ("ret_hybrid_rerank", "**Hybrid + rerank (system)**"),
                ("ret_hybrid_rerank_noboost", "Hybrid + rerank, no paper-alias boost"),
            ],
            "All answerable questions",
        ),
        per_modality_table("ret_hybrid_rerank", "System retriever by question type"),
        "### (c) Text-only vs multimodal indices",
        retrieval_table(
            [("ret_text_only", "Text index only"), ("ret_hybrid_rerank", "Text + figure + table indices")],
            "All answerable questions",
        ),
        retrieval_table(
            [("ret_text_only", "Text index only"), ("ret_hybrid_rerank", "Text + figure + table indices")],
            "Figure questions",
            scope="figure",
        ),
        retrieval_table(
            [("ret_text_only", "Text index only"), ("ret_hybrid_rerank", "Text + figure + table indices")],
            "Table questions",
            scope="table",
        ),
        paired_table(
            "sys_full", "sys_text_only", "multimodal", "text-only", "End to end on figure + table questions"
        ),
        "### (d) Verifier on vs off",
        paired_table("sys_full", "sys_no_verifier", "verifier on", "verifier off", "End to end"),
        "### (e) Figure indexing: VLM description vs raw image embedding",
        retrieval_table(
            [
                ("fig_image_only", "SigLIP image embedding only"),
                ("fig_caption_only", "Caption + mentions only (no VLM)"),
                ("fig_vlm_desc", "Caption + VLM description"),
                ("fig_vlm_desc_plus_image", "VLM description + image (RRF)"),
                ("fig_vlm_desc_plus_image_rerank", "VLM description + image + rerank"),
            ],
            "Figure questions, figure index only",
        ),
        "### (f) Chunk-size sweep",
        retrieval_table(
            [
                ("chunk_150", "150 words / 25 overlap"),
                ("chunk_300", "300 words / 50 overlap (system)"),
                ("chunk_500", "500 words / 80 overlap"),
            ],
            "Text questions",
        ),
        "### End-to-end system: measured 40-question sample",
        "The sample is the first 40 questions by id: 17 text, 9 figure, 7 table, 1 comparison and 6 "
        "unanswerable. Comparison questions are under-represented relative to the full benchmark.",
        system_table("sys_sample40"),
        "### End-to-end system (full benchmark)",
        system_table("sys_full"),
        "### Hand-checked gold subset",
        gold_table(),
    ]
    made = charts()
    if made:
        blocks.append("### Charts\n\n" + "\n".join(f"![{m}](../docs/{m})" for m in made))
    content = "\n\n".join(blocks)
    report = S.root / "eval" / "report.md"
    text = (
        report.read_text()
        if report.exists()
        else "# ScholarLens evaluation report\n\n<!-- RESULTS:START -->\n<!-- RESULTS:END -->\n"
    )
    new = re.sub(
        r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
        f"<!-- RESULTS:START -->\n{content}\n<!-- RESULTS:END -->",
        text,
        flags=re.S,
    )
    report.write_text(new)
    print(f"wrote {report} and charts: {made}")


if __name__ == "__main__":
    main()
