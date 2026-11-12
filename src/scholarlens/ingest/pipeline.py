"""End-to-end ingestion: parse -> enrich (VLM/LLM) -> chunk -> embed -> index.

Idempotent and incremental:
* a PDF is re-parsed only if its sha256 differs from the one stored in ``parsed.json``;
* VLM descriptions / table summaries are cached by content hash;
* embeddings are cached by sha256(model | text) in SQLite;
so re-running after adding one PDF only does work for that PDF. The FAISS/BM25 indices
themselves are rebuilt from cached vectors (a few seconds for ~10k units) and swapped atomically.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scholarlens.config import Settings
from scholarlens.ingest.chunking import figure_units, table_units, text_units
from scholarlens.ingest.enrich import describe_figures, summarize_tables
from scholarlens.ingest.schema import ParsedPaper, Unit
from scholarlens.llm import LLMClient
from scholarlens.retrieve.store import IndexStore, index_text
from scholarlens.utils import get_logger, sha256_file

log = get_logger(__name__)


@dataclass
class IngestReport:
    parsed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    units: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


def corpus_meta(s: Settings) -> dict[str, dict[str, Any]]:
    if not s.p.corpus_file.exists():
        return {}
    data = yaml.safe_load(s.p.corpus_file.read_text()) or {}
    return {p["id"]: p for p in data.get("papers", [])}


def load_parsed(s: Settings, paper_id: str) -> ParsedPaper | None:
    p = s.p.parsed_dir / paper_id / "parsed.json"
    return ParsedPaper.model_validate_json(p.read_text()) if p.exists() else None


def parse_all(s: Settings, pdfs: list[Path], report: IngestReport, force: bool = False) -> list[ParsedPaper]:
    from scholarlens.ingest.parser import _converter, parse_pdf

    meta = corpus_meta(s)
    papers: list[ParsedPaper] = []
    for i, pdf in enumerate(pdfs, 1):
        pid = pdf.stem
        existing = load_parsed(s, pid)
        if existing and not force and existing.sha256 == sha256_file(pdf):
            report.skipped.append(pid)
            papers.append(existing)
            continue
        m = meta.get(pid, {})
        t0 = time.perf_counter()
        try:
            paper = parse_pdf(
                pdf,
                s.p.parsed_dir / pid,
                paper_id=pid,
                title=m.get("title"),
                year=m.get("year"),
                images_scale=s.ingest.images_scale,
                do_ocr=s.ingest.do_ocr,
            )
        except Exception as e:  # keep going; report at the end
            log.exception("parse failed for %s", pid)
            report.failed[pid] = repr(e)
            continue
        dt = time.perf_counter() - t0
        log.info(
            "[%d/%d] parsed %s in %.1fs: %d figures, %d tables, %d blocks",
            i,
            len(pdfs),
            pid,
            dt,
            len(paper.figures()),
            len(paper.tables()),
            len(paper.blocks),
        )
        report.parsed.append(pid)
        papers.append(paper)
    _converter.cache_clear()  # release Docling layout/table models before loading embedders
    gc.collect()
    return papers


def build_units(
    s: Settings, papers: list[ParsedPaper], descriptions: dict[str, str], summaries: dict[str, str]
) -> list[Unit]:
    units: list[Unit] = []
    for p in papers:
        units += text_units(p, s.ingest.chunk_size, s.ingest.chunk_overlap, s.ingest.min_chunk_words)
        units += figure_units(p, descriptions)
        units += table_units(p, summaries)
    return units


def embed_and_index(s: Settings, units: list[Unit], index_name: str) -> IndexStore:
    from scholarlens.retrieve.encoders import get_image_encoder, get_text_encoder

    texts = [index_text(u) for u in units]
    text_vecs = get_text_encoder(s).encode_docs(texts)
    figs = [u for u in units if u.modality == "figure"]
    image_vecs = None
    if figs:
        image_vecs = get_image_encoder(s).encode_images([s.p.parsed_dir / u.image_path for u in figs])  # type: ignore[operator]
    from scholarlens.retrieve.aliases import build_aliases

    curated = {pid: m.get("aliases", []) for pid, m in corpus_meta(s).items() if m.get("aliases")}
    manifest = {
        "index_name": index_name,
        "aliases": build_aliases(units, curated),
        "models": s.models.model_dump(),
        "vlm_model": s.llm.vlm_model,
        "chunking": {"size": s.ingest.chunk_size, "overlap": s.ingest.chunk_overlap},
        "papers": sorted({u.paper_id for u in units}),
    }
    return IndexStore.build(s.p.index_dir / index_name, units, text_vecs, image_vecs, manifest)


def run_ingest(
    s: Settings,
    *,
    pdf_dir: Path | None = None,
    paper_ids: list[str] | None = None,
    index_name: str = "main",
    force_parse: bool = False,
    use_llm: bool | None = None,
) -> IngestReport:
    report = IngestReport()
    pdf_dir = pdf_dir or s.p.pdf_dir
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if paper_ids:
        pdfs = [p for p in pdfs if p.stem in set(paper_ids)]
    if not pdfs:
        raise FileNotFoundError(f"no PDFs found in {pdf_dir}")

    t0 = time.perf_counter()
    papers = parse_all(s, pdfs, report, force=force_parse)
    report.seconds["parse"] = round(time.perf_counter() - t0, 1)

    llm: LLMClient | None = LLMClient(s.llm)
    if use_llm is False or (use_llm is None and not llm.health()):  # type: ignore[union-attr]
        if use_llm is None:
            log.warning(
                "LLM backend unreachable at %s: skipping VLM captions and table summaries", s.llm.base_url
            )
        llm = None

    t0 = time.perf_counter()
    all_figs = [f for p in papers for f in p.figures()]
    descriptions = describe_figures(all_figs, s, llm, enabled=s.ingest.vlm_captions)
    report.seconds["vlm"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    all_tabs = [t for p in papers for t in p.tables()]
    summaries = summarize_tables(all_tabs, s, llm, enabled=s.ingest.table_summaries)
    report.seconds["table_summaries"] = round(time.perf_counter() - t0, 1)

    units = build_units(s, papers, descriptions, summaries)
    report.units = {m: sum(u.modality == m for u in units) for m in ("text", "figure", "table")}

    t0 = time.perf_counter()
    embed_and_index(s, units, index_name)
    report.seconds["embed_index"] = round(time.perf_counter() - t0, 1)
    log.info("ingest done: %s", json.dumps(report.to_dict()))
    return report


def rebuild_index_variant(s: Settings, index_name: str, use_descriptions: bool = True) -> IndexStore:
    """Re-chunk already-parsed papers (e.g. chunk-size sweep) using cached enrichments only.

    ``use_descriptions=False`` builds the caption-only figure index used by ablation (e).
    """
    papers = [p for d in sorted(s.p.parsed_dir.iterdir()) if d.is_dir() and (p := load_parsed(s, d.name))]
    all_figs = [f for p in papers for f in p.figures()]
    all_tabs = [t for p in papers for t in p.tables()]
    descriptions = describe_figures(all_figs, s, None) if use_descriptions else {}
    summaries = summarize_tables(all_tabs, s, None)
    units = build_units(s, papers, descriptions, summaries)
    return embed_and_index(s, units, index_name)


def ensure_vectors_cached(units: list[Unit]) -> np.ndarray:  # pragma: no cover - helper for notebooks
    from scholarlens.retrieve.encoders import get_text_encoder

    return get_text_encoder().encode_docs([index_text(u) for u in units])
