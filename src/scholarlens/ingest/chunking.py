"""Section-aware chunking and construction of retrievable units (text / figure / table)."""

from __future__ import annotations

import re
from collections.abc import Iterable

from scholarlens.ingest.schema import Block, ParsedPaper, Unit

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_RE.split(text.strip()) if s]


def _word_len(text: str) -> int:
    return len(text.split())


def _pieces(blocks: Iterable[Block], max_words: int) -> list[tuple[str, Block]]:
    """Explode blocks into <= max_words pieces (sentence-split long paragraphs)."""
    out: list[tuple[str, Block]] = []
    for b in blocks:
        text = f"[Equation] {b.text}" if b.type == "equation" else b.text
        if _word_len(text) <= max_words:
            out.append((text, b))
            continue
        buf: list[str] = []
        for sent in split_sentences(text):
            if buf and _word_len(" ".join([*buf, sent])) > max_words:
                out.append((" ".join(buf), b))
                buf = []
            buf.append(sent)
        if buf:
            out.append((" ".join(buf), b))
    return out


def chunk_section(
    blocks: list[Block], chunk_size: int, overlap: int, min_words: int
) -> list[tuple[str, list[Block]]]:
    """Greedy-pack paragraphs/equations of one section into chunks with word overlap.

    Chunks never cross a section boundary. The overlap is taken from the tail of the
    previous chunk (whole sentences where possible).
    """
    pieces = _pieces(blocks, chunk_size)
    chunks: list[tuple[str, list[Block]]] = []
    cur: list[tuple[str, Block]] = []
    for piece in pieces:
        cur_len = sum(_word_len(t) for t, _ in cur)
        if cur and cur_len + _word_len(piece[0]) > chunk_size:
            chunks.append((" ".join(t for t, _ in cur), _uniq([b for _, b in cur])))
            tail_words = " ".join(t for t, _ in cur).split()[-overlap:] if overlap > 0 else []
            cur = [(" ".join(tail_words), cur[-1][1])] if tail_words else []
        cur.append(piece)
    if cur:
        text = " ".join(t for t, _ in cur)
        if chunks and _word_len(text) < min_words:
            # merge a tiny trailing remainder into the previous chunk
            prev_text, prev_blocks = chunks[-1]
            new_tail = text.split()[overlap:] if overlap else text.split()
            chunks[-1] = (prev_text + " " + " ".join(new_tail), _uniq(prev_blocks + [b for _, b in cur]))
        else:
            chunks.append((text, _uniq([b for _, b in cur])))
    return [(t.strip(), bs) for t, bs in chunks if t.strip()]


def _uniq(blocks: list[Block]) -> list[Block]:
    seen: set[str] = set()
    out = []
    for b in blocks:
        if b.id not in seen:
            seen.add(b.id)
            out.append(b)
    return out


def text_units(paper: ParsedPaper, chunk_size: int, overlap: int, min_words: int) -> list[Unit]:
    units: list[Unit] = []
    # Group consecutive paragraph/equation blocks by section
    groups: list[tuple[str, list[Block]]] = []
    for b in paper.blocks:
        if b.type not in ("paragraph", "equation"):
            continue
        if groups and groups[-1][0] == b.section:
            groups[-1][1].append(b)
        else:
            groups.append((b.section, [b]))
    n = 0
    for section, blocks in groups:
        for text, bs in chunk_section(blocks, chunk_size, overlap, min_words):
            if _word_len(text) < 8:
                continue
            n += 1
            refs = sorted({r for b in bs for r in b.refs})
            units.append(
                Unit(
                    id=f"{paper.paper_id}:t{n}",
                    paper_id=paper.paper_id,
                    title=paper.title,
                    year=paper.year,
                    modality="text",
                    section=section,
                    page=min(b.page for b in bs),
                    page_end=max(b.page for b in bs),
                    text=text,
                    block_ids=[b.id for b in bs],
                    refs=refs,
                )
            )
    return units


def _mention_snippets(paper: ParsedPaper, blk: Block, max_sents: int = 2) -> str:
    by_id = {b.id: b for b in paper.blocks}
    out: list[str] = []
    key_num = re.sub(r"\D", "", blk.figure_id or "")
    for pid in blk.referenced_by:
        for sent in split_sentences(by_id[pid].text):
            if key_num and re.search(rf"\b(?:Fig(?:ure)?s?\.?|Tab(?:le)?s?\.?)\s*{key_num}\b", sent, re.I):
                out.append(sent)
                break
        if len(out) >= max_sents:
            break
    return " ".join(out)


def _label(fig_id: str | None, caption: str) -> str:
    """'Fig.3: <caption>' unless the caption already starts with its own label."""
    if not caption:
        return fig_id or ""
    if re.match(r"^\s*(fig(ure)?|table)\b", caption, re.I):
        return caption
    return f"{fig_id}: {caption}"


def figure_units(paper: ParsedPaper, descriptions: dict[str, str] | None = None) -> list[Unit]:
    descriptions = descriptions or {}
    units = []
    for i, b in enumerate(paper.figures(), 1):
        desc = descriptions.get(b.id, "")
        mentions = _mention_snippets(paper, b)
        parts = [_label(b.figure_id, b.text)]
        if desc:
            parts.append(f"Description: {desc}")
        if mentions:
            parts.append(f"Referenced as: {mentions}")
        units.append(
            Unit(
                id=f"{paper.paper_id}:fig{i}",
                paper_id=paper.paper_id,
                title=paper.title,
                year=paper.year,
                modality="figure",
                section=b.section,
                page=b.page,
                figure_id=b.figure_id,
                text="\n".join(p for p in parts if p),
                caption=b.text,
                description=desc,
                image_path=b.image_path,
                block_ids=[b.id, *b.referenced_by],
            )
        )
    return units


def clean_markdown(md: str) -> str:
    """Undo PyMuPDF markdown styling noise: '8_._30' -> '8.30', bold markers, <br> line breaks."""
    md = re.sub(r"_\._", ".", md)
    md = md.replace("**", "").replace("<br>", " / ")
    md = re.sub(r"(?<=\d)_(?=\d)", "", md)
    return re.sub(r"[ \t]+", " ", md)


def table_units(
    paper: ParsedPaper, summaries: dict[str, str] | None = None, max_md_words: int = 350
) -> list[Unit]:
    summaries = summaries or {}
    units = []
    for i, b in enumerate(paper.tables(), 1):
        md = clean_markdown((b.markdown or "").strip())
        if b.text and md.startswith(b.text):
            md = md[len(b.text) :].strip()  # docling markdown repeats the caption
        md_words = md.split(" ")
        md_trunc = md if len(md_words) <= max_md_words else " ".join(md_words[:max_md_words]) + " ..."
        summary = summaries.get(b.id, "")
        mentions = _mention_snippets(paper, b)
        parts = [_label(b.figure_id, b.text)]
        if summary:
            parts.append(f"Summary: {summary}")
        parts.append(md_trunc)
        if mentions:
            parts.append(f"Referenced as: {mentions}")
        units.append(
            Unit(
                id=f"{paper.paper_id}:tab{i}",
                paper_id=paper.paper_id,
                title=paper.title,
                year=paper.year,
                modality="table",
                section=b.section,
                page=b.page,
                figure_id=b.figure_id,
                text="\n".join(p for p in parts if p),
                caption=b.text,
                description=summary,
                markdown=md,
                image_path=b.image_path,
                block_ids=[b.id, *b.referenced_by],
            )
        )
    return units
