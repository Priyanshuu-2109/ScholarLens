"""Layout-aware PDF parsing: Docling (layout + TableFormer) + PyMuPDF (crops, formula text).

Why Docling: its layout model detects figures (including vector graphics, which most arXiv
figures are), tables with cell structure, captions, formulas and section headers. Pure
PyMuPDF only sees embedded raster images and text spans. PyMuPDF is still used for cheap,
high-quality region renders and for text inside formula/table bboxes.

Post-processing done here (Docling's own caption linking is incomplete):
* figure captions own every picture above them on the page, so subfigures are merged into one
  figure whose crop is the union bbox;
* table captions are matched to the nearest table;
* paragraphs are scanned for "Fig. 3" / "Table 2" mentions and linked both ways;
* the reference list is dropped (it hurts retrieval), appendices are kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import pymupdf

from scholarlens.ingest.schema import Block, ParsedPaper
from scholarlens.utils import get_logger, sha256_file

log = get_logger(__name__)

FIG_CAP_RE = re.compile(r"^\s*(?:Figure|Fig\.?)\s*([A-Z]?\d+)\s*[:.|]", re.I)
TAB_CAP_RE = re.compile(r"^\s*Table\s*([A-Z]?\d+)\s*[:.|]", re.I)
MENTION_RE = re.compile(
    r"\b(Fig(?:ure)?s?\.?|Tab(?:le)?s?\.?)\s*([A-Z]?\d+)\b((?:\s*(?:,|and|&|-|–)\s*\d+\b)*)", re.I
)
REFS_HEADER_RE = re.compile(r"^\s*(?:\d+\.?\s*)?(references|bibliography)\s*$", re.I)
SKIP_LABELS = {"page_header", "page_footer", "footnote", "document_index"}
MIN_FIG_AREA = 1500.0  # pt^2; drops icons/logos


def figure_key(kind: str, num: str | int) -> str:
    return f"Fig.{num}" if kind.lower().startswith("fig") else f"Table {num}"


def find_mentions(text: str) -> list[str]:
    """Return normalised figure/table ids mentioned in text, e.g. ['Fig.3', 'Table 1']."""
    out: list[str] = []
    for m in MENTION_RE.finditer(text):
        kind, first, rest = m.group(1), m.group(2), m.group(3) or ""
        nums = [first, *re.findall(r"\d+", rest)]
        if ("-" in rest or "–" in rest) and nums[0].isdigit():
            lo, hi = int(nums[0]), int(nums[-1])
            if 0 < hi - lo < 10:
                nums = [str(n) for n in range(lo, hi + 1)]
        for n in nums:
            key = figure_key(kind, n)
            if key not in out:
                out.append(key)
    return out


@dataclass
class _Item:
    label: str
    page: int
    bbox: tuple[float, float, float, float]  # top-left origin
    text: str
    caption: str = ""
    ref: Any = None
    children: list[_Item] = field(default_factory=list)

    @property
    def area(self) -> float:
        x0, y0, x1, y1 = self.bbox
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)


@lru_cache(maxsize=1)
def _converter(images_scale: float, do_ocr: bool) -> Any:
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    from scholarlens.utils import pick_device

    device = AcceleratorDevice.MPS if pick_device() == "mps" else AcceleratorDevice.CPU
    opts = PdfPipelineOptions(
        do_ocr=do_ocr,
        generate_picture_images=False,  # we render crops ourselves with PyMuPDF
        images_scale=1.0,
        accelerator_options=AcceleratorOptions(device=device, num_threads=8),
    )
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def _union(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _h_overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / max(1e-6, min(a[2] - a[0], b[2] - b[0]))


def _clean(text: str) -> str:
    text = text.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"\s+", " ", text).strip()


def _docling_items(pdf_path: Path, images_scale: float, do_ocr: bool) -> list[_Item]:
    doc = _converter(images_scale, do_ocr).convert(str(pdf_path)).document
    items: list[_Item] = []
    for node, _level in doc.iterate_items():
        label = str(getattr(node, "label", ""))
        if label in SKIP_LABELS or not getattr(node, "prov", None):
            continue
        prov = node.prov[0]
        page_h = doc.pages[prov.page_no].size.height
        bb = prov.bbox.to_top_left_origin(page_h)
        bbox = (float(bb.l), float(bb.t), float(bb.r), float(bb.b))
        text = _clean(getattr(node, "text", "") or "")
        caption = ""
        if label in ("picture", "table"):
            caption = _clean(node.caption_text(doc) or "")
        item = _Item(label=label, page=prov.page_no, bbox=bbox, text=text, caption=caption, ref=node)
        if label == "table":
            item.text = _table_markdown(node, doc)
        items.append(item)
    return items


def _table_markdown(node: Any, doc: Any) -> str:
    try:
        data = node.data
        if data is not None and data.num_rows >= 2 and data.num_cols >= 2:
            return str(node.export_to_markdown(doc))
    except Exception as e:  # pragma: no cover - docling edge cases
        log.debug("table export failed: %s", e)
    return ""  # filled later from PyMuPDF


def _pymupdf_table(page: pymupdf.Page, rect: pymupdf.Rect) -> str:
    """Fallback table extraction inside a bbox: find_tables, else line-preserving raw text."""
    try:
        tabs = page.find_tables(clip=rect)
        if tabs.tables:
            md = tabs.tables[0].to_markdown()
            if md.count("|") > 6:
                return str(md)
    except Exception:  # pragma: no cover
        pass
    lines = [ln.strip() for ln in page.get_text("text", clip=rect).splitlines() if ln.strip()]
    return "```\n" + "\n".join(lines) + "\n```" if lines else ""


def _is_caption(item: _Item, regex: re.Pattern[str]) -> bool:
    return item.label in ("caption", "text", "paragraph") and bool(regex.match(item.text))


def _pymupdf_blocks(page: pymupdf.Page) -> list[tuple[tuple[float, float, float, float], str]]:
    out = []
    for b in page.get_text("blocks"):
        if b[6] == 0:  # text block
            out.append(((b[0], b[1], b[2], b[3]), _clean(b[4])))
    return out


def _orphan_region(page: pymupdf.Page, cap: _Item) -> tuple[float, float, float, float] | None:
    """Region above a caption that contains graphics (for captions Docling found no picture for)."""
    blocks = _pymupdf_blocks(page)
    text_x0 = min((b[0][0] for b in blocks), default=page.rect.x0 + 50)
    text_x1 = max((b[0][2] for b in blocks), default=page.rect.x1 - 50)
    wide = (cap.bbox[2] - cap.bbox[0]) > 0.55 * (text_x1 - text_x0)
    x0, x1 = (text_x0, text_x1) if wide else (cap.bbox[0], cap.bbox[2])
    col = (x0, 0.0, x1, 0.0)
    top = page.rect.y0 + 36
    for bb, text in blocks:
        if bb[3] <= cap.bbox[1] - 2 and _h_overlap(col, bb) > 0.5 and len(text.split()) >= 15:
            top = max(top, bb[3])
    region = (x0, top + 2, x1, cap.bbox[1] - 2)
    if region[3] - region[1] < 40:
        return None
    rect = pymupdf.Rect(*region)
    n_draw = sum(1 for d in page.get_drawings() if pymupdf.Rect(d["rect"]).intersects(rect))
    n_img = sum(1 for im in page.get_image_info() if pymupdf.Rect(im["bbox"]).intersects(rect))
    return region if (n_draw >= 3 or n_img >= 1) else None


FigGroup = tuple[str, list[_Item], _Item | None, tuple[float, float, float, float]]


def _clip_to_caption(
    bbox: tuple[float, float, float, float], cap: _Item, caps: list[_Item]
) -> tuple[float, float, float, float]:
    """Stop a (possibly over-merged) picture region at its own caption and at captions above it."""
    x0, y0, x1, y1 = bbox
    if cap.bbox[1] > y0 + 20:  # caption sits below/inside the region -> region ends at caption
        y1 = min(y1, cap.bbox[1] - 1)
        for other in caps:
            if other is cap or _h_overlap(bbox, other.bbox) < 0.3:
                continue
            if y0 - 5 <= other.bbox[1] and other.bbox[3] < cap.bbox[1]:
                y0 = max(y0, other.bbox[3] + 1)
    return (x0, y0, x1, y1) if y1 - y0 > 20 else bbox


def _assign_figures(items: list[_Item], pdf: pymupdf.Document) -> list[FigGroup]:
    """Group picture items per figure caption. Returns (figure_id, pictures, caption, bbox).

    Captions Docling missed are recovered from PyMuPDF text blocks; captions with no detected
    picture get the graphics region directly above them.
    """
    by_page: dict[int, list[_Item]] = {p: [] for p in range(1, pdf.page_count + 1)}
    for it in items:
        by_page.setdefault(it.page, []).append(it)

    groups: list[FigGroup] = []
    seen_nums: set[str] = set()
    for page_no, page_items in sorted(by_page.items()):
        page = pdf[page_no - 1]
        pics = [it for it in page_items if it.label in ("picture", "chart") and it.area >= MIN_FIG_AREA]
        caps = [it for it in page_items if _is_caption(it, FIG_CAP_RE)]
        nums = {FIG_CAP_RE.match(c.text).group(1) for c in caps}  # type: ignore[union-attr]
        for bb, text in _pymupdf_blocks(page):
            m = FIG_CAP_RE.match(text)
            if m and m.group(1) not in nums and m.group(1) not in seen_nums:
                caps.append(_Item(label="caption", page=page_no, bbox=bb, text=text))
                nums.add(m.group(1))
        assigned: dict[int, list[_Item]] = {id(c): [] for c in caps}
        loose: list[_Item] = []
        for pic in pics:
            m = FIG_CAP_RE.match(pic.caption) if pic.caption else None
            target = None
            if m:
                target = next((c for c in caps if FIG_CAP_RE.match(c.text).group(1) == m.group(1)), None)  # type: ignore[union-attr]
            if target is None:
                # nearest caption below the picture with horizontal overlap; else nearest overall
                below = [
                    c for c in caps if c.bbox[1] >= pic.bbox[3] - 5 and _h_overlap(pic.bbox, c.bbox) > 0.2
                ]
                cands = below or caps
                if cands:
                    target = min(cands, key=lambda c: abs(c.bbox[1] - pic.bbox[3]))
            if target is None:
                loose.append(pic)
            else:
                assigned[id(target)].append(pic)
        for cap in caps:
            num = FIG_CAP_RE.match(cap.text).group(1)  # type: ignore[union-attr]
            if num in seen_nums:
                continue  # "Figure 3:" repeated (e.g. continued figure) - keep first
            members = assigned[id(cap)]
            if not members:
                region = _orphan_region(page, cap)
                if region is None:
                    continue
                members = [_Item(label="picture", page=page_no, bbox=region, text="")]
            seen_nums.add(num)
            bbox = _clip_to_caption(_union([m.bbox for m in members]), cap, caps)
            groups.append((figure_key("fig", num), members, cap, bbox))
        # Uncaptioned large pictures are kept as anonymous figures
        for n, pic in enumerate(p for p in loose if p.area > 20000):
            groups.append((f"Fig.p{page_no}-{n + 1}", [pic], None, pic.bbox))
    return groups


def parse_pdf(
    pdf_path: Path,
    out_dir: Path,
    *,
    paper_id: str | None = None,
    title: str | None = None,
    year: int | None = None,
    images_scale: float = 2.0,
    do_ocr: bool = False,
) -> ParsedPaper:
    """Parse one PDF into structured blocks and write figure/table crops into ``out_dir``."""
    paper_id = paper_id or pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    items = _docling_items(pdf_path, images_scale, do_ocr)
    pdf = pymupdf.open(pdf_path)
    zoom = pymupdf.Matrix(images_scale, images_scale)

    def crop(page_no: int, bbox: tuple[float, float, float, float], name: str) -> str:
        page = pdf[page_no - 1]
        rect = pymupdf.Rect(bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2)
        rect &= page.rect
        pix = page.get_pixmap(matrix=zoom, clip=rect, alpha=False)
        pix.save(out_dir / name)
        return f"{paper_id}/{name}"

    blocks: list[Block] = []
    counter = 0

    def new_id() -> str:
        nonlocal counter
        counter += 1
        return f"{paper_id}:b{counter}"

    # --- figures (computed up-front so captions are not re-emitted as paragraphs)
    fig_groups = _assign_figures(items, pdf)
    consumed: set[int] = set()
    fig_blocks_by_anchor: dict[int, Block] = {}
    for fig_id, pics, cap, bbox in fig_groups:
        page = pics[0].page
        safe = re.sub(r"[^A-Za-z0-9]+", "_", fig_id).strip("_")
        blk = Block(
            id=new_id(),
            paper_id=paper_id,
            type="figure",
            page=page,
            bbox=bbox,
            text=cap.text if cap else "",
            figure_id=fig_id,
            image_path=crop(page, bbox, f"{safe}.png"),
        )
        fig_blocks_by_anchor[id(pics[0])] = blk
        consumed.update(id(p) for p in pics)
        if cap is not None:
            consumed.add(id(cap))

    # --- tables: link caption ("Table N") nearest the table on the same page
    table_caps = [it for it in items if _is_caption(it, TAB_CAP_RE)]
    table_blocks_by_anchor: dict[int, Block] = {}
    for it in items:
        if it.label != "table":
            continue
        cap_text = it.caption if TAB_CAP_RE.match(it.caption or "") else ""
        cap_item = None
        if not cap_text:
            same_page = [c for c in table_caps if c.page == it.page and id(c) not in consumed]
            if same_page:
                cap_item = min(
                    same_page, key=lambda c: min(abs(c.bbox[3] - it.bbox[1]), abs(c.bbox[1] - it.bbox[3]))
                )
                cap_text = cap_item.text
        else:
            cap_item = next((c for c in table_caps if c.text.startswith(cap_text[:30])), None)
        if cap_item is not None:
            consumed.add(id(cap_item))
        m = TAB_CAP_RE.match(cap_text)
        tab_id = (
            figure_key("table", m.group(1)) if m else f"Table p{it.page}-{len(table_blocks_by_anchor) + 1}"
        )
        md = it.text or _pymupdf_table(pdf[it.page - 1], pymupdf.Rect(*it.bbox))
        safe = re.sub(r"[^A-Za-z0-9]+", "_", tab_id).strip("_")
        table_blocks_by_anchor[id(it)] = Block(
            id=new_id(),
            paper_id=paper_id,
            type="table",
            page=it.page,
            bbox=it.bbox,
            text=cap_text,
            figure_id=tab_id,
            markdown=md,
            image_path=crop(it.page, it.bbox, f"{safe}.png"),
        )
        consumed.add(id(it))

    # --- linear pass for text / headings / equations in reading order
    section = ""
    in_refs = False
    for it in items:
        if id(it) in fig_blocks_by_anchor:
            if not in_refs:
                fb = fig_blocks_by_anchor[id(it)]
                fb.section = section
                blocks.append(fb)
            continue
        if id(it) in table_blocks_by_anchor:
            if not in_refs:
                tb = table_blocks_by_anchor[id(it)]
                tb.section = section
                blocks.append(tb)
            continue
        if id(it) in consumed:
            continue
        if it.label in ("section_header", "title"):
            if len(re.sub(r"[^A-Za-z]", "", it.text)) < 4:
                continue  # pseudo-code tokens ("end", "for") mis-detected as headers
            if REFS_HEADER_RE.match(it.text):
                in_refs = True
                continue
            if in_refs and re.match(r"^\[\d", it.text):
                continue  # a reference entry mis-labelled as a header
            in_refs = False  # any real header after the reference list (appendix) resumes
            section = it.text[:120]
            blocks.append(
                Block(
                    id=new_id(),
                    paper_id=paper_id,
                    type="heading",
                    page=it.page,
                    bbox=it.bbox,
                    section=section,
                    text=it.text,
                )
            )
        elif in_refs:
            continue
        elif it.label == "formula":
            text = it.text or _clean(pdf[it.page - 1].get_text("text", clip=pymupdf.Rect(*it.bbox)))
            if text:
                blocks.append(
                    Block(
                        id=new_id(),
                        paper_id=paper_id,
                        type="equation",
                        page=it.page,
                        bbox=it.bbox,
                        section=section,
                        text=text,
                    )
                )
        elif it.label in ("text", "paragraph", "list_item", "caption", "code", "reference") and it.text:
            blocks.append(
                Block(
                    id=new_id(),
                    paper_id=paper_id,
                    type="paragraph",
                    page=it.page,
                    bbox=it.bbox,
                    section=section,
                    text=it.text,
                    refs=find_mentions(it.text),
                )
            )

    # --- figures anchored on synthetic regions (no docling item): insert by page order
    emitted = {b.id for b in blocks}
    for fb in fig_blocks_by_anchor.values():
        if fb.id in emitted:
            continue
        pos = max((i + 1 for i, b in enumerate(blocks) if b.page <= fb.page), default=0)
        fb.section = blocks[pos - 1].section if pos else ""
        blocks.insert(pos, fb)

    # --- back-links: figure/table <- paragraphs that mention it
    by_fig = {b.figure_id: b for b in blocks if b.type in ("figure", "table") and b.figure_id}
    for b in blocks:
        if b.type == "paragraph":
            for ref in b.refs:
                if ref in by_fig:
                    by_fig[ref].referenced_by.append(b.id)

    if title is None:
        title = next((b.text for b in blocks if b.type == "heading"), paper_id)
    parsed = ParsedPaper(
        paper_id=paper_id,
        title=title,
        year=year,
        sha256=sha256_file(pdf_path),
        num_pages=pdf.page_count,
        blocks=blocks,
    )
    pdf.close()
    (out_dir / "parsed.json").write_text(parsed.model_dump_json(indent=1))
    return parsed
