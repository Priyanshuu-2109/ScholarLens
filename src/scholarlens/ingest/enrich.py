"""LLM/VLM enrichment: figure descriptions (VLM) and one-line table summaries (LLM).

Outputs are cached on disk as JSON keyed by sha256(model | prompt-version | content), so
re-ingestion never re-captions an unchanged figure.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from scholarlens.config import Settings
from scholarlens.ingest.schema import Block
from scholarlens.llm import LLMClient
from scholarlens.utils import get_logger, sha256_bytes

log = get_logger(__name__)

FIG_PROMPT_V = "fig-v1"
FIG_PROMPT = (
    "You are describing a figure from a machine-learning research paper for a search index.\n"
    "Caption: {caption}\n"
    "In at most 120 words describe: the figure type (line plot / bar chart / diagram / image grid / ...), "
    "what is plotted (axes, units, legend entries, methods compared), the main trend or takeaway, and any "
    "key numbers that are clearly readable. Do not speculate beyond what is visible."
)
TAB_PROMPT_V = "tab-v1"
TAB_PROMPT = (
    "Summarise this table from a research paper in ONE sentence (max 40 words): what is compared, on which "
    "dataset/metric, and which row is best. Use only the table content.\n\n{table}"
)


class DiskCache:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> str | None:
        p = self._path(key)
        return json.loads(p.read_text())["value"] if p.exists() else None

    def put(self, key: str, value: str, **meta: str) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"value": value, **meta}))


def _prep_image(path: Path, max_side: int) -> bytes:
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def describe_figures(
    figures: list[Block], s: Settings, llm: LLMClient | None, *, enabled: bool = True
) -> dict[str, str]:
    """Return {block_id: description}. Missing/failed descriptions map to ''."""
    cache = DiskCache(s.p.cache_dir / "vlm")
    out: dict[str, str] = {}
    todo: list[tuple[Block, bytes, str]] = []
    for b in figures:
        if not b.image_path:
            continue
        img_bytes = (s.p.parsed_dir / b.image_path).read_bytes()
        key = sha256_bytes(f"{s.llm.vlm_model}|{FIG_PROMPT_V}|{b.text}".encode() + img_bytes)
        cached = cache.get(key)
        if cached is not None:
            out[b.id] = cached
        else:
            todo.append((b, img_bytes, key))
    if todo and enabled and llm is not None:
        log.info("VLM captioning %d figures with %s (%d cached)", len(todo), s.llm.vlm_model, len(out))
        for b, _img_bytes, key in tqdm(todo, desc="vlm", unit="fig"):
            try:
                img = _prep_image(s.p.parsed_dir / b.image_path, s.ingest.vlm_max_side)  # type: ignore[operator]
                resp = llm.chat(
                    [{"role": "user", "content": FIG_PROMPT.format(caption=b.text or "(no caption)")}],
                    images=[img],
                    model=s.llm.vlm_model,
                    max_tokens=220,
                )
                desc = " ".join(resp.text.split())
                cache.put(key, desc, block_id=b.id, model=s.llm.vlm_model)
                out[b.id] = desc
            except Exception as e:
                log.warning("VLM failed for %s: %s", b.id, e)
                out[b.id] = ""
        llm.unload(s.llm.vlm_model)  # free ~3 GB before the text LLM / embedders run
    elif todo:
        log.info("VLM captioning disabled/unavailable: %d figures left undescribed", len(todo))
    return out


def summarize_tables(
    tables: list[Block], s: Settings, llm: LLMClient | None, *, enabled: bool = True
) -> dict[str, str]:
    cache = DiskCache(s.p.cache_dir / "tables")
    out: dict[str, str] = {}
    todo = []
    for b in tables:
        content = f"{b.text}\n{(b.markdown or '')[:3000]}"
        key = sha256_bytes(f"{s.llm.model}|{TAB_PROMPT_V}|{content}".encode())
        cached = cache.get(key)
        if cached is not None:
            out[b.id] = cached
        else:
            todo.append((b, content, key))
    if todo and enabled and llm is not None:
        log.info("Summarising %d tables with %s (%d cached)", len(todo), s.llm.model, len(out))
        for b, content, key in tqdm(todo, desc="tables", unit="tab"):
            try:
                resp = llm.chat(
                    [{"role": "user", "content": TAB_PROMPT.format(table=content)}], max_tokens=80
                )
                summary = " ".join(resp.text.split())
                cache.put(key, summary, block_id=b.id, model=s.llm.model)
                out[b.id] = summary
            except Exception as e:
                log.warning("table summary failed for %s: %s", b.id, e)
                out[b.id] = ""
    return out
