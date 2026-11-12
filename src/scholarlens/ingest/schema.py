"""Data model for parsed papers, blocks and retrieval units."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BlockType = Literal["heading", "paragraph", "figure", "table", "equation"]
UnitType = Literal["text", "figure", "table"]


class Block(BaseModel):
    """One structural element extracted from a PDF page."""

    id: str  # "{paper_id}:b{n}"
    paper_id: str
    type: BlockType
    page: int  # 1-based
    bbox: tuple[float, float, float, float] | None = None  # top-left origin, PDF points
    section: str = ""
    text: str = ""  # paragraph/heading/equation text; caption for figure/table
    figure_id: str | None = None  # "Fig.3" / "Table 2" for figures/tables
    image_path: str | None = None  # relative to parsed_dir
    markdown: str | None = None  # tables only
    refs: list[str] = Field(default_factory=list)  # figure_ids mentioned in a paragraph
    referenced_by: list[str] = Field(default_factory=list)  # paragraph block ids citing this fig/table


class ParsedPaper(BaseModel):
    paper_id: str
    title: str
    year: int | None = None
    sha256: str
    num_pages: int
    parser: str = "docling"
    blocks: list[Block]

    def figures(self) -> list[Block]:
        return [b for b in self.blocks if b.type == "figure"]

    def tables(self) -> list[Block]:
        return [b for b in self.blocks if b.type == "table"]


class Unit(BaseModel):
    """A retrievable unit: a text chunk, a figure or a table."""

    id: str  # "{paper_id}:t{n}" | "{paper_id}:fig{n}" | "{paper_id}:tab{n}"
    paper_id: str
    title: str
    year: int | None = None
    modality: UnitType
    section: str = ""
    page: int
    page_end: int | None = None
    figure_id: str | None = None
    text: str  # what is embedded / BM25-indexed
    caption: str = ""
    description: str = ""  # VLM description (figures) or one-line summary (tables)
    markdown: str = ""  # tables
    image_path: str | None = None
    block_ids: list[str] = Field(default_factory=list)
    refs: list[str] = Field(default_factory=list)

    def citation(self) -> str:
        parts = [self.paper_id, f"p.{self.page}"]
        if self.figure_id:
            parts.append(self.figure_id)
        return "[" + ", ".join(parts) + "]"
