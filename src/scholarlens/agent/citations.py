"""Parse ``[paper_id, p.X, Fig.Y]`` citations out of answers and map them to retrieved units."""

from __future__ import annotations

import re
from dataclasses import dataclass

from scholarlens.ingest.schema import Unit

_BRACKET_RE = re.compile(r"\[([^\[\]]{3,200})\]")
_PAPER_RE = re.compile(r"^\s*(?:arxiv:)?(\d{4}\.\d{4,5}|[a-z][\w.-]*\.\d{4})(?:v\d+)?\s*$", re.I)
_PAGE_RE = re.compile(r"^\s*(?:p\.?|pp\.?|page)\s*(\d+)", re.I)
_FIG_RE = re.compile(r"^\s*(fig(?:ure)?\.?|tab(?:le)?\.?)\s*([\w.-]+)", re.I)


@dataclass(frozen=True)
class Citation:
    raw: str
    paper_id: str
    page: int | None = None
    figure_id: str | None = None  # normalised "Fig.3" / "Table 2"

    def tag(self) -> str:
        parts = [self.paper_id]
        if self.page is not None:
            parts.append(f"p.{self.page}")
        if self.figure_id:
            parts.append(self.figure_id)
        return "[" + ", ".join(parts) + "]"


def _norm_fig(kind: str, num: str) -> str:
    return f"Fig.{num}" if kind.lower().startswith("fig") else f"Table {num}"


def parse_citations(text: str) -> list[Citation]:
    """Extract citations; one bracket may hold several separated by ';'."""
    out: list[Citation] = []
    for m in _BRACKET_RE.finditer(text):
        for part in m.group(1).split(";"):
            fields = [f.strip() for f in part.split(",") if f.strip()]
            if not fields:
                continue
            pm = _PAPER_RE.match(fields[0])
            if not pm:
                continue
            page = fig = None
            for f in fields[1:]:
                if (mm := _PAGE_RE.match(f)) and page is None:
                    page = int(mm.group(1))
                elif (fm := _FIG_RE.match(f)) and fig is None:
                    fig = _norm_fig(fm.group(1), fm.group(2).rstrip("."))
            out.append(Citation(raw=part.strip(), paper_id=pm.group(1), page=page, figure_id=fig))
    return out


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:])", r"\1", _BRACKET_RE.sub("", text)).strip()


_NUM_CITE_RE = re.compile(r"\[(\s*(?:S|source\s*)?\d{1,2}\s*(?:[,;]\s*(?:S|source\s*)?\d{1,2}\s*)*)\]", re.I)


def numeric_to_tags(answer: str, units: list[Unit]) -> str:
    """Replace passage-number citations ``[1]``, ``[2, 5]``, ``[S3]`` with ``[paper_id, p.X, Fig.Y]`` tags.

    Small LLMs copy short numbers far more reliably than long tags; converting afterwards makes the
    final citation exact by construction. Out-of-range numbers are dropped.
    """

    def sub(m: re.Match[str]) -> str:
        nums = [int(n) for n in re.findall(r"\d+", m.group(1))]
        tags = [units[n - 1].citation() for n in nums if 1 <= n <= len(units)]
        return "".join(dict.fromkeys(tags))

    out = _NUM_CITE_RE.sub(sub, answer)
    return re.sub(r"\]\s*\[", "]; [", out).replace("]; [", "] [")


def resolve_all(c: Citation, units: list[Unit]) -> list[Unit]:
    """All retrieved units a citation can refer to (several text chunks may share a page)."""
    same_paper = [u for u in units if u.paper_id == c.paper_id]
    if c.figure_id:
        exact = [u for u in same_paper if u.figure_id == c.figure_id]
        if exact:
            return exact
    if c.page is not None:
        on_page = [u for u in same_paper if u.page <= c.page <= (u.page_end or u.page)]
        if c.figure_id is None:
            on_page.sort(key=lambda u: u.modality != "text")
        return on_page
    return same_paper


def resolve(c: Citation, units: list[Unit]) -> Unit | None:
    """Best-matching retrieved unit for a citation (exact figure/table > same page > same paper)."""
    same_paper = [u for u in units if u.paper_id == c.paper_id]
    if not same_paper:
        return None
    if c.figure_id:
        for u in same_paper:
            if u.figure_id == c.figure_id:
                return u
    if c.page is not None:
        for u in same_paper:
            if u.page <= c.page <= (u.page_end or u.page) and (c.figure_id is None or u.modality == "text"):
                return u
        for u in same_paper:
            if u.page <= c.page <= (u.page_end or u.page):
                return u
    return same_paper[0] if c.page is None and c.figure_id is None else None


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


@dataclass
class Claim:
    text: str
    citations: list[Citation]
    inherited: bool = False  # citations borrowed from the neighbouring cited sentence


def split_claims(answer: str) -> list[Claim]:
    """Split an answer into claim sentences with their citations.

    * bullet markers are stripped; fragments < 4 words that only carry citations attach to the
      previous claim;
    * an uncited sentence inherits the citations of the previous cited sentence in the same
      paragraph (or the next one if it opens the paragraph) and is still verified against them.
    """
    claims: list[Claim] = []
    for para in re.split(r"\n+", answer):
        para_claims: list[Claim] = []
        for raw in _SENT_SPLIT.split(para):
            sent = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", raw).strip()
            if not sent:
                continue
            if len(strip_citations(sent).split()) < 4:
                cites = parse_citations(sent)
                target = para_claims or claims
                if cites and target:
                    target[-1].text += " " + sent
                    target[-1].citations += cites
                continue
            para_claims.append(Claim(sent, parse_citations(sent)))
        for i, c in enumerate(para_claims):
            if c.citations:
                continue
            prev = next((p for p in reversed(para_claims[:i]) if p.citations and not p.inherited), None)
            nxt = next((n for n in para_claims[i + 1 :] if n.citations and not n.inherited), None)
            src = prev or nxt
            if src is not None:
                c.citations = list(src.citations)
                c.inherited = True
        claims += para_claims
    return claims
