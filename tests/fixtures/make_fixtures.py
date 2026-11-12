"""Generate two small synthetic 'papers' (figure + table + equation) for CI smoke tests.

No real PDFs are committed; these are created on the fly with PyMuPDF + matplotlib.
"""

from __future__ import annotations

import io
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf

LOREM = (
    "This section provides additional context for the experiments and is intentionally verbose so that "
    "the chunker has enough material to work with across several paragraphs of ordinary prose. "
)

PAPERS = {
    "fixture.0001": {
        "title": "Toy Diffusion: Fewer Steps Improve Sampling Speed",
        "abstract": (
            "We study a toy diffusion model and show that the number of sampling steps controls a trade-off "
            "between speed and quality. With 50 steps our sampler reaches an FID of 12.4 on ToyCIFAR."
        ),
        "method": (
            "The forward process adds Gaussian noise with a linear beta schedule from 0.0001 to 0.02 over "
            "T = 1000 steps. The denoiser is a small U-Net trained with the simplified epsilon objective. "
            "As shown in Fig. 1, FID decreases monotonically as the number of sampling steps grows."
        ),
        "equation": "L_simple = E[ || eps - eps_theta(x_t, t) ||^2 ]   (1)",
        "fig_caption": "Figure 1: FID versus number of sampling steps on ToyCIFAR. Lower is better.",
        "plot": ([10, 20, 50, 100, 250], [41.0, 25.3, 12.4, 9.8, 8.1], "sampling steps", "FID"),
        "table_caption": "Table 1: Sampling speed of toy samplers on one GPU.",
        "table": [
            ["Sampler", "Steps", "FID", "Time (s)"],
            ["DDPM", "1000", "8.0", "52.1"],
            ["DDIM", "50", "12.4", "2.7"],
            ["Ours", "20", "25.3", "1.1"],
        ],
        "results": "Table 1 compares samplers. DDIM with 50 steps is about 19 times faster than DDPM.",
    },
    "fixture.0002": {
        "title": "Toy Prototypes for One-Shot Segmentation",
        "abstract": (
            "We propose prototype alignment for one-shot segmentation and report 48.1 mean IoU on ToyPASCAL, "
            "an improvement of 3.2 points over the baseline prototype network."
        ),
        "method": (
            "Support features are masked-average-pooled into class prototypes, and query pixels are labelled "
            "by cosine similarity to each prototype. Fig. 1 plots mean IoU against the number of shots; "
            "accuracy saturates after five shots."
        ),
        "equation": "p_c = sum_x F(x) 1[M(x)=c] / sum_x 1[M(x)=c]   (1)",
        "fig_caption": "Figure 1: Mean IoU versus number of support shots on ToyPASCAL.",
        "plot": ([1, 2, 3, 5, 10], [48.1, 52.0, 54.2, 55.7, 56.0], "shots", "mIoU"),
        "table_caption": "Table 1: One-shot mean IoU per fold on ToyPASCAL.",
        "table": [
            ["Method", "Fold-0", "Fold-1", "Mean"],
            ["Baseline", "44.0", "45.8", "44.9"],
            ["Ours", "47.5", "48.7", "48.1"],
        ],
        "results": "As reported in Table 1, our method improves every fold over the baseline.",
    },
}


def _plot_png(xs: list[float], ys: list[float], xl: str, yl: str) -> bytes:
    fig, ax = plt.subplots(figsize=(4, 2.6), dpi=120)
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.grid(alpha=0.3)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def make_pdf(pid: str, spec: dict, out: Path) -> Path:  # type: ignore[type-arg]
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 60.0

    def write(text: str, size: float = 10, bold: bool = False, height: float | None = None) -> None:
        nonlocal y
        width_chars = int(470 / (size * 0.5))
        for line in textwrap.wrap(text, width_chars) or [""]:
            page.insert_text((72, y + size), line, fontsize=size, fontname="hebo" if bold else "helv")
            y += size * 1.4
        y += 8

    write(spec["title"], 15, True, 40)
    write("Abstract", 12, True)
    write(spec["abstract"])
    write("1 Introduction", 12, True)
    write(LOREM * 3)
    write("2 Method", 12, True)
    write(spec["method"])
    write(spec["equation"], 10, False, 18)
    png = _plot_png(*spec["plot"])
    page.insert_image(pymupdf.Rect(150, y, 460, y + 200), stream=png)
    y += 206
    write(spec["fig_caption"], 9)

    page = doc.new_page(width=612, height=792)
    y = 60.0
    write("3 Results", 12, True)
    write(spec["results"])
    write(spec["table_caption"], 9)
    rows = spec["table"]
    col_w, row_h = 110, 18
    x0 = 90
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(x0 + c * col_w, y + r * row_h, x0 + (c + 1) * col_w, y + (r + 1) * row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=0.5)
            page.insert_text(
                (rect.x0 + 4, rect.y0 + 12), cell, fontsize=9, fontname="hebo" if r == 0 else "helv"
            )
    y += len(rows) * row_h + 14
    write("4 Conclusion", 12, True)
    write(LOREM * 2)
    path = out / f"{pid}.pdf"
    doc.save(path)
    doc.close()
    return path


def make_all(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [make_pdf(pid, spec, out) for pid, spec in PAPERS.items()]


if __name__ == "__main__":
    import sys

    for p in make_all(Path(sys.argv[1] if len(sys.argv) > 1 else "data/fixtures")):
        print(p)
