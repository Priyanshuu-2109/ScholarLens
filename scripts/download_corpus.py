"""Download the arXiv PDFs listed in corpus.yaml into data/pdfs/.

Idempotent: already-downloaded, valid PDFs are skipped. Polite to arXiv (rate-limited).
Usage: python scripts/download_corpus.py [--limit N] [--ids 2006.11239,2010.02502]
"""

from __future__ import annotations

import argparse
import json
import time

import httpx
import yaml

from scholarlens.config import get_settings
from scholarlens.utils import get_logger

log = get_logger("download")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", type=str, default=None, help="comma-separated subset of arXiv ids")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between requests (arXiv policy)")
    args = ap.parse_args()

    s = get_settings()
    corpus = yaml.safe_load(s.p.corpus_file.read_text())
    papers = corpus["papers"]
    if args.ids:
        wanted = set(args.ids.split(","))
        papers = [p for p in papers if p["id"] in wanted]
    if args.limit:
        papers = papers[: args.limit]

    pdf_dir = s.p.pdf_dir
    pdf_dir.mkdir(parents=True, exist_ok=True)
    meta_path = pdf_dir / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    client = httpx.Client(
        follow_redirects=True, timeout=60, headers={"User-Agent": "ScholarLens/0.1 (research RAG demo)"}
    )
    ok = skipped = failed = 0
    for p in papers:
        pid = p["id"]
        dest = pdf_dir / f"{pid}.pdf"
        meta[pid] = {k: p[k] for k in ("id", "title", "year", "topic")}
        if dest.exists() and dest.read_bytes()[:5] == b"%PDF-":
            skipped += 1
            continue
        try:
            r = client.get(f"https://arxiv.org/pdf/{pid}")
            r.raise_for_status()
            if not r.content.startswith(b"%PDF-"):
                raise ValueError("response is not a PDF")
            dest.write_bytes(r.content)
            ok += 1
            log.info("downloaded %s (%.1f MB) %s", pid, len(r.content) / 1e6, p["title"][:60])
        except Exception as e:
            failed += 1
            log.error("failed %s: %s", pid, e)
        time.sleep(args.delay)
    meta_path.write_text(json.dumps(meta, indent=2))
    log.info("done: %d downloaded, %d already present, %d failed", ok, skipped, failed)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
