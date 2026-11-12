"""Build / update the ScholarLens indices.

Examples:
  python scripts/build_index.py                         # full incremental ingest of data/pdfs
  python scripts/build_index.py --papers 2006.11239     # subset
  python scripts/build_index.py --no-llm                # skip VLM captions + table summaries
  python scripts/build_index.py --variant cs150 --chunk-size 150   # re-chunk parsed papers only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scholarlens.config import get_settings
from scholarlens.ingest.pipeline import rebuild_index_variant, run_ingest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, default=None)
    ap.add_argument("--papers", type=str, default=None, help="comma-separated paper ids")
    ap.add_argument("--index-name", default="main")
    ap.add_argument("--force-parse", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="skip VLM/LLM enrichment")
    ap.add_argument("--variant", default=None, help="build a re-chunked index variant from parsed papers")
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--chunk-overlap", type=int, default=None)
    args = ap.parse_args()

    overrides = {}
    if args.chunk_size:
        overrides["ingest.chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["ingest.chunk_overlap"] = args.chunk_overlap
    s = get_settings().with_overrides(overrides) if overrides else get_settings()

    if args.variant:
        store = rebuild_index_variant(s, args.variant)
        print(json.dumps(store.manifest["counts"]))
        return
    report = run_ingest(
        s,
        pdf_dir=args.pdf_dir,
        paper_ids=args.papers.split(",") if args.papers else None,
        index_name=args.index_name,
        force_parse=args.force_parse,
        use_llm=False if args.no_llm else None,
    )
    print(json.dumps(report.to_dict(), indent=2))
    if report.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
