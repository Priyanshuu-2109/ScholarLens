"""ScholarLens command line.

scholarlens search "how does classifier-free guidance work" --modality figure
scholarlens ask "What FID does DDPM report on CIFAR10?"
scholarlens papers
"""

from __future__ import annotations

import argparse
import json
import sys


def _search(args: argparse.Namespace) -> None:
    from scholarlens.config import get_settings
    from scholarlens.retrieve.retriever import Filters, Retriever

    s = get_settings()
    r = Retriever(s, index_name=args.index)
    overrides = {}
    if args.mode:
        overrides["mode"] = args.mode
    if args.no_rerank:
        overrides["rerank"] = False
    res = r.search(
        args.query,
        modalities=args.modality or None,
        top_n=args.k,
        filters=Filters(paper_ids=args.paper or None, year_min=args.year_min, year_max=args.year_max),
        overrides=overrides,
    )
    if args.json:
        print(
            json.dumps(
                [{"id": h.unit.id, "score": h.score, "citation": h.unit.citation()} for h in res.hits],
                indent=2,
            )
        )
        return
    for h in res.hits:
        u = h.unit
        print(f"{h.rank:>2}. {h.score:7.3f} {u.modality:6s} {u.citation():32s} {u.title[:50]}")
        print("      " + u.text[:220].replace("\n", " ") + ("..." if len(u.text) > 220 else ""))
    print(f"\nlatency: {res.debug['latency_ms']}", file=sys.stderr)


def _ask(args: argparse.Namespace) -> None:
    from scholarlens.agent.graph import run_agent

    out = run_agent(args.query)
    print(out["answer"])
    print("\nSources:")
    for c in out["citations"]:
        print("  ", c)
    if args.trace:
        print(json.dumps(out["trace"], indent=2))


def _papers(args: argparse.Namespace) -> None:
    from scholarlens.config import get_settings
    from scholarlens.retrieve.store import IndexStore

    store = IndexStore(get_settings().p.index_dir / args.index)
    for p in sorted(store.papers().values(), key=lambda p: p["paper_id"]):
        print(
            f"{p['paper_id']:12s} {p['year']}  text={p['text']:3d} fig={p['figure']:3d} tab={p['table']:3d}  {p['title'][:70]}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(prog="scholarlens")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("search", help="hybrid retrieval only")
    sp.add_argument("query")
    sp.add_argument("--modality", action="append", choices=["text", "figure", "table"])
    sp.add_argument("--paper", action="append")
    sp.add_argument("--year-min", type=int)
    sp.add_argument("--year-max", type=int)
    sp.add_argument("--mode", choices=["dense", "bm25", "hybrid"])
    sp.add_argument("--no-rerank", action="store_true")
    sp.add_argument("-k", type=int, default=8)
    sp.add_argument("--index", default="main")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=_search)
    ap_ask = sub.add_parser("ask", help="full agent answer with citations")
    ap_ask.add_argument("query")
    ap_ask.add_argument("--trace", action="store_true")
    ap_ask.set_defaults(fn=_ask)
    pp = sub.add_parser("papers", help="list indexed papers")
    pp.add_argument("--index", default="main")
    pp.set_defaults(fn=_papers)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
