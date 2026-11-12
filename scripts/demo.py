"""Terminal demo: ask a few questions against the running API and pretty-print answers + citations.

  make serve &   then   uv run python scripts/demo.py
Render a GIF of it with VHS:  vhs docs/demo.tape
"""

from __future__ import annotations

import sys
import textwrap

import httpx

API = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
QUESTIONS = [
    "What does Figure 5 of the DDPM paper show?",
    "What FID does the DDPM paper report on CIFAR10?",
    "Compare how PANet and PFENet use support features for few-shot segmentation.",
    "What is a good recipe for banana bread?",
]

for q in QUESTIONS:
    print(f"\n\033[1m? {q}\033[0m")
    r = httpx.post(f"{API}/ask", json={"question": q}, timeout=600).json()
    print(textwrap.fill(r["answer"], 100))
    v = r.get("verification") or {}
    print(
        f"\033[2mroute={r['route']['query_type'] if r.get('route') else '?'}  faithfulness={v.get('faithfulness', '-')}  "
        f"retries={r['retries']}  latency={r['trace']['total_latency_ms'] / 1000:.1f}s\033[0m"
    )
    for c in r["citations"]:
        extra = f"  -> {API}/sources/{c['unit_id']}" if c.get("modality") == "figure" else ""
        print(f"   {c['tag']}  {(c.get('title') or '')[:60]}{extra}")
