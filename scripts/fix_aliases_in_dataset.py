"""Replace artificial title-initial aliases in benchmark questions with the papers' real names (idempotent)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPL = {
    "ISIR": "SR3",
    "PIDM": "Palette",
    "CDG": "classifier-free guidance",
    "IWOW": "Textual Inversion",
    "FSF": "Rectified Flow",
    "OLSS": "OSLSM",
    "FSWM": "RePRI",
    "HSFS": "HSNet",
    "ISI": "Painter",
    "SSEC": "SegGPT",
    "ASBP": "SSP",
    "FEM": "PFENet",
    "LLI": "Prompt-to-Prompt",
    "SMLD": "NCSN",
    "CFM": "Flow Matching",
}
DROP = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else set()

for fn in ["eval/dataset.jsonl", "eval/dataset_sources.jsonl"]:
    rows = [json.loads(line) for line in Path(fn).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["id"] not in DROP]
    for r in rows:
        q = r["question"]
        for a, b in REPL.items():
            q = re.sub(rf"\b{a}\b", b, q)
        if q != r["question"]:
            r["question"] = q
            edits = r.setdefault("edits", [])
            if "renamed artificial auto-alias to the paper's real name" not in edits:
                edits.append("renamed artificial auto-alias to the paper's real name")
    Path(fn).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(fn, len(rows))
