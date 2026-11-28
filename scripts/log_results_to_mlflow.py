"""(Re)log every eval/results/*.json summary to MLflow (e.g. after runs made while tracking was down).

uv run python scripts/log_results_to_mlflow.py
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""

from __future__ import annotations

import json

from scholarlens.config import get_settings
from scholarlens.eval.runner import log_mlflow

s = get_settings()
res = s.root / s.eval.results_dir
n = 0
for p in sorted(res.glob("*.json")):
    summary = json.loads(p.read_text())
    if "label" not in summary:
        continue
    params = summary.pop("params", {})
    log_mlflow(s, summary, params, [p, res / "raw" / f"{summary['label']}.jsonl"])
    n += 1
print(f"logged {n} runs to {s.eval.mlflow_tracking_uri}")
